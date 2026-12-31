"""HTTP access shared by every reader: one speed limit, retries, and a clear "not there"."""

import datetime as dt
import json
import threading
import time
from urllib.parse import urlsplit

import urllib3


class NotThere(Exception):
    """The server answered that the object does not exist (404)."""


class Unavailable(Exception):
    """The object could not be fetched after every retry; it may exist."""


class Unusable(Exception):
    """The object is there but cannot be used: damaged, or not what it should be."""


class Limiter:
    """A token bucket. Every byte of every thread passes through it."""

    def __init__(self, bytes_per_second, stop=None):
        self.stop = stop or threading.Event()
        self.rate = float(bytes_per_second)
        self.lock = threading.Lock()
        self.ready_at = time.monotonic()

    def take(self, count):
        if self.rate <= 0:
            return
        with self.lock:
            now = time.monotonic()
            # Unused time is not saved up beyond a quarter of a second, so an
            # idle spell is never followed by a burst above the limit.
            self.ready_at = max(self.ready_at, now - 0.25) + count / self.rate
            wait = self.ready_at - now
        if wait > 0:
            self.stop.wait(wait)


class Client:
    """A pooled HTTP client. `bytes_per_second` of 0 means no limit."""

    # A storage service answers these when it is read too quickly.
    BUSY = {429, 503}
    RETRY_STATUS = BUSY | {408, 500, 502, 504}
    # A connection that delivers a byte now and then is never idle, yet never done.
    LONGEST = 600  # seconds

    def __init__(self, bytes_per_second=0, threads=16, tries=12, pause=1.0):
        # Set to end every wait and every download, when the run is told to stop.
        self.stop = threading.Event()
        self.limiter = Limiter(bytes_per_second, self.stop)
        self.pool = urllib3.PoolManager(
            num_pools=8, maxsize=threads, block=True, retries=False,
            timeout=urllib3.Timeout(connect=20, read=60),
            headers={"User-Agent": "passage-weather (weather archive)"},
        )
        self.tries = tries
        self.pause = pause
        self.lock = threading.Lock()
        self.received = 0
        self.quiet_until = {}
        # Address -> where anyone is given the free token that opens it.
        self.token_givers = {}
        self.tokens = {}
        self.token_lock = threading.Lock()

    def _wait_for(self, host):
        while (wait := self.quiet_until.get(host, 0) - time.monotonic()) > 0 and not self.stop.is_set():
            self.stop.wait(wait)
        if self.stop.is_set():
            raise Unavailable("the run is stopping")

    def _back_off(self, host, attempt, busy=False):
        """Wait before the next attempt. A busy host is left alone by every thread."""
        wait = min(60, self.pause * 2 ** attempt)
        if busy:
            with self.lock:
                self.quiet_until[host] = max(self.quiet_until.get(host, 0), time.monotonic() + wait)
        else:
            self.stop.wait(wait)

    def _signed(self, url):
        """The address with its token when it needs one; None when no token can be had now."""
        base = next((b for b in self.token_givers if url.startswith(b + "/")), None)
        if base is None:
            return url
        with self.token_lock:
            token, until = self.tokens.get(base, (None, 0))
            if time.time() > until:
                try:
                    answer = json.loads(self.get(self.token_givers[base], tries=1))
                    token = answer["token"]
                    until = dt.datetime.fromisoformat(answer["msft:expiry"]).timestamp() - 60
                except Exception:
                    # Asked for once a minute, not by every thread in turn.
                    token, until = None, time.time() + self.pause * 60
                self.tokens[base] = token, until
        return f"{url}?{token}" if token else None

    def get(self, url, start=None, length=None, tries=None):
        """Return the body of `url`, or of `length` bytes of it from `start`."""
        headers = {}
        if start is not None:
            headers["Range"] = f"bytes={start}-{start + length - 1}"
        problem = "no attempt made"
        host = urlsplit(url).netloc
        tries = tries or self.tries
        for attempt in range(tries):
            self._wait_for(host)
            # Messages name `url`, never the token.
            address = self._signed(url)
            if address is None:
                problem = "no token to be had"
                self._back_off(host, attempt)
                continue
            try:
                answer = self.pool.request("GET", address, headers=headers, preload_content=False, pool_timeout=300)
                whole = False
                try:
                    if answer.status == 404:
                        raise NotThere(url)
                    if answer.status in self.RETRY_STATUS:
                        problem = f"HTTP {answer.status}"
                        self._back_off(host, attempt, answer.status in self.BUSY)
                        continue
                    if answer.status in (401, 403) and address != url:
                        problem = f"token refused, HTTP {answer.status}"
                        self.tokens.clear()
                        self._back_off(host, attempt)
                        continue
                    # Any other answer is final: asking again would not change it.
                    if answer.status != (206 if start is not None else 200):
                        raise Unusable(f"{url}: HTTP {answer.status}")
                    if start is not None and int(answer.headers.get("Content-Length", length)) != length:
                        raise Unusable(f"{url} ends before byte {start + length}")
                    parts, late = [], time.monotonic() + self.LONGEST
                    # read1 returns what has arrived, so that a slow answer is looked at often.
                    while part := answer.read1(262144, decode_content=False):
                        self.limiter.take(len(part))
                        if self.stop.is_set():
                            raise Unavailable("the run is stopping")
                        if time.monotonic() > late:
                            break
                        parts.append(part)
                    else:
                        whole = True
                finally:
                    # A connection with an answer half read would spoil the next request on it,
                    # so it is closed. It still has to go back: the pool counts connections, and
                    # one never returned is a thread waiting for ever later on.
                    if not whole:
                        answer.close()
                    answer.release_conn()
                body = b"".join(parts)
                # A connection cut short can end the stream without an error.
                expected = length if start is not None else answer.headers.get("Content-Length")
                if expected is not None and len(body) != int(expected):
                    problem = f"{len(body)} of {expected} bytes arrived"
                    self._back_off(host, attempt)
                    continue
                with self.lock:
                    self.received += len(body)
                return body
            except urllib3.exceptions.HTTPError as error:
                problem = type(error).__name__
                self._back_off(host, attempt)
        raise Unavailable(f"{url}: {problem}, {tries} attempts")
