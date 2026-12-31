import datetime as dt
import json
import threading
import time

import pytest

from archive.net import Client, Limiter, NotThere, Unavailable, Unusable


def client(**options):
    return Client(pause=0.01, **options)


def test_body_and_part_of_a_body(server):
    server.files["/a"] = bytes(range(100))
    assert client().get(server.url + "/a") == bytes(range(100))
    assert client().get(server.url + "/a", 10, 5) == bytes(range(10, 15))


def test_missing_is_told_apart_from_busy(server):
    with pytest.raises(NotThere):
        client().get(server.url + "/nothing")
    server.files["/busy"] = b"x"
    server.faults["/busy"] = [503] * 50
    with pytest.raises(Unavailable, match="HTTP 503"):
        client(tries=3).get(server.url + "/busy")


def test_refusal_is_not_taken_for_missing(server):
    # A bucket that answers 403 to a busy reader must not look like a gap in the record.
    server.files["/a"] = b"x"
    server.faults["/a"] = [403]
    with pytest.raises(Unusable, match="HTTP 403"):
        client().get(server.url + "/a")
    with pytest.raises(Unusable, match="ends before"):
        client().get(server.url + "/a", 0, 5)


def test_a_token_is_fetched_once_renewed_and_never_named(server):
    server.files["/shut/a?sig=one"] = server.files["/shut/a?sig=two"] = b"open"
    def give(token, minutes):
        until = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=minutes)
        server.files["/token"] = json.dumps({"token": token, "msft:expiry": f"{until:%Y-%m-%dT%H:%M:%SZ}"}).encode()
    give("sig=one", 45)
    c = client()
    c.token_givers[server.url + "/shut"] = server.url + "/token"
    assert c.get(server.url + "/shut/a") == c.get(server.url + "/shut/a", 0, 4) == b"open"
    assert server.asked.count("/token") == 1
    c.tokens = {server.url + "/shut": ("sig=one", 0)}  # it has run out
    give("sig=two", 45)
    c.get(server.url + "/shut/a")
    assert server.asked[-1] == "/shut/a?sig=two"
    with pytest.raises(NotThere) as problem:
        c.get(server.url + "/shut/b")
    assert "sig" not in str(problem.value)
    # A token refused before its time is replaced, and a passing refusal of the giver is waited out.
    server.faults["/shut/a?sig=two"] = [403]
    server.faults["/token"] = [403]
    assert c.get(server.url + "/shut/a") == b"open"
    before = server.asked.count("/token")
    del server.files["/token"]
    c.tokens.clear()
    c.pause = 0.001
    c.tries = 5
    with pytest.raises(Unavailable, match="no token to be had, 5 attempts"):
        c.get(server.url + "/shut/a")
    assert server.asked.count("/token") == before + 1  # asked once in that time, not five times


def test_busy_and_cut_answers_are_asked_again(server):
    server.files["/a"] = b"0123456789"
    server.faults["/a"] = [503, "cut", 500]
    assert client().get(server.url + "/a") == b"0123456789"
    assert len(server.asked) == 4


def test_answers_without_data_do_not_use_up_the_connections(server):
    # More of them than there are connections: one lost each time would hang the last ones.
    server.files["/busy"] = b"x"
    server.faults["/busy"] = [503] * 6
    few = client(threads=2)
    for _ in range(6):
        with pytest.raises(NotThere):
            few.get(server.url + "/nothing")
    assert few.get(server.url + "/busy") == b"x"
    server.files["/cut"] = b"0123456789"
    server.faults["/cut"] = ["cut"] * 5
    assert few.get(server.url + "/cut") == b"0123456789"


def test_a_stop_ends_the_waiting(server):
    server.files["/busy"] = b"x"
    server.faults["/busy"] = [503] * 1000
    patient = Client(pause=30)
    threading.Timer(0.3, patient.stop.set).start()
    start = time.monotonic()
    with pytest.raises(Unavailable, match="stopping"):
        patient.get(server.url + "/busy")
    assert time.monotonic() - start < 3


def test_a_trickle_is_cut_off_and_a_stop_is_seen_in_it(server):
    server.files["/slow"] = b"x" * 400
    server.faults["/slow"] = ["trickle"] * 3
    hasty = client(tries=2)
    hasty.LONGEST = 0.3
    start = time.monotonic()
    with pytest.raises(Unavailable):
        hasty.get(server.url + "/slow")
    assert time.monotonic() - start < 3
    patient = client()
    threading.Timer(0.3, patient.stop.set).start()
    start = time.monotonic()
    with pytest.raises(Unavailable, match="stopping"):
        patient.get(server.url + "/slow")
    assert time.monotonic() - start < 2


def test_one_bad_object_does_not_hold_up_the_others(server):
    server.files["/good"] = server.files["/bad"] = b"x"
    server.faults["/bad"] = [500]
    both = Client(pause=0.8)
    thread = threading.Thread(target=both.get, args=[server.url + "/bad"])
    thread.start()
    time.sleep(0.1)
    start = time.monotonic()
    both.get(server.url + "/good")
    assert time.monotonic() - start < 0.4
    thread.join()


def test_downloads_keep_to_the_speed_limit(server):
    server.files["/a"] = bytes(500_000)
    start = time.monotonic()
    client(bytes_per_second=500_000).get(server.url + "/a")
    assert time.monotonic() - start > 0.6


def test_speed_limit_holds():
    limiter, start = Limiter(1_000_000), time.monotonic()
    for _ in range(10):
        limiter.take(100_000)
    assert 0.6 < time.monotonic() - start < 1.5
