"""The daily job: work out what is wanted and settled, store what is not held, report."""

import datetime as dt
import fcntl
import random
import shutil
import signal
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__
from .net import Client, Unavailable, Unusable
from .readers import READERS, days_on_offer
from .status import write_status
from .store import WORK, Refused, held, store_period

HERE = Path(__file__).parent
# This many failures one after another mean that a source is down: few when it does not answer,
# many when it does, or a stretch of bad days would keep everything older from being reached.
GIVE_UP_AFTER = {"silent": 20, "answered": 400}
SHOWN = 50  # problems listed one by one
REPORT_EVERY = 900  # seconds


def load_sources(folder=HERE / "sources"):
    sources = {}
    for path in sorted(Path(folder).glob("*.toml")):
        source = tomllib.loads(path.read_text())
        source["fields"] = source.pop("field")
        sources[source["id"]] = source
    return sources


def load_plan(path=HERE / "plan.toml"):
    return tomllib.loads(Path(path).read_text())["stage"]


def periods_back(first, last, period):
    """The periods that lie wholly between two dates, newest first: YYYY-MM or YYYY-MM-DD."""
    if period == "day":
        while last >= first:
            yield last.isoformat()
            last -= dt.timedelta(days=1)
        return
    end = last + dt.timedelta(days=1)
    while True:
        # The month that ended before `end`, starting with the last whole one.
        end = end.replace(day=1)
        start = (end - dt.timedelta(days=1)).replace(day=1)
        if start < first:
            return
        yield start.strftime("%Y-%m")
        end = start


def wanted(plan, sources, settled, root):
    """Every (source, field, period) that is planned, final at its source and not held yet."""
    seen = set()
    for stage in plan:
        source = sources[stage["source"]]
        if source["id"] not in settled:
            continue
        first = max(dt.date.fromisoformat(stage["from"]), dt.date.fromisoformat(source["first"]))
        for period in periods_back(first, settled[source["id"]], source["period"]):
            for field in source["fields"]:
                key = (source["id"], field["id"], period)
                if key in seen or not days_on_offer(source, field, period):
                    continue
                seen.add(key)
                if not held(root, *key):
                    yield source, field, period


def say(text, progress):
    if progress:
        print(f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} {text}", flush=True)


def run(root, hours, megabits, threads, keep_free_tb, only_source=None, only_period=None,
        progress=False):
    """Returns a list of problems and a sentence on what was done; no problems is a good run."""
    root = Path(root)
    if not root.is_dir():
        return [f"{root} does not exist"], "nothing was done"
    sources, plan = load_sources(), load_plan()
    if only_source:
        plan = [stage for stage in plan if stage["source"] == only_source]
        if not plan:
            return [f"unknown source {only_source}; known: {', '.join(sources)}"], "nothing was done"
    with open(root / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return ["another run is still working"], "nothing was done"
        return _gather(root, sources, plan, hours, megabits, threads, keep_free_tb,
                       only_period, progress)


def _gather(root, sources, plan, hours, megabits, threads, keep_free_tb, only_period, progress):
    """The run itself, with the lock held."""
    client = Client(megabits * 1e6 / 8, threads)

    def stop(*_):
        # The downloads end first; otherwise the threads would keep the process waiting.
        client.stop.set()
        raise SystemExit("stopped from outside")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    began = time.monotonic()
    # With the lock held, anything in the work folder was left by a run that was cut off.
    shutil.rmtree(root / WORK, ignore_errors=True)

    problems, readers, offers, cache = [], {}, {}, {}
    today = dt.datetime.now(dt.timezone.utc).date()
    for name in dict.fromkeys(stage["source"] for stage in plan):
        source = sources[name]
        try:
            readers[name] = READERS[source["reader"]](source, client)
            offers[name] = {"settled": readers[name].settled(), "newest": readers[name].newest()}
        except Exception as error:
            problems.append(f"{name} cannot be read: {error}")
            continue
        limit = source.get("late_after_days")
        if limit and (today - offers[name]["settled"]).days > limit:
            problems.append(f"{name}: nothing newer than {offers[name]['settled']} is final at the source")

    def report(last_run):
        # The status file serves the archive. Trouble with it must not stop the storing or
        # take the place of the problems found.
        try:
            for path in write_status(root, sources, offers, __version__, cache, last_run):
                text = f"{path} cannot be read"
                if text not in problems:
                    problems.append(text)
        except Exception as error:
            problems.append(f"status.json could not be written: {type(error).__name__} {error}")

    stored, failed, in_a_row, given_up = 0, 0, {}, {}
    ended = None
    # Stands unless the loop below ends by itself, so an interrupted run says so.
    summary = "the run was interrupted"
    reported = began
    try:
        with ThreadPoolExecutor(threads) as pool:
            for source, field, period in wanted(plan, sources, {n: o["settled"] for n, o in offers.items()}, root):
                name = source["id"]
                if only_period and not period.startswith(only_period):
                    continue
                if name in given_up:
                    # The nth period from here is tried with a chance of 1 in n: a handful of tries
                    # when the source is down, yet a stretch that never answers is got past, and
                    # over the days every period behind it has its turn.
                    given_up[name] += 1
                    if random.randrange(given_up[name]):
                        continue
                if time.monotonic() - began > hours * 3600:
                    ended = f"the {hours:g} hours are used up"
                    break
                free = shutil.disk_usage(root).free
                if free < keep_free_tb * 1e12:
                    problems.insert(0, f"stopped: only {free / 1e12:.1f} TB free")
                    ended = "too little space"
                    break
                start, before = time.monotonic(), client.received
                try:
                    manifest = store_period(
                        root, source, field, period, readers[name], pool, __version__,
                        dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                        field.get("incomplete", {}).get(period, 0))
                except Exception as error:
                    # Whatever went wrong with one period must not keep the others from being
                    # stored, on this run or, by failing at the same place, on every later one.
                    kind = "" if isinstance(error, (Refused, Unavailable, Unusable, ValueError)) else f"{type(error).__name__} "
                    problems.append(f"{name} {field['id']} {period}: {kind}{error}")
                    say(f"FAILED {problems[-1]}", progress)
                    failed += 1
                    kinds = in_a_row.setdefault(name, dict.fromkeys(GIVE_UP_AFTER, 0))
                    kinds["silent" if isinstance(error, Unavailable) else "answered"] += 1
                    if name not in given_up and any(kinds[kind] >= limit for kind, limit in GIVE_UP_AFTER.items()):
                        given_up[name] = 0
                        problems.insert(0, f"{name}: {sum(kinds.values())} failures in a row, so only a few "
                                           "older periods were tried")
                    continue
                stored += 1
                in_a_row.pop(name, None)
                given_up.pop(name, None)
                gap = ""
                if manifest["fields_missing"]:
                    gap = f", {manifest['fields_missing']} of {manifest['fields_expected']} not at the source"
                say(f"{name} {field['id']} {period}: {(client.received - before) / 1e6:.0f} MB down, "
                    f"{manifest['bytes'] / 1e6:.0f} MB kept, {time.monotonic() - start:.0f} s{gap}", progress)
                # Readers of the archive see progress during the long first fill.
                if time.monotonic() - reported > REPORT_EVERY:
                    report(None)
                    reported = time.monotonic()
        if ended is None:
            if failed or len(offers) < len({stage["source"] for stage in plan}):
                ended = f"{failed} could not be stored" if failed else "not every source could be read"
            elif only_period and not stored:
                ended = f"nothing of {only_period} is both final and not held yet"
            else:
                ended = "everything wanted is held"
        summary = (f"{stored} stored, {client.received / 1e9:.1f} GB down in "
                   f"{(time.monotonic() - began) / 3600:.1f} h; {ended}")
    finally:
        if len(problems) > SHOWN:
            problems[SHOWN:] = [f"and {len(problems) - SHOWN} more"]
        report({"summary": summary, "problems": problems})
    return problems, summary
