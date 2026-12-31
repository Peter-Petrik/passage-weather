"""Command line: python -m archive <command> --root <folder>"""

import argparse
import contextlib
import json
import os
import re
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import zarr

from . import __version__
from .net import Client
from .readers import READERS
from .run import load_sources, run
from .store import data_path, same, verify_period


def show(root):
    """The status file as a short table."""
    path = Path(root) / "status.json"
    if not path.is_file():
        print("No status.json yet: nothing has run.")
        return 1
    status = json.loads(path.read_text())
    print(f"Updated {status['updated']}, {status['free_bytes'] / 1e12:.1f} TB free")
    for name, source in status["sources"].items():
        first = min((f["first"] for f in source["fields"].values() if f["first"]), default=None)
        stretches = max(len(f["held"]) for f in source["fields"].values())
        final = (source["source_offers"] or {}).get("final_to", "not asked yet")
        what = "nothing held" if not first else f"held from {first}, " + (
            f"every field to {source['latest']}" if source["latest"] else "not every field yet")
        print(f"{name}: {what}; {source['bytes'] / 1e9:.1f} GB, in up to {stretches} stretches; "
              f"final at the source to {final}")
    return 0


@contextlib.contextmanager
def quiet():
    """Silence what C libraries write to the error output themselves.

    ecCodes complains there about a damaged message. The run reports that in its own words, and
    a monitor that shows the first line would show the wrong one.
    """
    sys.stderr.flush()
    kept, nothing = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nothing, 2)
    try:
        yield
    finally:
        os.dup2(kept, 2)
        os.close(kept)
        os.close(nothing)


def period(text):
    """A year, month or day given on the command line."""
    if not re.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?", text):
        raise argparse.ArgumentTypeError(f"{text} is not YYYY, YYYY-MM or YYYY-MM-DD")
    return text


def manifests(root, source, period):
    """Each manifest with its path, or None in its place when it cannot be read."""
    for path in sorted(Path(root).glob(f"{source or '[!.]*'}/*/????/{period or '[!.]'}*.json")):
        try:
            manifest = json.loads(path.read_text())
            yield path, manifest if manifest.keys() >= {"source", "field", "period", "files"} else None
        except (ValueError, AttributeError):
            yield path, None


def verify(root, source, period):
    count, wrong = 0, []
    for path, manifest in manifests(root, source, period):
        count += 1
        wrong += verify_period(root, manifest) if manifest else [f"{path}: cannot be read"]
    for line in wrong:
        print(line)
    print(f"{count} stored periods checked against their checksums, {len(wrong)} files wrong")
    return 1 if wrong or not count else 0


def compare(root, source, period, sample, megabits):
    """Fetch a sample from the source again and compare every value with what is stored."""
    sources = load_sources()
    client = Client(megabits * 1e6 / 8)
    readers, compared, different = {}, 0, 0
    for path, manifest in manifests(root, source, period):
        if not manifest:
            print(f"{path}: cannot be read")
            different += 1
            continue
        about = sources[manifest["source"]]
        if about["id"] not in readers:
            readers[about["id"]] = READERS[about["reader"]](about, client)
        reader = readers[about["id"]]
        field = next(f for f in about["fields"] if f["id"] == manifest["field"])
        layout = reader.layout(field, manifest["period"])
        stored_at = data_path(root, about["id"], field["id"], manifest["period"])
        array = zarr.open_array(str(stored_at / field["id"]), mode="r")
        for i in sorted(random.sample(range(len(layout.keys)), min(sample, len(layout.keys)))):
            blank = np.full(layout.shape[-2:], np.nan, "<f4")
            fresh = reader.fetch(field, layout.keys[i])
            stored = array[np.unravel_index(i, layout.lead)]
            compared += stored.size
            if not same(blank if fresh is None else fresh, stored):
                different += 1
                print(f"{about['id']} {field['id']} {manifest['period']}: {layout.keys[i]} differs")
    print(f"{compared} values fetched again and compared, {different} global fields differ")
    return 1 if different or not compared else 0


def command_line():
    parser = argparse.ArgumentParser(prog="archive", description="Keeps exact copies of public weather records.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--root", default="/data", help="the archive's folder (default: /data)")
        if name != "status":
            sub.add_argument("--source", help="only this source")
            sub.add_argument("--period", type=period, help="only this year, month or day: YYYY, YYYY-MM or YYYY-MM-DD")
        if name in ("run", "compare"):
            sub.add_argument("--megabits", type=float, default=300, help="speed limit in Mbit/s, 0 for none (default: 300)")
        return sub

    job = command("run", "store what is final at the sources and not held yet")
    job.add_argument("--threads", type=int, default=16, help="downloads at a time (default: 16)")
    job.add_argument("--hours", type=float, default=22, help="start nothing new after this long (default: 22)")
    job.add_argument("--keep-free-tb", type=float, default=0.1, help="stop below this much free space, in TB (default: 0.1)")
    command("status", "show what is held")
    command("verify", "check stored files against their checksums")
    command("compare", "fetch a sample again and compare it value by value").add_argument(
        "--sample", type=int, default=3, help="global fields per stored period (default: 3)")

    return parser


def main(arguments=None):
    a = command_line().parse_args(arguments)
    try:
        return act(a)
    except Exception as error:
        # A monitor shows the first line, so it says what went wrong and not "Traceback".
        print(f"Problem: {a.command} failed: {type(error).__name__} {error}", file=sys.stderr)
        traceback.print_exc()
        return 1


def act(a):
    if a.command == "status":
        return show(a.root)
    if a.command == "verify":
        return verify(a.root, a.source, a.period)
    if a.command == "compare":
        return compare(a.root, a.source, a.period, a.sample, a.megabits)
    # Someone watching sees each step. A scheduler gets the result alone, the problem first.
    with quiet():
        problems, summary = run(a.root, a.hours, a.megabits, a.threads, a.keep_free_tb, a.source, a.period,
                                progress=sys.stdout.isatty())
    if problems:
        # The first line is what a monitor shows, so it sums up.
        more = "" if len(problems) == 1 else f", first of {len(problems)}"
        print(f"Problem{more}: {problems[0]}", file=sys.stderr)
        for line in problems[1:]:
            print(line, file=sys.stderr)
    print(summary, file=sys.stderr if problems else sys.stdout)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
