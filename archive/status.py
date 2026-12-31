"""status.json: what the archive holds and what each source offers, for any program to read."""

import datetime as dt
import json
import shutil
from pathlib import Path

from .readers import period_days
from .store import write_json

ONE = dt.timedelta(days=1)


def spans(days):
    """Dates as [first, last] pairs of unbroken stretches."""
    found = []
    for day in sorted(days):
        if found and found[-1][1] == day - ONE:
            found[-1][1] = day
        else:
            found.append([day, day])
    return [[a.isoformat(), b.isoformat()] for a, b in found]


def _missing_days(manifest):
    """Days on which the source lacks at least one hour or step of the field."""
    if not manifest["fields_missing"]:
        return []
    first = (dt.datetime(1970, 1, 1) + dt.timedelta(hours=manifest["first_hour"])).date()
    per_day = manifest["shape"][1] if len(manifest["shape"]) == 4 else 24
    return [first + dt.timedelta(days=i)
            for a, b in manifest["missing"] for i in range(a // per_day, b // per_day + 1)]


def _field(root, source, field, cache, unreadable):
    folder = Path(root) / source["id"] / field["id"]
    days, incomplete, size = set(), set(), 0
    for path in folder.glob("????/[!.]*.json"):
        # A manifest never changes, so each is read once per run.
        if path not in cache:
            try:
                manifest = json.loads(path.read_text())
                period, lacking, held_bytes = manifest["period"], _missing_days(manifest), manifest["bytes"]
            except (ValueError, KeyError):
                unreadable.append(path)
                continue
            covered = [d for d in period_days(period)
                       if field.get("first", source["first"]) <= d.isoformat() <= source.get("last", "9999")]
            cache[path] = (covered, lacking, held_bytes)
        covered, lacking, held_bytes = cache[path]
        days.update(covered)
        incomplete.update(lacking)
        size += held_bytes
    return {
        "label": field["label"], "units": field["units"],
        "first": min(days).isoformat() if days else None,
        "last": max(days).isoformat() if days else None,
        "held": spans(days),
        # Days that never were at the source, and days held of which it lacks a part.
        "absent_at_source": spans(d for period in source.get("absent", []) + field.get("absent", [])
                                  for d in period_days(period)
                                  if d.isoformat() >= field.get("first", source["first"])),
        "incomplete_at_source": spans(incomplete),
        "bytes": size,
    }, days


def write_status(root, sources, offers, version, cache, last_run):
    """Rewrite status.json. `cache` is kept by the caller between calls of one run; `last_run`
    is None while the run is still going. Returns the manifests that could not be read."""
    path = Path(root) / "status.json"
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    try:
        previous = json.loads(path.read_text())["sources"]
    except (OSError, ValueError, KeyError):
        previous = {}
    unreadable = []
    report = {"updated": now, "engine_version": version,
              "free_bytes": shutil.disk_usage(root).free, "last_run": last_run, "sources": {}}
    for name, source in sources.items():
        fields, common = {}, None
        for field in source["fields"]:
            fields[field["id"]], days = _field(root, source, field, cache, unreadable)
            common = days if common is None else common & days
        # A source that could not be asked keeps its last answer, with the time of that answer.
        offer = previous.get(name, {}).get("source_offers")
        if name in offers:
            offer = {"final_to": offers[name]["settled"].isoformat(),
                     "newest": offers[name]["newest"].isoformat(), "checked": now}
        report["sources"][name] = {
            "title": source["title"], "kind": source["kind"], "area": source["area"],
            "grid_degrees": source["grid"], "stored_by": source["period"],
            # The newest day held of every field: what a program using several can count on.
            "latest": max(common).isoformat() if common else None,
            "source_offers": offer,
            "bytes": sum(f["bytes"] for f in fields.values()),
            "licence": source["licence"], "credit": source["credit"], "fields": fields,
        }
    write_json(path, report)
    return unreadable
