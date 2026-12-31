"""Readers: how each public record is found and decoded.

A reader answers four questions about one source:

    newest()              the last day the source offers, preliminary data included
    settled()             the last day whose values the source no longer changes
    layout(field, period) the axes of one period of one field
    fetch(field, key)     one global field, as the source gives it, or None when it has none

Values are never rounded, scaled or filled in. A new record in a known format needs only a
description in `sources/`; a new format needs a reader here.
"""

import datetime as dt
import json
import threading
import time
from dataclasses import dataclass, field as dataclass_field

import numcodecs
import numpy as np

from .net import NotThere, Unavailable, Unusable

EPOCH = dt.datetime(1970, 1, 1)


def period_days(period):
    """Every date of a period: a month given as YYYY-MM, or a day given as YYYY-MM-DD."""
    if len(period) == 10:
        return [dt.date.fromisoformat(period)]
    day = dt.date.fromisoformat(period + "-01")
    days = []
    while day.strftime("%Y-%m") == period:
        days.append(day)
        day += dt.timedelta(days=1)
    return days


def days_on_offer(source, field, period):
    """The days of a period within the span the source, and the field, cover by description."""
    first = max(source["first"], field.get("first", source["first"]))
    last = source.get("last", "9999-12-31")
    if period in source.get("absent", []) + field.get("absent", []):
        return []
    return [d for d in period_days(period) if first <= d.isoformat() <= last]


def run_times(source, field, period):
    return [dt.datetime(d.year, d.month, d.day, source["run_hour"])
            for d in days_on_offer(source, field, period)]


def hours_since_epoch(moment):
    return int((moment - EPOCH).total_seconds() // 3600)


@dataclass
class Layout:
    """One period of one field: leading axes, grid, and the key of each global field in it."""

    dims: tuple                 # names of the leading axes: ("time",) or ("run", "step")
    coords: dict                # values of each leading axis, whole hours
    lat: np.ndarray
    lon: np.ndarray
    keys: list = dataclass_field(default_factory=list)   # one per global field, in storage order

    @property
    def lead(self):
        return tuple(len(self.coords[name]) for name in self.dims)

    @property
    def shape(self):
        return self.lead + (len(self.lat), len(self.lon))


class ZarrChunks:
    """A Zarr v2 store with one compressed file per global field."""

    def __init__(self, client, url):
        self.client = client
        self.url = url.rstrip("/")
        self.meta = json.loads(client.get(self.url + "/.zmetadata"))["metadata"]
        self.codecs = {}

    def array(self, name):
        """A whole small array, such as a coordinate."""
        meta = self.meta[name + "/.zarray"]
        if meta["chunks"] != meta["shape"]:
            raise ValueError(f"{name} is not stored in one piece")
        return self.chunk(name, ".".join("0" * len(meta["shape"])).split(".")).reshape(meta["shape"])

    def chunk(self, name, index):
        meta = self.meta[name + "/.zarray"]
        if meta["filters"] or meta["order"] != "C":
            raise ValueError(f"{name} is stored in a way this reader does not know")
        if name not in self.codecs:
            self.codecs[name] = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
        separator = meta.get("dimension_separator", ".")
        body = self.client.get(f"{self.url}/{name}/{separator.join(str(i) for i in index)}")
        if self.codecs[name]:
            body = self.codecs[name].decode(body)
        return np.frombuffer(body, meta["dtype"])


class Era5Zarr:
    """ERA5 as Google keeps it: one file per field and hour, final and preliminary months marked."""

    def __init__(self, source, client):
        self.source = source
        self.client = client
        self.store = ZarrChunks(client, source["url"])
        # The dates are read afresh: a consolidated copy of them can lag behind.
        self.dates = json.loads(client.get(source["url"].rstrip("/") + "/.zattrs"))
        units = self.store.meta["time/.zattrs"]["units"]
        self.origin = dt.datetime.fromisoformat(units.removeprefix("hours since ").strip())
        self._check_time_axis()
        self.lat = self.store.array("latitude").astype("f8")
        self.lon = self.store.array("longitude").astype("f8")

    def _check_time_axis(self):
        """Hours are found by counting from the origin, and a file does not carry its date.

        A store that started elsewhere, or skipped an hour, would otherwise hand over the
        values of another day without any sign of it.
        """
        meta = self.store.meta["time/.zarray"]
        length, size = meta["shape"][0], meta["chunks"][0]
        for part in range(-(-length // size)):
            hours = self.store.chunk("time", (part,))[: length - part * size]
            if not np.array_equal(hours, np.arange(part * size, part * size + len(hours))):
                raise ValueError("the store's time axis does not count every hour from its origin")

    def newest(self):
        return dt.date.fromisoformat(self.dates["valid_time_stop_era5t"])

    def settled(self):
        return dt.date.fromisoformat(self.dates["valid_time_stop"])

    def layout(self, field, period):
        hours = [dt.datetime(d.year, d.month, d.day, h) for d in days_on_offer(self.source, field, period) for h in range(24)]
        return Layout(("time",), {"time": [hours_since_epoch(h) for h in hours]}, self.lat, self.lon, hours)

    def fetch(self, field, hour):
        index = int((hour - self.origin).total_seconds() // 3600)
        try:
            values = self.store.chunk(field["name"], (index, 0, 0))
        except NotThere:
            return None
        values = values.reshape(len(self.lat), len(self.lon))
        # A field that is blank everywhere is the store's way of saying "no data".
        return None if np.isnan(values).all() else values


class ForecastZarr:
    """Past forecasts kept as one file per run and step (WeatherBench 2)."""

    def __init__(self, source, client):
        self.source = source
        self.store = ZarrChunks(client, source["url"])
        self.lat = self.store.array("latitude").astype("f8")
        self.lon = self.store.array("longitude").astype("f8")
        self.runs = self._hours("time")
        steps = self.store.array("prediction_timedelta")
        unit = self.store.meta["prediction_timedelta/.zattrs"]["units"]
        self.steps = [int(s) * {"hours": 1, "days": 24}[unit] for s in steps]

    def _hours(self, name):
        unit, _, origin = self.store.meta[name + "/.zattrs"]["units"].partition(" since ")
        origin = dt.datetime.fromisoformat(origin.strip())
        scale = {"hours": 1, "days": 24}[unit]
        return {origin + dt.timedelta(hours=int(v) * scale): i
                for i, v in enumerate(self.store.array(name))}

    def newest(self):
        return dt.date.fromisoformat(self.source["last"])

    settled = newest

    def layout(self, field, period):
        runs = run_times(self.source, field, period)
        keys = [(run, step) for run in runs for step in range(len(self.steps))]
        coords = {"run": [hours_since_epoch(r) for r in runs], "step": self.steps}
        return Layout(("run", "step"), coords, self.lat, self.lon, keys)

    def fetch(self, field, key):
        run, step = key
        if run not in self.runs:
            return None
        meta = self.store.meta[field["name"] + "/.zarray"]
        try:
            values = self.store.chunk(field["name"], (self.runs[run], step) + (0,) * (len(meta["shape"]) - 2))
        except NotThere:
            return None
        dims = self.store.meta[field["name"] + "/.zattrs"]["_ARRAY_DIMENSIONS"][-2:]
        if dims == ["longitude", "latitude"]:
            values = values.reshape(len(self.lon), len(self.lat)).T
        else:
            values = values.reshape(len(self.lat), len(self.lon))
        return None if np.isnan(values).all() else values


class ForecastGrib:
    """ECMWF open data: one GRIB file per run and step, with an index of the fields in it.

    Several mirrors carry the same files, and each lacks a few that another has.
    """

    def __init__(self, source, client, today=None):
        self.source = source
        self.client = client
        self.mirrors = [url.rstrip("/") for url in source["urls"]]
        client.token_givers |= source.get("tokens", {})
        step = source["grid"]
        self.lat = np.round(90 - step * np.arange(round(180 / step) + 1), 6)
        self.lon = np.round(-180 + step * np.arange(round(360 / step)), 6)
        self.steps = [s for first, last, by in source["steps"] for s in range(first, last + 1, by)]
        self.lock = threading.Lock()
        self.indexes = {}
        self.failed_at = {}
        self.last = self._newest(today or dt.datetime.now(dt.timezone.utc).date())

    def _by_trust(self):
        """The mirrors in their order, but one that did not answer within the last hour goes last.

        Waiting for it again for every field would take days."""
        now = time.monotonic()
        return sorted(self.mirrors, key=lambda m: max(0, 3600 + self.failed_at.get(m, now - 3600) - now))

    def _newest(self, today):
        """The newest run that is there to its last step, asked of the mirrors themselves."""
        if "last" in self.source:
            return dt.date.fromisoformat(self.source["last"])
        streams = {f["stream"] for f in self.source["fields"]}
        problems = []

        def there(run, stream):
            silent = 0
            for mirror in self.mirrors:
                if mirror in self.failed_at:
                    # Asking it for every earlier day as well would take hours to say the same.
                    silent += 1
                    continue
                try:
                    if self._index(mirror, run, self.steps[-1], stream):
                        return True
                except Exception as error:
                    problems.append(error)
                    if isinstance(error, Unavailable):
                        silent += 1
                        self.failed_at[mirror] = time.monotonic()
            if silent == len(self.mirrors):
                raise problems[-1]
            return False

        for back in range(1, 31):
            day = today - dt.timedelta(days=back)
            run = dt.datetime(day.year, day.month, day.day, self.source["run_hour"])
            if all(there(run, stream) for stream in streams):
                return day
        raise Unusable(f"no run of the last 30 days is there{f': {problems[0]}' if problems else ''}")

    def newest(self):
        return self.last

    settled = newest

    def layout(self, field, period):
        runs = run_times(self.source, field, period)
        with self.lock:
            # Indexes are shared by the fields of a period; earlier periods are done with.
            self.indexes = {k: v for k, v in self.indexes.items() if k[1] in runs}
        keys = [(run, step) for run in runs for step in self.steps]
        coords = {"run": [hours_since_epoch(r) for r in runs], "step": self.steps}
        return Layout(("run", "step"), coords, self.lat, self.lon, keys)

    def _base(self, mirror, run, step, stream):
        folder = next(p["path"] for p in reversed(self.source["paths"])
                      if run.date() >= dt.date.fromisoformat(p["from"]))
        return (f"{mirror}/{run:%Y%m%d}/{run:%H}z/{folder}/{stream}/"
                f"{run:%Y%m%d%H}0000-{step}h-{stream}-fc")

    def _index(self, mirror, run, step, stream):
        """Where each field lies in the GRIB file, or None when the mirror has no such file."""
        key = (mirror, run, step, stream)
        with self.lock:
            if key in self.indexes:
                return self.indexes[key]
        base = self._base(mirror, run, step, stream)
        try:
            lines = self.client.get(base + ".index").decode().splitlines()
            found = {r["param"]: (r["_offset"], r["_length"])
                     for r in map(json.loads, lines) if r["levtype"] == "sfc"}
        except NotThere:
            found = None
            try:
                self.client.get(base + ".grib2", 0, 4)
                # The data are there and only their index is lost: not a gap in the record.
                raise Unusable(f"{base}.grib2 has no index")
            except NotThere:
                pass
        with self.lock:
            self.indexes[key] = found
        return found

    def fetch(self, field, key):
        run, step = key
        problem = None
        for mirror in self._by_trust():
            try:
                index = self._index(mirror, run, step, field["stream"])
                if index is None:
                    continue
                base = self._base(mirror, run, step, field["stream"])
                # One field can go by different names at different steps, as gusts do.
                name = next((n for n in [field["name"], *field.get("other_names", [])] if n in index), None)
                if name is None:
                    # A cut index or a new name, since the description says when a field begins.
                    raise Unusable(f"{base}.index does not list {field['name']}")
                values = self._decode(self.client.get(base + ".grib2", *index[name]), name, run, step)
                # Blank everywhere is no data, here as in the other records.
                if not np.isnan(values).all():
                    return values
            except NotThere:
                continue
            except Exception as error:
                problem = error
                if isinstance(error, Unavailable):
                    self.failed_at[mirror] = time.monotonic()
        if problem:
            raise problem
        return None

    def _decode(self, body, name, run, step):
        import eccodes

        message = eccodes.codes_new_from_message(body)
        try:
            get = lambda key: eccodes.codes_get(message, key)
            # The message itself says what it is; an index that pointed at the wrong bytes
            # would otherwise store one field under another's name.
            found = (get("dataDate"), get("dataTime"), get("shortName"), get("endStep"))
            wanted = (int(f"{run:%Y%m%d}"), run.hour * 100, name, step)
            if (found[0], found[1], found[3]) != (wanted[0], wanted[1], wanted[3]) or not same_name(found[2], name):
                raise ValueError(f"asked for {wanted}, the file holds {found}")
            corner = (get("Nj"), get("Ni"), get("latitudeOfFirstGridPointInDegrees"),
                      (get("longitudeOfFirstGridPointInDegrees") + 180) % 360 - 180)
            if corner != (len(self.lat), len(self.lon), 90, -180):
                raise ValueError(f"unexpected grid {corner}")
            if (get("jScansPositively"), get("iScansNegatively"), get("jPointsAreConsecutive")) != (0, 0, 0):
                raise ValueError("unexpected point order")
            eccodes.codes_set(message, "missingValue", 1e30)
            values = eccodes.codes_get_values(message)
            if get("bitmapPresent"):
                values[values == 1e30] = np.nan
        finally:
            eccodes.codes_release(message)
        return values.reshape(len(self.lat), len(self.lon)).astype("<f4")


def same_name(found, wanted):
    """ecCodes and the index name some fields differently (the gust's name follows its period)."""
    gusts = {"10fg", "fg10", "10fg3", "10fg6", "max_10fg", "max_i10fg", "i10fg"}
    return found == wanted or (found in gusts and wanted in gusts)


READERS = {"era5-zarr": Era5Zarr, "forecast-zarr": ForecastZarr, "forecast-grib": ForecastGrib}
