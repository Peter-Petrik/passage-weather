"""Storage: one period of one field, kept exactly and laid out for reading a place over time.

A period is a month or a day, whichever the source finalises. It is a Zarr v3 group,
<root>/<source>/<field>/<year>/<period>.zarr, that any Zarr library opens. It is cut into squares
of 24 by 24 grid cells that each hold every hour of the period, and many squares share a file, so
a point or a passage reads a few small pieces of a few files.

A period is built out of sight, read back and compared with what was downloaded, value by value.
Only then does it get its name and its manifest (<period>.json beside it). It is not written to again.
"""

import hashlib
import json
import os
import shutil
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec

SQUARE = 24
WORK = ".work"
# How much of a period is held in memory, unpacked, while one file of it is written.
FILE_BYTES = 300_000_000


class Refused(Exception):
    """The source does not hold the period, or not all of it, and it is not to be stored yet."""


def same(a, b):
    """True when two float32 arrays hold the same bits, any blank counting as blank."""
    if a.shape != b.shape:
        return False
    bits = a.view("<u4") == b.view("<u4")
    return bool(bits.all()) or bool((bits | (np.isnan(a) & np.isnan(b))).all())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, content):
    """Replace a JSON file in one step, so a reader never sees half of one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".new")
    with open(temporary, "w") as file:
        json.dump(content, file, indent=1, ensure_ascii=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    _sync_one(path.parent)


def data_path(root, source, field, period):
    return Path(root) / source / field / period[:4] / f"{period}.zarr"


def manifest_path(root, source, field, period):
    return Path(root) / source / field / period[:4] / f"{period}.json"


def held(root, source, field, period):
    """A period counts as held only with its manifest, which is written last."""
    return manifest_path(root, source, field, period).is_file()


def _axis(group, name, values, dtype, attributes):
    values = np.asarray(values, dtype=dtype)
    array = group.create_array(name, shape=values.shape, chunks=values.shape, dtype=dtype,
                               dimension_names=(name,), attributes=attributes)
    array[:] = values


def rows_per_file(layout):
    """Whole squares of latitude that fit in FILE_BYTES, at least one."""
    row = int(np.prod(layout.lead)) * len(layout.lon) * 4
    return max(1, FILE_BYTES // (row * SQUARE)) * SQUARE


def _create(path, field, layout, attributes):
    group = zarr.open_group(str(path), mode="w", zarr_format=3, attributes=attributes)
    for name in layout.dims:
        kind = ({"units": "hours", "long_name": "hours after the run"} if name == "step" else
                {"units": "hours since 1970-01-01", "calendar": "proleptic_gregorian"})
        _axis(group, name, layout.coords[name], "int64", kind)
    _axis(group, "latitude", layout.lat, "float64", {"units": "degrees_north"})
    _axis(group, "longitude", layout.lon, "float64", {"units": "degrees_east"})
    columns = -(-len(layout.lon) // SQUARE) * SQUARE
    rows = min(rows_per_file(layout), -(-len(layout.lat) // SQUARE) * SQUARE)
    group.create_array(
        field["id"], shape=layout.shape, dtype="float32", fill_value=float("nan"),
        chunks=layout.lead + (rows, columns),
        serializer=ShardingCodec(
            chunk_shape=layout.lead + (SQUARE, SQUARE),
            codecs=[BytesCodec(), BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle", typesize=4)]),
        filters=None, compressors=None,
        dimension_names=layout.dims + ("latitude", "longitude"),
        attributes={"long_name": field["label"], "units": field["units"], "source_name": field["name"]})
    return group


def _spans(flags):
    """Positions that are set, as [first, last] pairs."""
    spans = []
    for i in np.flatnonzero(flags).tolist():
        if spans and spans[-1][1] == i - 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return spans


def _sync_one(path):
    """Make sure a file, or the list of names in a folder, has reached the disk."""
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _sync_all(folder):
    for path in [*folder.rglob("*"), folder]:
        _sync_one(path)


def _bring_all(reader, field, layout, turned, pool, gaps):
    """Fetch every global field into the open file `turned`. Returns which ones are missing;
    more than `gaps` of them are refused."""
    rows, columns = len(layout.lat), len(layout.lon)
    missing = np.zeros(len(layout.keys), bool)

    def bring(i):
        values = reader.fetch(field, layout.keys[i])
        if values is None:
            missing[i] = True
            if (count := int(missing.sum())) > gaps:
                # A closed address or a passing fault looks the same as a true gap, so a person
                # decides, by naming the period in the description. The rest need not be fetched.
                raise Refused(f"number {i + 1} of its {len(layout.keys)} hours or steps is not at the "
                              f"source, which makes at least {count}, and {gaps} accepted")
            values = np.full((rows, columns), np.nan, "<f4")
        if values.shape != (rows, columns) or values.dtype != np.dtype("<f4"):
            raise ValueError(f"field {i} arrived as {values.dtype} {values.shape}")
        data = memoryview(np.ascontiguousarray(values)).cast("B")
        offset = i * rows * columns * 4
        while data:
            written = os.pwrite(turned, data, offset)
            data, offset = data[written:], offset + written

    tasks = []
    try:
        for i in range(len(layout.keys)):
            tasks.append(pool.submit(bring, i))
        for task in as_completed(tasks):
            task.result()
    except BaseException:
        # Nothing may still be writing when the file is closed and removed.
        for task in tasks:
            task.cancel()
        for task in tasks:
            if not task.cancelled():
                task.exception()
        raise
    return missing


def store_period(root, source, field, period, reader, pool, version, now, gaps):
    """Download, write, check and publish one period. Returns its manifest."""
    layout = reader.layout(field, period)
    rows, columns, count = len(layout.lat), len(layout.lon), len(layout.keys)
    work = Path(root) / WORK / f"{source['id']}.{field['id']}.{period}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        # Global fields arrive one hour at a time and leave as squares that hold every hour.
        # Turning them round on disk keeps memory small.
        turned = os.open(work / "fields", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            missing = _bring_all(reader, field, layout, turned, pool, gaps)
            if missing.all():
                raise Refused("nothing of it is at the source")
            built = work / "data.zarr"
            array = _create(built, field, layout, {
                "source": source["id"], "title": source["title"], "credit": source["credit"],
                "licence": source["licence"], "period": period})[field["id"]]
            step = rows_per_file(layout)
            for first in range(0, rows, step):
                last = min(first + step, rows)
                size = (last - first) * columns * 4
                values = np.empty((count, last - first, columns), "<f4")
                for i in range(count):
                    piece = os.pread(turned, size, (i * rows + first) * columns * 4)
                    values[i] = np.frombuffer(piece, "<f4").reshape(last - first, columns)
                values = values.reshape(layout.lead + (last - first, columns))
                array[..., first:last, :] = values
                # Opened afresh, so that what is compared comes from the file.
                stored = zarr.open_array(str(built / field["id"]), mode="r")[..., first:last, :]
                if not same(values, stored):
                    raise ValueError(f"rows {first} to {last} read back differently")
            files = {str(p.relative_to(built)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in sorted(built.rglob("*")) if p.is_file()}
        finally:
            os.close(turned)
        _sync_all(built)

        lead = layout.coords[layout.dims[0]]
        manifest = {
            "source": source["id"], "field": field["id"], "period": period,
            "first_hour": int(lead[0]), "last_hour": int(lead[-1]), "shape": list(layout.shape),
            "fields_expected": count, "fields_missing": int(missing.sum()), "missing": _spans(missing),
            "rounding": "none; values as 32-bit floating point numbers", "checked": "every value compared with the download after writing",
            "stored_at": now, "engine_version": version,
            "bytes": sum(f["bytes"] for f in files.values()), "files": files,
        }
        final = data_path(root, source["id"], field["id"], period)
        final.parent.mkdir(parents=True, exist_ok=True)
        # Without a manifest this can only be the remains of a run that was cut off here.
        shutil.rmtree(final, ignore_errors=True)
        os.rename(built, final)
        # The manifest says "held", so it must not reach the disk before the data has.
        _sync_one(final.parent)
        write_json(manifest_path(root, source["id"], field["id"], period), manifest)
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def verify_period(root, manifest):
    """Compare a stored period with its manifest. Returns a list of what is wrong."""
    base = data_path(root, manifest["source"], manifest["field"], manifest["period"])
    wrong = []
    for name, expected in manifest["files"].items():
        path = base / name
        if not path.is_file():
            wrong.append(f"{path}: missing")
        elif path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            wrong.append(f"{path}: changed")
    return wrong
