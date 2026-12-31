import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import xarray

from archive import store
from archive.readers import Layout

SOURCE = {"id": "s", "title": "t", "credit": "c", "licence": "l", "first": "2020-01-01"}
FIELD = {"id": "f", "name": "far", "label": "F", "units": "m"}


class Reader:
    def __init__(self, world, runs=False, gaps=()):
        self.world, self.runs, self.gaps = world, runs, set(gaps)
        generator = np.random.default_rng(1)
        shape = (12, 49, 60)
        self.values = generator.normal(0, 10, shape).astype("<f4")
        self.values[:, 5:9, 7:30] = np.nan
        self.values[3, 0, 0] = -0.0

    def layout(self, field, period):
        dims, coords = (("run", "step"), {"run": [438288, 438312], "step": [0, 3, 6, 9, 12, 15]}) if self.runs \
            else (("time",), {"time": list(range(438288, 438300))})
        return Layout(dims, coords, *self.world, list(range(12)))

    def fetch(self, field, key):
        return None if key in self.gaps else self.values[key]


def keep(root, reader, gaps=0):
    with ThreadPoolExecutor(4) as pool:
        return store.store_period(root, SOURCE, FIELD, "2020-01-01", reader, pool, "0", "now", gaps)


@pytest.mark.parametrize("runs", [False, True])
@pytest.mark.parametrize("file_bytes", [1, 300_000_000])
def test_every_value_comes_back_exactly(tmp_path, world, monkeypatch, runs, file_bytes):
    monkeypatch.setattr(store, "FILE_BYTES", file_bytes)
    reader = Reader(world, runs)
    keep(tmp_path, reader)
    opened = xarray.open_zarr(store.data_path(tmp_path, "s", "f", "2020-01-01"), consolidated=False)
    values = opened.f.values
    assert values.dtype == np.float32
    assert (values.reshape(12, 49, 60).view("<u4") == reader.values.view("<u4")).all()
    assert opened.f.dims == (("run", "step") if runs else ("time",)) + ("latitude", "longitude")
    assert str(opened[opened.f.dims[0]].values[0]).startswith("2020-01-01T00")


def test_a_period_with_gaps_is_refused_or_listed(tmp_path, world):
    with pytest.raises(store.Refused, match="number [34] of its 12|number 10 of its 12"):
        keep(tmp_path, Reader(world, gaps=[2, 3, 9]))
    assert not store.held(tmp_path, "s", "f", "2020-01-01")
    # A person accepted two, so a third is a new fault.
    with pytest.raises(store.Refused, match="at least 3, and 2 accepted"):
        keep(tmp_path, Reader(world, gaps=[2, 3, 9]), gaps=2)
    manifest = keep(tmp_path, Reader(world, gaps=[2, 3, 9]), gaps=3)
    assert manifest["fields_missing"] == 3 and manifest["missing"] == [[2, 3], [9, 9]]
    opened = xarray.open_zarr(store.data_path(tmp_path, "s", "f", "2020-01-01"), consolidated=False)
    assert np.isnan(opened.f.values[[2, 3, 9]]).all()


def test_a_period_wholly_absent_is_never_taken_for_held(tmp_path, world):
    # A renamed or closed address looks just like this.
    with pytest.raises(store.Refused, match="nothing of it"):
        keep(tmp_path, Reader(world, gaps=range(12)), gaps=12)
    assert not store.held(tmp_path, "s", "f", "2020-01-01")


def test_a_failed_download_leaves_nothing(tmp_path, world):
    reader = Reader(world)
    reader.fetch = lambda field, key: 1 / 0
    with pytest.raises(ZeroDivisionError):
        keep(tmp_path, reader)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_wrong_write_is_caught(tmp_path, world, monkeypatch):
    # What is read back differs from what was sent: the period must not be published.
    real = store.zarr.open_array
    class Bent:
        def __init__(self, array): self.array = array
        def __getitem__(self, place):
            values = self.array[place]
            values[-1, -1, -1] += 1
            return values
    monkeypatch.setattr(store.zarr, "open_array", lambda *a, **k: Bent(real(*a, **k)))
    with pytest.raises(ValueError, match="read back differently"):
        keep(tmp_path, Reader(world))
    assert not store.held(tmp_path, "s", "f", "2020-01-01")


def test_the_manifest_comes_after_the_data(tmp_path, world, monkeypatch):
    seen = []
    real = store.write_json
    def write(path, content):
        data = store.data_path(tmp_path, "s", "f", "2020-01-01")
        seen.append((data / "zarr.json").is_file() and (data / "f" / "zarr.json").is_file())
        real(path, content)
    monkeypatch.setattr(store, "write_json", write)
    keep(tmp_path, Reader(world))
    assert seen == [True]


def test_nothing_still_writes_when_a_download_has_failed(tmp_path, world, monkeypatch):
    # The number of a closed file is given to the next one opened: a late write would land there.
    reader, writing = Reader(world), []
    def fetch(field, key):
        if key == 0:
            raise OSError("cut")
        writing.append(key)
        time.sleep(0.3)
        writing.remove(key)
        return reader.values[key]
    reader.fetch = fetch
    real, at_close = store.os.close, []
    monkeypatch.setattr(store.os, "close", lambda n: (at_close.append(list(writing)), real(n)))
    with ThreadPoolExecutor(4) as pool, pytest.raises(OSError, match="cut"):
        store.store_period(tmp_path, SOURCE, FIELD, "2020-01-01", reader, pool, "0", "now", False)
    assert at_close and not any(at_close)


def test_verify_finds_a_changed_and_a_lost_file(tmp_path, world):
    manifest = keep(tmp_path, Reader(world))
    assert store.verify_period(tmp_path, manifest) == []
    base = store.data_path(tmp_path, "s", "f", "2020-01-01")
    biggest = max((p for p in base.rglob("*") if p.is_file()), key=lambda p: p.stat().st_size)
    body = bytearray(biggest.read_bytes())
    body[len(body) // 2] ^= 1
    biggest.write_bytes(body)
    (base / "zarr.json").unlink()
    wrong = store.verify_period(tmp_path, manifest)
    assert len(wrong) == 2 and any("changed" in w for w in wrong) and any("missing" in w for w in wrong)


def test_same_minds_every_bit_but_not_the_kind_of_blank():
    a = np.array([0.0, np.nan], "<f4")
    b = a.copy()
    b.view("<u4")[1] ^= 1
    assert store.same(a, b)
    assert not store.same(np.array([0.0], "<f4"), np.array([-0.0], "<f4"))
    assert not store.same(np.array([1.0], "<f4"), np.array([np.nan], "<f4"))
