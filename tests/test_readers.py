import datetime as dt
import json

import eccodes
import numcodecs
import numpy as np
import pytest

from archive import readers
from archive.net import Client, Unavailable, Unusable

BLOSC = numcodecs.Blosc(cname="lz4", clevel=5)


def put_zarr(server, base, arrays):
    """Publish arrays the way the public stores do: one chunk per leading index."""
    metadata = {}
    for name, (values, lead, attributes) in arrays.items():
        chunks = [1] * lead + list(values.shape[lead:])
        metadata[f"{name}/.zarray"] = {
            "chunks": chunks, "shape": list(values.shape), "dtype": values.dtype.str, "order": "C",
            "filters": None, "compressor": BLOSC.get_config(), "fill_value": None, "zarr_format": 2}
        metadata[f"{name}/.zattrs"] = attributes
        for index in np.ndindex(*values.shape[:lead]):
            key = ".".join(map(str, index + (0,) * (values.ndim - lead)))
            server.files[f"{base}/{name}/{key}"] = BLOSC.encode(np.ascontiguousarray(values[index]))
    server.files[f"{base}/.zmetadata"] = json.dumps({"metadata": metadata}).encode()


def era5(server, shift=0):
    values = np.arange(48 * 3 * 4, dtype="<f4").reshape(48, 3, 4)
    values[5] = np.nan
    put_zarr(server, "/era5", {
        "wind": (values, 1, {}),
        "time": (np.arange(48) + shift, 0, {"units": "hours since 2020-01-31 00:00:00"}),
        "latitude": (np.array([90, 0, -90], "<f4"), 0, {}),
        "longitude": (np.array([0, 90, 180, 270], "<f4"), 0, {})})
    server.files["/era5/.zattrs"] = json.dumps(
        {"valid_time_stop": "2020-01-31", "valid_time_stop_era5t": "2020-02-01"}).encode()
    source = {"url": server.url + "/era5", "first": "2020-01-31"}
    return readers.Era5Zarr(source, Client()), values


def test_a_store_that_counts_from_elsewhere_is_refused(server):
    with pytest.raises(ValueError, match="time axis"):
        era5(server, shift=24)


def test_era5_hours_dates_and_blank_hours(server):
    reader, values = era5(server)
    assert reader.settled() == dt.date(2020, 1, 31) and reader.newest() == dt.date(2020, 2, 1)
    layout = reader.layout({"name": "wind"}, "2020-01")
    assert layout.shape == (24, 3, 4)
    assert (reader.fetch({"name": "wind"}, layout.keys[7]) == values[7]).all()
    assert reader.fetch({"name": "wind"}, layout.keys[5]) is None
    assert reader.fetch({"name": "wind"}, dt.datetime(2020, 3, 1)) is None


@pytest.mark.parametrize("turned", [False, True])
def test_past_forecasts_find_their_run(server, turned):
    values = np.random.default_rng(0).random((3, 2, 3, 4)).astype("<f4")
    values[2, 0] = np.nan
    dims = ["time", "prediction_timedelta", "latitude", "longitude"]
    put_zarr(server, "/f", {
        "wind": (values.swapaxes(2, 3) if turned else values, 2,
                 {"_ARRAY_DIMENSIONS": dims[:2] + (dims[:1:-1] if turned else dims[2:])}),
        "time": (np.array([0, 12, 36]), 0, {"units": "hours since 2020-01-01"}),
        "prediction_timedelta": (np.array([0, 6]), 0, {"units": "hours"}),
        "latitude": (np.array([-90.0, 0, 90]), 0, {}), "longitude": (np.array([0.0, 90, 180, 270]), 0, {})})
    source = {"url": server.url + "/f", "first": "2020-01-01", "last": "2020-01-03", "run_hour": 12}
    reader = readers.ForecastZarr(source, Client())
    layout = reader.layout({"name": "wind"}, "2020-01-02")
    assert layout.shape == (1, 2, 3, 4) and layout.coords["step"] == [0, 6]
    assert (reader.fetch({"name": "wind"}, layout.keys[1]) == values[2, 1]).all()
    assert reader.fetch({"name": "wind"}, layout.keys[0]) is None  # blank all over
    # The run of 12 UTC on 3 January is not in the store.
    assert reader.fetch({"name": "wind"}, reader.layout({"name": "wind"}, "2020-01-03").keys[0]) is None


def grib(name, step, values, date=20240301):
    message = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    for key, value in {"dataDate": date, "dataTime": 1200, "Ni": 8, "Nj": 5,
                       "latitudeOfFirstGridPointInDegrees": 90, "latitudeOfLastGridPointInDegrees": -90,
                       "longitudeOfFirstGridPointInDegrees": 180, "longitudeOfLastGridPointInDegrees": 135,
                       "iDirectionIncrementInDegrees": 45, "jDirectionIncrementInDegrees": 45,
                       "shortName": name, "stepRange": str(step), "bitsPerValue": 16}.items():
        eccodes.codes_set(message, key, value)
    if np.isnan(values).any():
        eccodes.codes_set(message, "bitmapPresent", 1)
        eccodes.codes_set(message, "missingValue", 9999)
        values = np.where(np.isnan(values), 9999, values)
    eccodes.codes_set_values(message, values.astype("f8").ravel())
    body = eccodes.codes_get_message(message)
    eccodes.codes_release(message)
    return body


@pytest.fixture
def open_data(server):
    values = {"10u": np.arange(40.0).reshape(5, 8), "msl": np.arange(40.0).reshape(5, 8) + 1000}
    values["10u"][2, 3] = np.nan
    for step in (0, 3):
        body, lines = b"", []
        for name, field in values.items():
            message = grib(name, step, field + step)
            lines.append(json.dumps({"param": name, "levtype": "sfc", "_offset": len(body), "_length": len(message)}))
            body += message
        lines.append(json.dumps({"param": "10u", "levtype": "pl", "_offset": 0, "_length": 1}))
        base = f"/one/20240301/12z/new/oper/20240301120000-{step}h-oper-fc"
        server.files[base + ".index"], server.files[base + ".grib2"] = "\n".join(lines).encode(), body
    source = {"urls": [server.url + "/one", server.url + "/two"], "fields": [{"stream": "oper"}], "first": "2024-01-01", "grid": 45, "run_hour": 12, "steps": [[0, 3, 3]],
              "paths": [{"from": "2024-01-01", "path": "old"}, {"from": "2024-03-01", "path": "new"}]}
    return readers.ForecastGrib(source, Client(), today=dt.date(2024, 3, 2)), values, server


def test_grib_fields_are_found_and_decoded(open_data):
    reader, values, server = open_data
    assert reader.settled() == dt.date(2024, 3, 1)
    field = {"name": "10u", "stream": "oper"}
    layout = reader.layout(field, "2024-03-01")
    assert layout.shape == (1, 2, 5, 8) and list(layout.lon[:2]) == [-180, -135]
    got = reader.fetch(field, layout.keys[1])
    assert got.dtype == np.float32 and np.isnan(got[2, 3])
    np.testing.assert_allclose(got, values["10u"] + 3, atol=1e-3)
    with pytest.raises(Unusable, match="does not list swh"):  # a name that is new, or an index cut short
        reader.fetch({"name": "swh", "stream": "oper"}, layout.keys[0])
    other = {"name": "none", "other_names": ["msl"], "stream": "oper"}
    np.testing.assert_allclose(reader.fetch(other, layout.keys[0]), values["msl"], atol=0.01)


def test_a_message_must_be_what_was_asked_for(open_data):
    reader, values, _ = open_data
    run, field = dt.datetime(2024, 3, 1, 12), values["msl"]
    reader._decode(grib("msl", 3, field), "msl", run, 3)
    for body, name, step in ((grib("msl", 3, field, date=20240302), "msl", 3), (grib("msl", 3, field), "msl", 6),
                             (grib("msl", 3, field), "10u", 3)):
        with pytest.raises(ValueError, match="asked for"):
            reader._decode(body, name, run, step)
    reader.lat = reader.lat[:-1]
    with pytest.raises(ValueError, match="unexpected grid"):
        reader._decode(grib("msl", 3, field), "msl", run, 3)


def test_an_index_that_points_wrong_is_refused(open_data):
    reader, _, server = open_data
    path = "/one/20240301/12z/new/oper/20240301120000-0h-oper-fc.index"
    server.files[path] = server.files[path].replace(b'"10u", "levtype": "sfc"', b'"x", "levtype": "sfc"') \
        .replace(b'"msl"', b'"10u"')
    with pytest.raises(ValueError, match="asked for"):
        reader.fetch({"name": "10u", "stream": "oper"}, (dt.datetime(2024, 3, 1, 12), 0))


NAME = "/20240301/12z/new/oper/20240301120000-3h-oper-fc"


def test_what_one_mirror_lacks_comes_from_the_other(open_data):
    reader, values, server = open_data
    field, key = {"name": "10u", "stream": "oper"}, (dt.datetime(2024, 3, 1, 12), 3)
    for end in (".index", ".grib2"):
        server.files["/two" + NAME + end] = server.files["/one" + NAME + end]
    for lost in (".index", ".grib2"):
        reader.indexes.clear()
        kept = server.files.pop("/one" + NAME + lost)
        np.testing.assert_allclose(reader.fetch(field, key), values["10u"] + 3, atol=1e-3)
        server.files["/one" + NAME + lost] = kept
    # A cut index and damaged data on one mirror, whole ones on the other.
    for hurt, body in ((".index", b""), (".index", b'{"param": "10'), (".grib2", b"GRIB" + bytes(5000))):
        reader.indexes.clear()
        kept, server.files["/one" + NAME + hurt] = server.files["/one" + NAME + hurt], body
        np.testing.assert_allclose(reader.fetch(field, key), values["10u"] + 3, atol=1e-3)
        server.files["/one" + NAME + hurt] = kept


def test_a_field_that_is_blank_everywhere_is_not_data(open_data):
    reader, values, server = open_data
    field, key = {"name": "10u", "stream": "oper"}, (dt.datetime(2024, 3, 1, 12), 3)
    good = {end: server.files["/one" + NAME + end] for end in (".index", ".grib2")}
    blank = grib("10u", 3, np.full((5, 8), np.nan))
    server.files["/one" + NAME + ".grib2"] = blank
    server.files["/one" + NAME + ".index"] = json.dumps(
        {"param": "10u", "levtype": "sfc", "_offset": 0, "_length": len(blank)}).encode()
    reader.indexes.clear()
    assert reader.fetch(field, key) is None
    server.files |= {"/two" + NAME + end: body for end, body in good.items()}
    reader.indexes.clear()
    np.testing.assert_allclose(reader.fetch(field, key), values["10u"] + 3, atol=1e-3)


def test_a_silent_mirror_is_asked_last_for_an_hour(open_data, monkeypatch):
    reader, values, server = open_data
    reader.client = Client(tries=1, pause=0.01)
    field, key = {"name": "10u", "stream": "oper"}, (dt.datetime(2024, 3, 1, 12), 3)
    for end in (".index", ".grib2"):
        server.files["/two" + NAME + end] = server.files["/one" + NAME + end]
    server.faults["/one" + NAME + ".index"] = [500]
    reader.indexes.clear()
    for _ in range(3):
        np.testing.assert_allclose(reader.fetch(field, key), values["10u"] + 3, atol=1e-3)
    one, two = reader.mirrors
    assert reader._by_trust() == [two, one] and (one, *key, "oper") not in reader.indexes
    reader.failed_at[two] = reader.failed_at[one] + 1
    assert reader._by_trust() == [one, two]
    now = readers.time.monotonic()
    monkeypatch.setattr(readers.time, "monotonic", lambda: now + 3700)
    assert reader._by_trust() == [one, two]


def test_a_lost_index_or_a_busy_mirror_is_not_a_gap(open_data):
    reader, _, server = open_data
    field, key = {"name": "10u", "stream": "oper"}, (dt.datetime(2024, 3, 1, 12), 3)
    reader.indexes.clear()
    del server.files["/one" + NAME + ".index"]
    with pytest.raises(Unusable, match="no index"):
        reader.fetch(field, key)
    del server.files["/one" + NAME + ".grib2"]
    reader.indexes.clear()
    server.faults["/two" + NAME + ".index"] = [403]
    with pytest.raises(Exception, match="403"):
        reader.fetch(field, key)
    assert reader.fetch(field, key) is None


def test_silence_ends_the_search_for_the_newest_run_at_once(server):
    source = {"urls": [server.url + "/a", server.url + "/b"], "fields": [{"stream": "oper"}], "first": "2024-01-01",
              "grid": 45, "run_hour": 12, "steps": [[0, 3, 3]], "paths": [{"from": "2024-01-01", "path": "new"}]}
    for mirror in ("/a", "/b"):
        server.faults[mirror + NAME + ".index"] = [503] * 9
    with pytest.raises(Unavailable, match="503"):
        readers.ForecastGrib(source, Client(tries=2, pause=0.01), today=dt.date(2024, 3, 2))
    assert len(server.asked) == 4


def test_a_silent_mirror_is_asked_once_in_that_search(server):
    source = {"urls": [server.url + "/a", server.url + "/b"], "fields": [{"stream": "oper"}], "first": "2024-01-01",
              "grid": 45, "run_hour": 12, "steps": [[0, 3, 3]], "paths": [{"from": "2024-01-01", "path": "new"}]}
    server.faults["/a" + NAME + ".index"] = [503] * 9
    with pytest.raises(Unusable, match="last 30 days"):
        readers.ForecastGrib(source, Client(tries=2, pause=0.01), today=dt.date(2024, 3, 2))
    assert sum(path.startswith("/a") for path in server.asked) == 2


def test_the_newest_run_is_asked_for_and_not_assumed(open_data):
    _, _, server = open_data
    source = {"urls": [server.url + "/busy", server.url + "/one"], "fields": [{"stream": "oper"}], "first": "2024-01-01", "grid": 45,
              "run_hour": 12, "steps": [[0, 3, 3]], "paths": [{"from": "2024-01-01", "path": "new"}]}
    # Trouble with the first mirror does not hide what the second has.
    server.faults["/busy" + NAME + ".index"] = [403]
    assert readers.ForecastGrib(source, Client(), today=dt.date(2024, 3, 9)).settled() == dt.date(2024, 3, 1)
    with pytest.raises(Unusable, match="last 30 days"):
        readers.ForecastGrib(source, Client(), today=dt.date(2024, 6, 9))


def test_periods_keep_to_the_span_of_source_and_field():
    source = {"first": "2024-01-31", "last": "2024-02-02"}
    assert len(readers.period_days("2024-02")) == 29
    assert readers.period_days("2024-02-10") == [dt.date(2024, 2, 10)]
    assert [d.day for d in readers.days_on_offer(source, {}, "2024-02")] == [1, 2]
    assert readers.days_on_offer(source, {"first": "2024-02-02"}, "2024-02-01") == []
    assert readers.days_on_offer(source | {"absent": ["2024-02-01"]}, {}, "2024-02-01") == []
    assert readers.days_on_offer(source, {"absent": ["2024-02-01"]}, "2024-02-01") == []
    assert readers.days_on_offer(source, {"absent": ["2024-02"]}, "2024-02") == []
