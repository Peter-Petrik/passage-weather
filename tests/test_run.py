import datetime as dt
import json
import os
import signal
import threading

import numpy as np
import pytest

from archive import run as job
from archive.__main__ import main
from archive.net import Unavailable
from archive.readers import READERS, Layout, hours_since_epoch, run_times, days_on_offer


class Fake:
    """A source whose values follow from the date; `gaps` holds the keys it lacks."""
    final = dt.date(2020, 3, 14)
    gaps = set()
    broken = False
    noise = False

    def __init__(self, source, client):
        if self.broken:
            raise OSError("no answer")
        self.source, self.client = source, client

    def settled(self):
        return self.final

    newest = settled

    def layout(self, field, period):
        lat, lon = np.linspace(90, -90, 25), np.arange(30.0)
        if self.source["period"] == "day":
            runs = run_times(self.source, field, period)
            return Layout(("run", "step"), {"run": [hours_since_epoch(r) for r in runs], "step": [0, 3]},
                          lat, lon, [(r, s) for r in runs for s in (0, 3)])
        times = [dt.datetime(d.year, d.month, d.day, h) for d in days_on_offer(self.source, field, period) for h in range(24)]
        return Layout(("time",), {"time": [hours_since_epoch(t) for t in times]}, lat, lon, [(t, 0) for t in times])

    def fetch(self, field, key):
        if self.noise:
            os.write(2, b"a library speaks up\n")
        if key in self.gaps:
            return None
        return np.full((25, 30), hours_since_epoch(key[0]) % 1000 + key[1], "<f4")


def source(name, period):
    return {"id": name, "title": name, "kind": "k", "reader": "fake", "area": "globe", "grid": 1, "first": "2020-01-01",
            "period": period, "run_hour": 12, "licence": "l", "credit": "c",
            "fields": [{"id": "a", "name": "a", "label": "A", "units": "m"},
                       {"id": "b", "name": "b", "label": "B", "units": "m", "first": "2020-03-01"}]}


@pytest.fixture
def small(monkeypatch):
    sources = {"months": source("months", "month"), "days": source("days", "day")}
    monkeypatch.setitem(READERS, "fake", Fake)
    monkeypatch.setattr(job, "load_sources", lambda: sources)
    monkeypatch.setattr(job, "load_plan", lambda: [{"source": "months", "from": "2020-01-01"},
                                                   {"source": "days", "from": "2020-02-27"}])
    monkeypatch.setattr(Fake, "gaps", set())
    monkeypatch.setattr(Fake, "broken", False)
    monkeypatch.setattr(Fake, "final", dt.date(2020, 3, 14))
    return sources


def go(root, **options):
    problems, go.summary = job.run(root, options.pop("hours", 1), 0, 4, options.pop("keep", 0), **options)
    return problems


def test_what_is_final_is_stored_once_and_reported(small, tmp_path):
    assert go(tmp_path) == []
    status = json.loads((tmp_path / "status.json").read_text())["sources"]
    # March has not ended by 14 March, so its month waits; its days do not.
    assert status["months"]["fields"]["a"]["held"] == [["2020-01-01", "2020-02-29"]]
    assert status["months"]["fields"]["b"]["held"] == [] and status["months"]["latest"] is None
    assert status["days"]["fields"]["a"]["held"] == [["2020-02-27", "2020-03-14"]]
    assert status["days"]["latest"] == "2020-03-14"
    assert status["days"]["source_offers"]["final_to"] == "2020-03-14"
    before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*/*/*/*.json")}
    assert go(tmp_path) == []
    assert go.summary.startswith("0 stored") and "everything wanted is held" in go.summary
    assert json.loads((tmp_path / "status.json").read_text())["last_run"] == {"summary": go.summary, "problems": []}
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.glob("*/*/*/*.json")}


def test_new_days_are_added_and_nothing_else_touched(small, tmp_path, monkeypatch):
    go(tmp_path)
    monkeypatch.setattr(Fake, "final", dt.date(2020, 3, 31))
    assert go(tmp_path) == []
    assert go.summary.startswith("36 stored")  # 17 days of two fields, and March of two fields


def test_an_incomplete_month_is_reported_and_tried_again(small, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "gaps", {(dt.datetime(2020, 2, 3, 5), 0)})
    problems = go(tmp_path, only_source="months")
    assert len(problems) == 1 and "2020-02: number 54 of its 696" in problems[0]
    assert "1 could not be stored" in go.summary
    monkeypatch.setattr(Fake, "gaps", set())
    assert go(tmp_path, only_source="months") == []


def test_a_gap_is_stored_only_once_a_person_has_named_it(small, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "gaps", {(dt.datetime(2020, 3, 2, 12), 0)})
    for _ in range(2):
        assert len(go(tmp_path)) == 2
        a = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["fields"]["a"]
        assert a["held"] == [["2020-02-27", "2020-03-01"], ["2020-03-03", "2020-03-14"]]
    for field in small["days"]["fields"]:
        field["incomplete"] = {"2020-03-02": 1}
    assert go(tmp_path) == []
    a = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["fields"]["a"]
    assert a["held"] == [["2020-02-27", "2020-03-14"]] and a["incomplete_at_source"] == [["2020-03-02", "2020-03-02"]]


def test_a_day_that_is_nowhere_is_not_held_until_someone_says_so(small, tmp_path, monkeypatch):
    lost = dt.datetime(2020, 3, 14, 12)
    monkeypatch.setattr(Fake, "gaps", {(lost, 0), (lost, 3)})
    assert len(go(tmp_path)) == 2 and len(go(tmp_path)) == 2
    days = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]
    assert days["latest"] == "2020-03-13" and days["fields"]["a"]["last"] == "2020-03-13"
    small["days"]["absent"] = ["2020-03-14"]
    assert go(tmp_path) == []
    days = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]
    assert days["fields"]["a"]["absent_at_source"] == [["2020-03-14", "2020-03-14"]]


def test_a_month_can_be_named_as_absent(small, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "gaps", {(dt.datetime(2020, 1, 1) + dt.timedelta(hours=h), 0) for h in range(744)})
    assert len(go(tmp_path, only_source="months")) == 1
    small["months"]["fields"][0]["absent"] = ["2020-01"]
    assert go(tmp_path, only_source="months") == []
    a = json.loads((tmp_path / "status.json").read_text())["sources"]["months"]["fields"]["a"]
    assert a["absent_at_source"] == [["2020-01-01", "2020-01-31"]] and a["held"] == [["2020-02-01", "2020-02-29"]]


def test_latest_is_a_day_that_every_field_has(small, tmp_path, monkeypatch):
    real = Fake.fetch
    monkeypatch.setattr(Fake, "fetch", lambda self, field, key: None if field["id"] == "b"
                        and key[0].day == 13 else real(self, field, key))
    go(tmp_path)
    monkeypatch.setattr(Fake, "fetch", lambda self, field, key: None if field["id"] == "a"
                        and key[0].day == 15 else real(self, field, key))
    monkeypatch.setattr(Fake, "final", dt.date(2020, 3, 15))
    # Now b misses the 13th or holds it, and a misses the 15th, although b reaches the 15th.
    go(tmp_path)
    assert json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["latest"] == "2020-03-14"


def test_an_unforeseen_error_costs_one_period_only(small, tmp_path, monkeypatch):
    real = Fake.fetch
    def fetch(self, field, key):
        if key[0] == dt.datetime(2020, 3, 14, 12):
            raise KeyError("odd")
        return real(self, field, key)
    monkeypatch.setattr(Fake, "fetch", fetch)
    problems = go(tmp_path, only_source="days")
    assert len(problems) == 2 and all("KeyError" in p for p in problems)
    assert json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["latest"] == "2020-03-13"


def test_a_source_that_fails_throughout_does_not_block_the_next(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GIVE_UP_AFTER", {"silent": 2, "answered": 99})
    class Failing(Fake):
        def fetch(self, field, key):
            raise Unavailable("HTTP 503")
    monkeypatch.setitem(READERS, "failing", Failing)
    small["months"]["reader"] = "failing"
    assert "months: 2 failures in a row" in go(tmp_path)[0]
    assert json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["latest"] == "2020-03-14"


def test_a_source_that_is_down_does_not_stop_the_rest(small, tmp_path, monkeypatch):
    class Down(Fake):
        broken = True
    monkeypatch.setitem(READERS, "down", Down)
    small["months"]["reader"] = "down"
    problems = go(tmp_path)
    assert len(problems) == 1 and "months cannot be read" in problems[0]
    assert json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["latest"] == "2020-03-14"


def test_a_stretch_of_bad_days_does_not_hide_the_older_ones(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GIVE_UP_AFTER", {"silent": 2, "answered": 99})
    real = Fake.fetch
    def fetch(self, field, key):
        if key[0].date() > dt.date(2020, 3, 8):
            raise ValueError("damaged")
        return real(self, field, key)
    monkeypatch.setattr(Fake, "fetch", fetch)
    assert len(go(tmp_path, only_source="days")) == 12
    status = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]
    assert status["fields"]["a"]["held"] == [["2020-02-27", "2020-03-08"]]


def test_days_that_never_answer_do_not_block_what_is_older(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GIVE_UP_AFTER", {"silent": 2, "answered": 99})
    job.random.seed(1)
    real = Fake.fetch
    def fetch(self, field, key):
        if key[0].date() > dt.date(2020, 3, 8):
            raise Unavailable("HTTP 500")
        return real(self, field, key)
    monkeypatch.setattr(Fake, "fetch", fetch)
    for _ in range(40):
        problems = go(tmp_path, only_source="days")
        assert "2 failures in a row" in problems[0] and sum("in a row" in p for p in problems) == 1
        assert len(problems) < 13  # some of the twelve bad ones are left out
    fields = json.loads((tmp_path / "status.json").read_text())["sources"]["days"]["fields"]
    # No good day is passed over for ever.
    assert fields["a"]["held"] == [["2020-02-27", "2020-03-08"]] and fields["b"]["last"] == "2020-03-08"


def test_a_source_that_answers_only_errors_is_given_up_in_the_end(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GIVE_UP_AFTER", {"silent": 2, "answered": 5})
    monkeypatch.setattr(job, "SHOWN", 3)
    monkeypatch.setattr(Fake, "fetch", lambda *a: 1 / 0)
    problems = go(tmp_path, only_source="days")
    assert "days: 5 failures in a row" in problems[0] and len(problems) == 4 and problems[3].endswith("more")


def test_silence_has_to_be_unbroken_to_count(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GIVE_UP_AFTER", {"silent": 4, "answered": 99})
    real = Fake.fetch
    def fetch(self, field, key):
        if key[0].day % 2:
            raise Unavailable("HTTP 503")
        return real(self, field, key)
    monkeypatch.setattr(Fake, "fetch", fetch)
    assert not any("in a row" in p for p in go(tmp_path, only_source="days"))


def test_trouble_with_the_status_file_neither_stops_nor_hides(small, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "REPORT_EVERY", 0)
    (tmp_path / "status.json").write_text("")
    folder = tmp_path / "days" / "a" / "2020"
    folder.mkdir(parents=True)
    (folder / "._2020-03-14.json").write_bytes(b"left by a file share")
    assert go(tmp_path) == []
    (folder / "2020-03-14.json").write_text("")
    problems = go(tmp_path)
    assert len(problems) == 1 and "2020-03-14.json cannot be read" in problems[0]
    monkeypatch.setattr(job, "write_status", lambda *a: 1 / 0)
    assert "status.json could not be written" in go(tmp_path)[0]


def test_compare_finds_a_value_that_differs(small, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("archive.__main__.load_sources", lambda: small)
    go(tmp_path)
    root = ["compare", "--root", str(tmp_path), "--sample", "99"]
    assert main(root) == 0
    assert " 0 global fields differ" in capsys.readouterr().out
    real = Fake.fetch
    def fetch(self, field, key):
        values = real(self, field, key)
        if key[0] == dt.datetime(2020, 3, 3, 12) and key[1] == 3:
            values[-1, -1] += 1
        return values
    monkeypatch.setattr(Fake, "fetch", fetch)
    assert main(root) == 1
    assert " 2 global fields differ" in capsys.readouterr().out


def test_a_feed_that_stopped_is_reported(small, tmp_path):
    small["months"]["late_after_days"] = 150
    assert any("nothing newer than 2020-03-14" in p for p in go(tmp_path))


def test_limits_of_time_and_space(small, tmp_path):
    assert go(tmp_path, hours=0) == []
    assert go.summary.startswith("0 stored") and "hours are used up" in go.summary
    assert "TB free" in go(tmp_path, keep=1e6)[0]


def test_two_runs_do_not_meet(small, tmp_path):
    import fcntl
    with open(tmp_path / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert go(tmp_path) == ["another run is still working"]


def test_remains_of_a_run_cut_off_are_cleared(small, tmp_path):
    (tmp_path / ".work" / "old").mkdir(parents=True)
    # Data without a manifest: the run ended between the two.
    half = tmp_path / "days" / "a" / "2020" / "2020-03-14.zarr"
    half.mkdir(parents=True)
    (half / "junk").write_text("x")
    assert go(tmp_path) == []
    assert not (tmp_path / ".work" / "old").exists() and not (half / "junk").exists()


def test_command_line(small, tmp_path, capsys):
    root = ["--root", str(tmp_path)]
    assert main(["status", *root]) == 1
    assert main(["verify", *root]) == 1
    assert main(["run", *root, "--keep-free-tb", "0"]) == 0
    assert main(["status", *root]) == 0
    assert main(["verify", *root, "--period", "2020-03"]) == 0
    assert "28 stored periods" in capsys.readouterr().out
    assert main(["run", *root, "--source", "nothing"]) == 1
    assert capsys.readouterr().err.startswith("Problem: unknown source")
    assert main(["run", *root, "--period", "2031"]) == 0
    assert "nothing of 2031" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run", *root, "--period", "2020-3"])
    (tmp_path / "days" / "a" / "2020" / "2020-03-02.json").write_text("{}")
    capsys.readouterr()
    assert main(["verify", *root, "--source", "days"]) == 1
    out = capsys.readouterr().out
    assert "2020-03-02.json: cannot be read" in out and "31 stored periods" in out
    (tmp_path / "status.json").write_text("not json")
    assert main(["status", *root]) == 1
    assert capsys.readouterr().err.startswith("Problem: status failed")


def test_naming_a_source_keeps_to_the_plan(small, tmp_path):
    assert go(tmp_path, only_source="days") == []
    status = json.loads((tmp_path / "status.json").read_text())["sources"]
    assert status["days"]["fields"]["a"]["first"] == "2020-02-27" and status["months"]["bytes"] == 0


def test_a_run_stopped_from_outside_says_so(small, tmp_path, monkeypatch):
    def stopped(self, field, key):
        raise SystemExit("stopped from outside")
    monkeypatch.setattr(Fake, "fetch", stopped)
    with pytest.raises(SystemExit):
        go(tmp_path)
    assert json.loads((tmp_path / "status.json").read_text())["last_run"]["summary"] == "the run was interrupted"
    assert list((tmp_path / ".work").iterdir()) == []


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_ends_the_downloads_and_the_run(small, tmp_path, monkeypatch, how):
    seen = []
    def fetch(self, field, key):
        seen.append(self.client.stop.wait(5))
        raise Unavailable("the run is stopping")
    monkeypatch.setattr(Fake, "fetch", fetch)
    threading.Timer(0.5, os.kill, [os.getpid(), how]).start()
    with pytest.raises(SystemExit):
        go(tmp_path)
    assert seen and all(seen)


def test_the_problem_comes_first_in_the_output(small, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(Fake, "noise", True)
    monkeypatch.setattr(Fake, "gaps", {(dt.datetime(2020, 2, 3, 5), 0)})
    assert main(["run", "--root", str(tmp_path), "--keep-free-tb", "0"]) == 1
    out, err = capfd.readouterr()
    assert out == "" and err.startswith("Problem: months a 2020-02: number 54")


def test_periods_newest_first():
    days = list(job.periods_back(dt.date(2020, 2, 28), dt.date(2020, 3, 1), "day"))
    assert days == ["2020-03-01", "2020-02-29", "2020-02-28"]
    assert list(job.periods_back(dt.date(2019, 11, 15), dt.date(2020, 2, 28), "month")) == ["2020-01", "2019-12"]
    assert list(job.periods_back(dt.date(2020, 1, 1), dt.date(2020, 2, 29), "month")) == ["2020-02", "2020-01"]
