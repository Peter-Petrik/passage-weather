"""The shipped descriptions: complete, consistent, and matching the readers."""

import datetime as dt
from pathlib import Path

from archive import __version__
from archive.readers import READERS, days_on_offer, period_days
from archive.run import load_plan, load_sources


def test_sources_are_complete():
    sources = load_sources()
    for name, source in sources.items():
        assert source["reader"] in READERS and source["period"] in ("day", "month")
        dt.date.fromisoformat(source["first"])
        for owner in [source, *source["fields"]]:
            for period in [*owner.get("absent", []), *owner.get("incomplete", {})]:
                assert len(period) == {"day": 10, "month": 7}[source["period"]]
                assert period_days(period) == days_on_offer({k: source[k] for k in ("first", "last") if k in source}, {}, period)
        assert "incomplete" not in source  # it belongs to a field
        ids = [f["id"] for f in source["fields"]]
        assert len(ids) == len(set(ids)) and all(f["label"] and f["units"] and f["name"] for f in source["fields"])
        if source["reader"] == "forecast-grib":
            assert all(f["stream"] in ("oper", "wave") for f in source["fields"])
            assert [p["from"] for p in source["paths"]] == sorted(p["from"] for p in source["paths"])
            assert source["paths"][0]["from"] == source["first"]
            assert set(source["tokens"]) <= set(source["urls"])
        assert Path(__file__).parent.parent.joinpath("archive/sources", name + ".toml").is_file()


def test_plan_names_known_sources():
    sources = load_sources()
    stages = load_plan()
    assert {s["source"] for s in stages} == set(sources)
    for stage in stages:
        assert stage["from"] >= sources[stage["source"]]["first"]


def test_changelog_has_this_version_first():
    text = Path(__file__).parent.parent.joinpath("CHANGELOG.md").read_text()
    assert next(line for line in text.splitlines() if line.startswith("## [")).startswith(f"## [{__version__}] - ")
