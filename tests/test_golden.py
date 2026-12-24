"""Verify that Python scoring still matches the fixtures for the phone port."""

import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from goata import laws
from goata import track as lm
from goata.flat import step_events
from goata.laws import RULES_VERSION, score_walk
from goata.pose import clean
from goata.track import Track
from tests import make_golden
from tests.synth import hide, synth_walk

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"
REQUIRED_CASES = {"goata_front", "woata_front", "goata_side", "turning", "rolled_back", "on_the_spot"}
REQUIRED_RAW = {"raw_noisy", "raw_short_gap", "raw_long_gap", "raw_dup_vfr", "raw_low_fps", "raw_hidden_feet"}


def assert_optional_number(actual, expected, field):
    if expected is None:
        assert actual is None, field
    else:
        assert type(expected) in (int, float), field
        assert actual == pytest.approx(expected, rel=0, abs=1e-6), field


def load_json(name):
    path = GOLDEN_DIR / f"{name}.json"
    assert path.is_file(), f"missing golden fixture: {path.name}"
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: pytest.fail(f"invalid JSON number: {value}"),
    )


def load_track(name):
    path = GOLDEN_DIR / f"{name}.npz"
    assert path.is_file(), f"missing golden fixture: {path.name}"
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"t", "world", "image", "visibility", "aspect", "roll"}
        track = Track.from_arrays(arrays)
    assert track.t.dtype == np.float64
    return track


def assert_scores(track, expected):
    actual = score_walk(track)
    assert actual.laws.keys() == expected["laws"].keys()
    for name, result in actual.laws.items():
        law = expected["laws"][name]
        assert_optional_number(result.measurement, law["measurement"], f"{name}.measurement")
        assert_optional_number(result.score, law["score"], f"{name}.score")
        assert result.reason == law["reason"], name
    assert_optional_number(actual.overall, expected["overall"], "overall")


def assert_events(track, expected):
    # Detect in float64, as score_walk does.
    track = replace(track, world=track.world.astype(float))
    events = step_events(track)
    for key in ("contacts", "toe_offs"):
        assert [[c.frame, c.foot] for c in getattr(events, key)] == expected[key], key


def assert_current(expected):
    assert expected["rules_version"] == RULES_VERSION, (
        "rules changed: run uv run python -m tests.make_golden"
    )


@pytest.mark.parametrize("case", sorted(REQUIRED_CASES))
def test_golden_scores(case):
    expected = load_json(case)
    assert_current(expected)
    assert_scores(load_track(case), expected)


@pytest.mark.parametrize("case", sorted(REQUIRED_CASES))
def test_golden_events(case):
    assert_events(load_track(case), load_json(case))


def test_laws_json_is_current():
    assert load_json("laws") == make_golden.law_table()


@pytest.mark.parametrize(
    "case", sorted(REQUIRED_RAW | {path.stem for path in GOLDEN_DIR.glob("raw_*.json")})
)
def test_raw_cases_clean_and_score(case):
    expected = load_json(case)
    assert_current(expected)
    raw = load_track(case)
    assert raw.world.dtype == raw.image.dtype == raw.visibility.dtype == np.float32
    pieces = clean(raw)
    assert len(pieces) == len(expected["pieces"])
    assert sorted(p.name for p in GOLDEN_DIR.glob(f"{case}_piece*.npz")) == [
        f"{case}_piece{k}.npz" for k in range(len(pieces))
    ]
    times = np.unique(raw.t)
    for k, (piece, listed) in enumerate(zip(pieces, expected["pieces"])):
        stored = load_track(f"{case}_piece{k}")
        assert piece.aspect == stored.aspect
        for field in ("t", "world", "image", "visibility", "roll"):
            a, b = getattr(piece, field), getattr(stored, field)
            assert a.dtype == b.dtype, field
            assert np.array_equal(a, b, equal_nan=True), field
        assert np.array_equal(times[listed["start"] : listed["stop"]], piece.t)
        assert_events(piece, listed)
        assert_scores(piece, listed)


def test_missing_reasons_match_scoring(monkeypatch):
    track = synth_walk(n_steps=16, turn_to_yaw=90)
    # Keep the steps of the whole walk, then leave only the hips for the body axes.
    events = step_events(track)
    monkeypatch.setattr(laws, "detect_events", lambda *_: events)
    hide(track, slice(None), np.delete(np.arange(33), [lm.LEFT_HIP, lm.RIGHT_HIP]))
    scores = laws.score_walk(track)
    for law in load_json("laws")["laws"]:
        assert scores.laws[law["name"]].reason == law["missing_reason"], law["name"]


def test_turning_walk_scores_the_coaching_laws_partway():
    scores = load_json("turning")["laws"]
    for name in ("knee_vs_foot", "knee_bow", "back_chain", "ankle_collapse"):
        assert 0 < scores[name]["score"] < 100, name


def test_raw_cases_hit_their_gates():
    raw = load_track("raw_short_gap")
    hips = raw.world[:, [lm.LEFT_HIP, lm.RIGHT_HIP]]
    lost = np.flatnonzero(np.isnan(hips[:, 0, 0]))
    before, after = lost[0] - 1, lost[-1] + 1
    assert len(lost) == 7 and 0.21 < raw.t[after] - raw.t[lost[0]] < 0.25
    assert (np.abs(hips[after] - hips[before]).max(axis=1) > 1e-3).all()

    first, second = load_json("raw_hidden_feet")["pieces"]
    assert first["laws"]["straight_feet"]["reason"] == "not enough steps"
    assert second["laws"]["straight_feet"]["reason"] == "feet not visible"
    assert second["laws"]["ankle_collapse"]["reason"] == "feet not visible"
    assert second["laws"]["knee_bow"]["reason"] == "body not visible"
    assert second["laws"]["knee_vs_foot"]["reason"] == "knee direction unclear"

    long_gap = load_json("raw_long_gap")["pieces"]
    assert len(long_gap) == 2
    assert all(p["laws"]["heel_away"]["score"] is not None for p in long_gap)
    low, = load_json("raw_low_fps")["pieces"]
    assert {law["reason"] for law in low["laws"].values()} == {"frame rate too low"}


def test_fixtures_are_uncompressed():
    for path in GOLDEN_DIR.glob("*.npz"):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                assert info.compress_type == zipfile.ZIP_STORED, path.name
