"""Verify that Python scoring still matches the fixtures for the phone port."""

import json
from pathlib import Path

import numpy as np
import pytest

from goata.laws import RULES_VERSION, score_walk
from goata.track import Track

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"
REQUIRED_CASES = {"goata_front", "woata_front", "goata_side", "turning"}


def assert_optional_number(actual, expected, field):
    if expected is None:
        assert actual is None, field
    else:
        assert type(expected) in (int, float), field
        assert actual == pytest.approx(expected, rel=0, abs=1e-6), field


@pytest.mark.parametrize(
    "case", sorted(REQUIRED_CASES | {path.stem for path in GOLDEN_DIR.glob("*.json")})
)
def test_golden_scores(case):
    json_path = GOLDEN_DIR / f"{case}.json"
    npz_path = GOLDEN_DIR / f"{case}.npz"
    assert json_path.is_file(), f"missing golden fixture: {json_path.name}"
    assert npz_path.is_file(), f"missing golden fixture: {npz_path.name}"
    expected = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda value: pytest.fail(f"invalid JSON number: {value}"),
    )
    assert expected["rules_version"] == RULES_VERSION, (
        "rules changed: run uv run python -m tests.make_golden"
    )

    with np.load(npz_path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"t", "world", "image", "visibility"}
        track = Track(**arrays)
    assert track.t.dtype == np.float64
    actual = score_walk(track)

    assert actual.laws.keys() == expected["laws"].keys()
    for name, result in actual.laws.items():
        law = expected["laws"][name]
        assert_optional_number(result.measurement, law["measurement"], f"{name}.measurement")
        assert_optional_number(result.score, law["score"], f"{name}.score")
        assert result.reason == law["reason"], name
    assert_optional_number(actual.overall, expected["overall"], "overall")
