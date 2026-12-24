"""A record written by the phone's Swift code loads and re-scores here.

Regenerate the sample: GOATA_WRITE_SWIFT_SAMPLE=<tests/fixtures/swift> swift test --filter testWriteSample
"""

from pathlib import Path

import numpy as np
import pytest

from goata.laws import RULES_VERSION, rule_labels, score_walk
from goata.record import META_KEYS, load_record

SAMPLES = Path(__file__).parent / "fixtures" / "swift"


def test_swift_written_record_loads_and_rescores():
    [path] = SAMPLES.glob("*.json")
    rec = load_record(SAMPLES, path.stem)
    meta, track = rec.meta, rec.track

    assert meta.keys() == META_KEYS
    assert meta["id"] == path.stem
    assert meta["source"] == "live"
    assert meta["trust"] == "auto"
    assert meta["group"] == ""
    assert meta["rules_version"] == RULES_VERSION
    assert track.world.dtype == track.image.dtype == track.visibility.dtype == np.float32
    assert track.t.dtype == np.float64

    scores = score_walk(track)
    assert set(meta["laws"]) == set(scores.laws)
    for name, result in scores.laws.items():
        stored = meta["laws"][name]
        assert stored["reason"] == result.reason, name
        for key in ("measurement", "score"):
            assert stored[key] == pytest.approx(getattr(result, key), abs=1e-6), (name, key)
    assert meta["overall"] == pytest.approx(scores.overall, abs=1e-6)
    assert meta["overall_laws"] == scores.overall_laws
    assert meta["n_contacts"] == scores.n_contacts
    assert meta["views_seen"] == scores.views_seen
    assert meta["labels"] == rule_labels(scores)
    assert meta["fps"] == pytest.approx(track.fps, abs=1e-6)
    assert meta["duration_s"] == pytest.approx(track.duration, abs=1e-6)
