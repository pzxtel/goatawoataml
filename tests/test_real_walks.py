"""Real skeletons (tests/fixtures/liverpool), which the synthetic walker can't stand in for."""

from pathlib import Path

import numpy as np
import pytest

from goata.flat import step_events
from goata.laws import score_walk
from goata.pose import clean
from goata.track import Track

WALKS = Path(__file__).parent / "fixtures" / "liverpool"
PEOPLE = ["P20", "P30", "P40", "P50"]


def walk(name):
    with np.load(WALKS / f"{name}.npz") as arrays:
        return max(clean(Track.from_arrays(arrays)), key=lambda piece: piece.duration)


def bow(name):
    return score_walk(walk(name)).laws["knee_bow"].measurement


def test_knee_bow_agrees_from_front_and_back():
    gaps = [abs(bow(f"{p}_E3T2_front") - bow(f"{p}_E3T2_rear")) for p in PEOPLE]
    assert max(gaps) <= 2.5 and np.mean(gaps) <= 1.2, gaps


@pytest.mark.parametrize("person", PEOPLE)
def test_side_walks_score_both_side_laws(person):
    track = walk(f"{person}_E1T2_90")
    laws = score_walk(track).laws
    assert laws["back_chain"].score is not None
    assert laws["heel_away"].measurement > 5  # 3D reads these heel strikes toe-down
    steps = np.diff([c.t for c in step_events(track).contacts])
    assert 90 <= 60 / np.median(steps) <= 135
