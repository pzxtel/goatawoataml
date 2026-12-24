"""Knee and foot direction arrows for one frame."""

from dataclasses import dataclass

import numpy as np

from goata import track as lm
from goata.gait import horizontal
from goata.measures import _FEET, _roundoff, knee_offset, turn_deg
from goata.track import UP


@dataclass(frozen=True)
class LegArrows:
    foot: str  # "left" or "right"
    toe: np.ndarray | None  # level unit vector from heel to toe
    knee: np.ndarray | None  # level unit vector of the knee's direction; None unless readable
    state: str  # "outside", "inside" or "unloaded"


def _level(v: np.ndarray) -> np.ndarray | None:
    unit = horizontal(v)
    return unit if np.isfinite(unit).all() else None


def leg_arrows(points: np.ndarray, forward: np.ndarray, left: np.ndarray) -> list[LegArrows]:
    """The left then the right leg of one (33, 3) frame."""
    points = np.where(np.isfinite(points), points, np.nan)
    mid_hip = (points[lm.LEFT_HIP] + points[lm.RIGHT_HIP]) / 2
    legs = []
    for foot, other in zip(_FEET, _FEET[::-1]):
        ankle = points[foot.ankle]
        toe = _level(points[foot.toe] - points[foot.heel])
        knee = _level(knee_offset(
            points[[foot.hip]], points[[foot.knee]], ankle[None], forward[None]
        )[0])
        state = "unloaded"
        # A guide from this one frame. The score uses the detected steps.
        lower = (points[other.ankle] - ankle) @ UP > _roundoff()
        ahead = (ankle - mid_hip) @ forward > _roundoff()
        if lower and ahead and toe is not None and knee is not None:
            turn = turn_deg(knee[None], toe[None], forward[None], left[None], foot.outward)[0]
            state = "outside" if turn >= -1e-6 else "inside"
        legs.append(LegArrows(foot.name, toe, knee, state))
    return legs


def image_step(direction: np.ndarray) -> np.ndarray:
    """(x right, y down) in the picture, as if seen from above at an angle."""
    return np.array([direction[0], -0.5 * direction[2]])
