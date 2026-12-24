"""Knee and foot direction arrows for one frame."""

from dataclasses import dataclass

import numpy as np

from goata.gait import horizontal
from goata.measures import _FEET, knee_offset


@dataclass(frozen=True)
class LegArrows:
    foot: str  # "left" or "right"
    toe: np.ndarray | None  # level unit vector from heel to toe
    knee: np.ndarray | None  # level unit vector of the knee's direction; None unless readable


def _level(v: np.ndarray) -> np.ndarray | None:
    unit = horizontal(v)
    return unit if np.isfinite(unit).all() else None


def leg_arrows(points: np.ndarray, forward: np.ndarray) -> list[LegArrows]:
    """The left then the right leg of one (33, 3) frame."""
    points = np.where(np.isfinite(points), points, np.nan)
    legs = []
    for foot in _FEET:
        toe = _level(points[foot.toe] - points[foot.heel])
        knee = _level(knee_offset(
            points[[foot.hip]], points[[foot.knee]], points[[foot.ankle]], forward[None]
        )[0])
        legs.append(LegArrows(foot.name, toe, knee))
    return legs


def image_step(direction: np.ndarray) -> np.ndarray:
    """(x right, y down) in the picture, as if seen from above at an angle."""
    return np.array([direction[0], -0.5 * direction[2]])
