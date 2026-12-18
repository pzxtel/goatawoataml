"""Per-frame camera views from the walker's facing direction."""

import numpy as np

from goata.gait import BodyFrame

VIEWS = ("front", "back", "side", "diagonal")


def yaw_deg(body: BodyFrame) -> np.ndarray:
    """Unsigned angle from the camera-facing direction (-z), or NaN if unknown."""
    x, y, z = body.forward.T
    return np.degrees(np.arctan2(np.hypot(x, y), -z))


def classify_views(body: BodyFrame) -> np.ndarray:
    """Classify each frame independently, leaving unknown views empty."""
    yaw = yaw_deg(body)
    # Allow for roundoff in the body axes and angle at inclusive boundaries.
    tol = 360 * np.finfo(yaw.dtype).eps
    views = np.full(yaw.shape, "diagonal", dtype=object)
    views[yaw <= 30 + tol] = "front"
    views[yaw >= 150 - tol] = "back"
    views[(yaw >= 60 - tol) & (yaw <= 120 + tol)] = "side"
    views[np.isnan(yaw)] = ""
    return views
