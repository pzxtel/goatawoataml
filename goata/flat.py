"""An upright, body-scaled skeleton and flat body axes from the picture points."""

from dataclasses import replace

import numpy as np

from goata.gait import BodyFrame, GaitEvents, body_frame, detect_events
from goata.track import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER, Track
from goata.views import classify_views

TRUNK_M = 0.5  # mid-hip to mid-shoulder, keeping units close to metres


def flatten(track: Track, body: BodyFrame, views: np.ndarray) -> tuple[Track, BodyFrame]:
    """Return the track with flat world points (z = 0) and the axes that match them."""
    aspect = track.aspect if 0 < track.aspect < np.inf else np.nan
    image = track.image.astype(np.float64)
    x = (image[..., 0] - 0.5) * aspect
    y = image[..., 1] - 0.5
    r = track.roll.astype(np.float64)[:, None]
    points = np.stack((x * np.cos(r) - y * np.sin(r), x * np.sin(r) + y * np.cos(r)), axis=-1)

    hips = (points[:, LEFT_HIP] + points[:, RIGHT_HIP]) / 2
    shoulders = (points[:, LEFT_SHOULDER] + points[:, RIGHT_SHOULDER]) / 2
    points -= hips[:, None]
    trunk = np.linalg.norm(shoulders - hips, axis=-1)
    points *= (TRUNK_M / np.where(trunk > 0, trunk, np.nan))[:, None, None]
    # z is 0, except that a missing point is missing on every axis.
    world = np.concatenate((points, 0 * points[..., :1]), axis=-1)

    # The view and facing still come from the 3D axes; only the direction is flat.
    across = np.select([views == "front", views == "back"], [1.0, -1.0], 0.0)
    ahead = np.where((views == "side") | (views == "diagonal"), np.sign(body.forward[:, 0]), 0.0)
    left, forward = np.zeros((2, len(track), 3))
    left[:, 0] = across
    forward[:, 0] = ahead
    left[views == ""] = forward[views == ""] = np.nan
    return replace(track, world=world), BodyFrame(forward=forward, left=left)


def step_events(track: Track) -> GaitEvents:
    """The walk's steps, as scoring finds them."""
    body = body_frame(track)
    return detect_events(*flatten(track, body, classify_views(body)))
