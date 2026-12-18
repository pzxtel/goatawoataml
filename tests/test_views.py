import numpy as np
import pytest

from goata.gait import body_frame
from goata.views import VIEWS, classify_views, yaw_deg
from tests.synth import synth_walk


@pytest.mark.parametrize(
    "yaw,view",
    [
        (0, "front"), (180, "back"),
        (90, "side"), (270, "side"),
        (45, "diagonal"), (135, "diagonal"),
    ],
)
def test_view_buckets(yaw, view):
    views = classify_views(body_frame(synth_walk(yaw_deg=yaw)))
    assert (views == view).mean() > 0.95
    assert view in VIEWS


def test_turning_walk_has_both_views():
    body = body_frame(synth_walk(n_steps=16, yaw_deg=0, turn_to_yaw=90))
    views = classify_views(body)
    third = len(views) // 3
    assert (views[:third] == "front").mean() > 0.9
    assert (views[-third:] == "side").mean() > 0.9
    assert views[len(views) // 2] == "diagonal"
    assert np.allclose(np.linalg.norm(body.forward, axis=1), 1)
    assert np.allclose(np.linalg.norm(body.left, axis=1), 1)
    assert np.allclose(np.sum(body.forward * body.left, axis=1), 0)


@pytest.mark.parametrize(
    "yaw,view",
    [
        (30, "front"), (30.000001, "diagonal"),
        (59.999999, "diagonal"), (60, "side"),
        (120, "side"), (120.000001, "diagonal"),
        (149.999999, "diagonal"), (150, "back"),
    ],
)
def test_view_boundaries_are_inclusive(yaw, view):
    body = body_frame(synth_walk(yaw_deg=yaw))
    assert (classify_views(body) == view).all()


def test_unsigned_yaw_preserves_unknown_frames():
    body = body_frame(synth_walk(yaw_deg=225).slice(0, 3))
    body.forward[1] = np.nan
    body.left[1] = np.nan
    angles = yaw_deg(body)
    views = classify_views(body)
    assert angles.shape == views.shape == (3,)
    np.testing.assert_allclose(angles, [135, np.nan, 135])
    assert views.dtype == object
    assert views.tolist() == ["diagonal", "", "diagonal"]
