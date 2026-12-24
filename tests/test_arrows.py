import numpy as np
import pytest

from goata import track as lm
from goata.arrows import image_step, leg_arrows

FORWARD, LEFT = np.array([0.0, 0, -1]), np.array([1.0, 0, 0])
OUT_20 = [np.sin(np.radians(20)), 0, -np.cos(np.radians(20))]


def pose(out_deg=20.0, knee_forward=0.06, ahead=0.10, other_ankle_y=0.80):
    """Facing the camera, left leg loaded. The left foot points straight ahead."""
    p = np.full((33, 3), np.nan)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = (0.10, 0, 0), (-0.10, 0, 0)
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = (0.10, 0.85, -ahead), (-0.10, other_ankle_y, 0.20)
    share = 0.45 / 0.85
    p[lm.LEFT_KNEE] = (0.10 + knee_forward * np.tan(np.radians(out_deg)), 0.45,
                       -ahead * share - knee_forward)
    p[lm.RIGHT_KNEE] = (-0.10, 0.40, 0.02)
    p[lm.LEFT_HEEL], p[lm.LEFT_FOOT_INDEX] = (0.10, 0.90, -0.05), (0.10, 0.90, -0.25)
    p[lm.RIGHT_HEEL], p[lm.RIGHT_FOOT_INDEX] = (-0.10, 0.80, 0.25), (-0.10, 0.90, 0.10)
    return p


def left_leg(points):
    arrows = leg_arrows(points, FORWARD, LEFT)
    assert [a.foot for a in arrows] == ["left", "right"]
    return arrows[0]


@pytest.mark.parametrize(("out_deg", "state"), [(20, "outside"), (0, "outside"), (-20, "inside")])
def test_state_follows_the_knee_against_the_foot(out_deg, state):
    assert left_leg(pose(out_deg)).state == state


def mirrored(points):
    """The same walker with left and right swapped, so the right leg is loaded."""
    out = points * (-1, 1, 1)
    for a, b in ((lm.LEFT_HIP, lm.RIGHT_HIP), (lm.LEFT_KNEE, lm.RIGHT_KNEE),
                 (lm.LEFT_ANKLE, lm.RIGHT_ANKLE), (lm.LEFT_HEEL, lm.RIGHT_HEEL),
                 (lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX)):
        out[[a, b]] = out[[b, a]]
    return out


@pytest.mark.parametrize(("out_deg", "state"), [(20, "outside"), (-20, "inside")])
def test_right_leg_state_follows_the_knee_against_the_foot(out_deg, state):
    assert leg_arrows(mirrored(pose(out_deg)), FORWARD, LEFT)[1].state == state


def test_directions_are_level_unit_vectors():
    leg = left_leg(pose())
    assert leg.toe == pytest.approx([0, 0, -1], abs=1e-9)
    assert leg.knee == pytest.approx(OUT_20, abs=1e-9)


def test_straight_leg_has_no_knee_arrow():
    leg = left_leg(pose(knee_forward=0.02))
    assert leg.knee is None and leg.state == "unloaded" and leg.toe is not None


def test_leg_behind_or_lifted_is_unloaded():
    assert left_leg(pose(ahead=-0.05)).state == "unloaded"
    lifted = left_leg(pose(other_ankle_y=0.95))
    assert lifted.state == "unloaded" and lifted.knee is not None


def test_unseen_joints_drop_only_what_needs_them():
    points = pose()
    points[lm.LEFT_HEEL] = np.nan
    leg = left_leg(points)
    assert leg.toe is None and leg.state == "unloaded" and leg.knee is not None
    points = pose()
    points[[lm.LEFT_HIP, lm.RIGHT_HIP]] = np.nan
    assert left_leg(points).knee is None
    assert all(a.knee is None and a.toe is None
               for a in leg_arrows(np.full((33, 3), np.nan), FORWARD, LEFT))


@pytest.mark.parametrize(("direction", "step"), [
    ((0, 0, -1), (0, 0.5)), ((1, 0, 0), (1, 0)), ((0, 0, 1), (0, -0.5)),
])
def test_image_step_draws_towards_the_camera_downwards_at_half_size(direction, step):
    assert image_step(np.array(direction, float)) == pytest.approx(step)
