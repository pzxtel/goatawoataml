import numpy as np

from goata.flat import step_events
from goata.gait import body_frame

from goata.track import (
    LEFT_ANKLE, LEFT_FOOT_INDEX, LEFT_HEEL, LEFT_HIP,
    LEFT_KNEE, RIGHT_ANKLE, RIGHT_FOOT_INDEX, RIGHT_HEEL, RIGHT_HIP, RIGHT_KNEE,
)
from tests.synth import synth_walk


def test_shapes_and_timing():
    tr = synth_walk(n_steps=8, fps=30)
    F = len(tr)
    assert tr.world.shape == (F, 33, 3) and tr.image.shape == (F, 33, 2)
    assert abs(tr.fps - 30) < 0.01
    assert np.allclose(tr.world[:, [LEFT_HIP, RIGHT_HIP]].mean(1), 0, atol=1e-6)

    # One distinct peak per step, alternating feet every 15 frames.
    forward = -tr.world[:, [LEFT_ANKLE, RIGHT_ANKLE], 2]
    frames, sides = np.where(np.isclose(forward, 0.30))
    assert sides.tolist() == [0, 1] * 4
    assert np.all(np.diff(frames) == 15)
    toes = tr.world[:, [LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX], 1]
    assert np.all(toes[frames, sides] < 0.90)
    assert np.allclose(toes[frames + 3, sides], 0.90)


def test_shape_and_roll_only_move_the_picture():
    plain = synth_walk()
    turned = synth_walk(aspect=16 / 9, roll_deg=10)
    assert np.array_equal(turned.world, plain.world)
    assert turned.aspect == 16 / 9 and plain.aspect == 1.0
    assert np.allclose(turned.roll, np.radians(10)) and not plain.roll.any()

    r = np.radians(10)
    x, y = (turned.image[..., 0] - 0.5) * turned.aspect, turned.image[..., 1] - 0.5
    undone = 0.5 + np.stack((x * np.cos(r) - y * np.sin(r), x * np.sin(r) + y * np.cos(r)), axis=-1)
    np.testing.assert_allclose(undone, plain.image, rtol=0, atol=1e-12)


def test_facing_camera_left_hip_on_plus_x():
    tr = synth_walk(yaw_deg=0)
    assert np.all(tr.world[:, LEFT_HIP, 0] > tr.world[:, RIGHT_HIP, 0])


def test_toe_out_geometry_at_yaw_0():
    tr = synth_walk(yaw_deg=0, toe_out_deg=20)
    foot = tr.world[:, LEFT_FOOT_INDEX] - tr.world[:, LEFT_HEEL]
    # Forward = -z, the walker's left = +x. Left foot toes out toward +x.
    ang = np.degrees(np.arctan2(foot[:, 0], -foot[:, 2]))
    assert np.allclose(np.median(ang), 20, atol=1)


def test_knee_and_ankle_shapes_leave_hips_feet_and_contacts_alone():
    plain = synth_walk()
    shaped = synth_walk(knee_forward=0.06, knee_out_deg=10, ankle_collapse=0.1)
    fixed = [LEFT_HIP, RIGHT_HIP, LEFT_HEEL, RIGHT_HEEL, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX]
    assert np.array_equal(shaped.world[:, fixed], plain.world[:, fixed])
    contacts = [step_events(tr).contacts for tr in (plain, shaped)]
    assert contacts[0] == contacts[1]

    # Facing the camera: forward is -z and the walker's left is +x.
    knees = shaped.world[:, [LEFT_KNEE, RIGHT_KNEE]] - plain.world[:, [LEFT_KNEE, RIGHT_KNEE]]
    assert np.allclose(knees[..., 2], -0.06)
    assert np.allclose(knees[..., 0], 0.06 * np.tan(np.radians(10)) * np.array([1, -1]))
    ankles = shaped.world[:, [LEFT_ANKLE, RIGHT_ANKLE]] - plain.world[:, [LEFT_ANKLE, RIGHT_ANKLE]]
    assert np.allclose(ankles[0], 0)  # No contact yet.
    assert np.isclose(ankles[..., 0].min(), -0.02) and np.isclose(ankles[..., 0].max(), 0.02)
    assert np.allclose(ankles[..., 1:], 0)
