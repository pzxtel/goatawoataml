import numpy as np

from goata.track import (
    LEFT_ANKLE, LEFT_FOOT_INDEX, LEFT_HEEL, LEFT_HIP,
    RIGHT_ANKLE, RIGHT_FOOT_INDEX, RIGHT_HIP,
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


def test_facing_camera_left_hip_on_plus_x():
    tr = synth_walk(yaw_deg=0)
    assert np.all(tr.world[:, LEFT_HIP, 0] > tr.world[:, RIGHT_HIP, 0])


def test_toe_out_geometry_at_yaw_0():
    tr = synth_walk(yaw_deg=0, toe_out_deg=20)
    foot = tr.world[:, LEFT_FOOT_INDEX] - tr.world[:, LEFT_HEEL]
    # Forward = -z, the walker's left = +x. Left foot toes out toward +x.
    ang = np.degrees(np.arctan2(foot[:, 0], -foot[:, 2]))
    assert np.allclose(np.median(ang), 20, atol=1)
