"""The flat skeleton built from picture points."""

from dataclasses import replace

import numpy as np
import pytest

from goata import track as lm
from goata.flat import flatten
from goata.gait import body_frame, detect_events
from goata.views import classify_views
from tests.synth import synth_walk


def flat(track):
    body = body_frame(track)
    return flatten(track, body, classify_views(body))


@pytest.mark.parametrize(("yaw", "left", "forward"), [
    (0, 1, 0), (180, -1, 0), (90, 0, 1), (270, 0, -1), (45, 0, 1), (225, 0, -1),
])
def test_axes(yaw, left, forward):
    _, body = flat(synth_walk(yaw_deg=yaw))
    np.testing.assert_array_equal(body.left, np.tile([left, 0, 0], (len(body.left), 1)))
    np.testing.assert_array_equal(body.forward, np.tile([forward, 0, 0], (len(body.left), 1)))


@pytest.mark.parametrize("yaw", [0, 180, 90])
@pytest.mark.parametrize("aspect", [16 / 9, 9 / 16, 1])
@pytest.mark.parametrize("roll", [0, 10, -10])
def test_shape_and_roll_do_not_matter(yaw, aspect, roll):
    plain, _ = flat(synth_walk(yaw_deg=yaw, step_width=0.12, valgus_deg=3))
    turned, _ = flat(synth_walk(yaw_deg=yaw, step_width=0.12, valgus_deg=3, aspect=aspect, roll_deg=roll))
    np.testing.assert_allclose(turned.world, plain.world, atol=1e-9)


def test_centre_and_scale():
    track = synth_walk(yaw_deg=90)
    for image in (track.image, 0.5 + (track.image - 0.5) / 2):
        world = flat(replace(track, image=image))[0].world
        hips = world[:, [lm.LEFT_HIP, lm.RIGHT_HIP]].mean(axis=1)
        shoulders = world[:, [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER]].mean(axis=1)
        np.testing.assert_allclose(hips, 0, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(shoulders - hips, axis=1), 0.5)
        np.testing.assert_array_equal(world[..., 2], 0)


def test_each_frame_uses_its_own_tilt():
    level = synth_walk()
    tilted = synth_walk(roll_deg=10)
    half = len(level) // 2
    joined = replace(
        level,
        image=np.concatenate((level.image[:half], tilted.image[half:])),
        roll=np.concatenate((level.roll[:half], tilted.roll[half:])),
    )
    np.testing.assert_allclose(flat(joined)[0].world, flat(level)[0].world, atol=1e-9)


@pytest.mark.parametrize("joint", [lm.LEFT_HIP, lm.RIGHT_HIP, lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER])
def test_frame_with_a_hidden_shoulder_or_hip_is_missing(joint):
    track = synth_walk()
    track.image[10:21, joint] = np.nan
    missing = np.isnan(flat(track)[0].world)
    expected = np.zeros_like(missing)
    expected[10:21] = True
    np.testing.assert_array_equal(missing, expected)


def test_other_hidden_joints_stay_hidden_alone():
    track = synth_walk()
    track.image[10:21, lm.LEFT_ANKLE] = np.nan
    missing = np.isnan(flat(track)[0].world)
    expected = np.zeros_like(missing)
    expected[10:21, lm.LEFT_ANKLE] = True
    np.testing.assert_array_equal(missing, expected)


def test_unknown_view_has_no_axes():
    track = synth_walk()
    track.world[30:90, [lm.LEFT_HIP, lm.RIGHT_HIP]] = np.nan
    _, body = flat(track)
    assert np.isnan(body.left[60]).all()
    assert np.isnan(body.forward[60]).all()


@pytest.mark.parametrize("aspect", [np.nan, 0.0, np.inf])
def test_unknown_shape_gives_no_skeleton(aspect):
    track, body = flat(replace(synth_walk(yaw_deg=90), aspect=aspect))
    assert np.isnan(track.world).all()
    events = detect_events(track, body)
    assert not events.contacts and not events.toe_offs
