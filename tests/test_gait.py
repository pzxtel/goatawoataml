from dataclasses import replace

import numpy as np
import pytest

from goata import track as lm
from goata.flat import step_events
from goata.gait import (
    BodyFrame, Contact, GaitEvents, body_frame, detect_events, horizontal, stance_slices,
)
from goata.track import Track
from tests.synth import hide, synth_walk


def side_on(n_frames, fps=30):
    """A still, flat walker seen side-on, for hand-made ankle peaks."""
    track = Track(
        np.arange(n_frames) / fps, np.zeros((n_frames, 33, 3)), np.zeros((n_frames, 33, 2)),
        np.ones((n_frames, 33)), 1.0, np.zeros(n_frames),
    )
    body = BodyFrame(forward=np.tile([1.0, 0, 0], (n_frames, 1)), left=np.zeros((n_frames, 3)))
    return track, body


def test_horizontal_normalises_vectors_and_marks_vertical_input_undefined():
    directions = horizontal(np.array([[3, 7, 4], [0, 2, 0]]))
    assert np.allclose(directions[0], [0.6, 0, 0.8])
    assert np.isnan(directions[1]).all()


def test_forward_faces_camera():
    b = body_frame(synth_walk(yaw_deg=0))
    assert np.allclose(b.forward, [0, 0, -1], atol=0.05)
    assert np.allclose(b.left, [1, 0, 0], atol=0.05)


def test_forward_walking_right():
    b = body_frame(synth_walk(yaw_deg=90))
    assert np.allclose(b.forward, [1, 0, 0], atol=0.05)


def test_body_frame_centres_half_second_window_and_ignores_missing_hips():
    tr = synth_walk(fps=10)
    tr.world[6:] = synth_walk(fps=10, yaw_deg=90).world[6:]
    tr.world[5, lm.LEFT_HIP] = np.nan
    tr.world[10:20, lm.LEFT_HIP] = np.nan
    b = body_frame(tr)
    assert np.allclose(b.forward[5], np.array([1, 0, -1]) / np.sqrt(2))
    assert np.allclose(b.left[4], np.array([3, 0, 1]) / np.sqrt(10))
    assert np.isnan(b.forward[15]).all()
    assert np.isnan(b.left[15]).all()


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
@pytest.mark.parametrize("yaw", [0, 20, 40, 90, 140, 160, 180, 270])
def test_known_contacts_are_found(fps, yaw):
    contacts = step_events(synth_walk(yaw_deg=yaw, fps=fps)).contacts
    assert [c.foot for c in contacts] == ["left", "right"] * 4
    np.testing.assert_allclose([c.t for c in contacts], 0.75 + 0.5 * np.arange(8), atol=1 / fps + 1e-6)


def assert_steps_counted_once(contacts):
    """Each contact is a different step of the synthetic walk, by the right foot."""
    steps = [round((c.t - 0.75) / 0.5) for c in contacts]
    assert len(steps) == len(set(steps))
    assert all(c.foot == ("left", "right")[step % 2] for c, step in zip(contacts, steps))


@pytest.mark.parametrize(("start", "end"), [(0, 90), (0, -90), (180, 90), (90, 180), (90, 0), (0, 180)])
@pytest.mark.parametrize("n_steps", range(12, 20))
def test_a_turn_never_counts_a_step_twice(start, end, n_steps):
    contacts = step_events(synth_walk(n_steps=n_steps, yaw_deg=start, turn_to_yaw=end)).contacts
    assert len(contacts) >= n_steps - 2
    assert_steps_counted_once(contacts)


@pytest.mark.parametrize(("first", "second"), [(20, 40), (50, 70), (140, 160)])
@pytest.mark.parametrize("block", [10, 20, 45])
def test_hovering_at_a_view_boundary_never_doubles_a_step(first, second, block):
    one, other = (synth_walk(n_steps=16, yaw_deg=yaw) for yaw in (first, second))
    swap = (np.arange(len(one)) // block % 2 == 1)[:, None, None]
    track = replace(
        one, world=np.where(swap, other.world, one.world), image=np.where(swap, other.image, one.image),
    )
    assert_steps_counted_once(step_events(track).contacts)


def test_contacts_count_and_alternate():
    ev = step_events(synth_walk(n_steps=8))
    assert 6 <= len(ev.contacts) <= 8
    feet = [c.foot for c in ev.contacts]
    assert all(a != b for a, b in zip(feet, feet[1:]))


@pytest.mark.parametrize("yaw", [0, 45, 90, 180])
@pytest.mark.parametrize(("growth", "drift", "steps"), [
    (0, 0, 0), (0.02, 0, 0), (0.05, 0, 8), (-0.05, 0, 8), (0, 0.1, 0), (0, 0.25, 8), (0, -0.25, 8),
])
def test_steps_need_a_walker_who_travels(yaw, growth, drift, steps):
    walk = synth_walk(yaw_deg=yaw, growth=growth, aspect=9 / 16)
    trunk = 0.5 / 4  # of the picture's height
    walk.image[:, :, 0] += drift * trunk / walk.aspect * walk.t[:, None]
    assert len(step_events(walk).contacts) == steps


@pytest.mark.parametrize("yaw", [0, 180, 90])
def test_jitter_of_a_person_standing_still_is_no_walk(yaw):
    walk = synth_walk(n_steps=16, yaw_deg=yaw, growth=0)
    rng = np.random.default_rng(0)
    walk.image = walk.image[:1] + rng.normal(0, 0.003, walk.image.shape)
    assert step_events(walk).contacts == []


def test_events_use_ankles_relative_to_hips_and_original_timestamps():
    tr = synth_walk(n_steps=2, yaw_deg=90)
    tr.t += 3.5
    tr.image[:, :, 0] += np.arange(len(tr))[:, None] * 0.01  # the whole walker crosses the picture
    hide(tr, slice(None), [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX])
    ev = step_events(tr)
    assert ev.contacts == [Contact(23, "left", tr.t[23]), Contact(38, "right", tr.t[38])]
    assert ev.toe_offs == [Contact(23, "right", tr.t[23]), Contact(38, "left", tr.t[38])]


def test_missing_ankle_segments_do_not_create_events_at_gap_edges():
    tr = synth_walk(n_steps=8, yaw_deg=90)
    hide(tr, slice(50, 57), [lm.LEFT_ANKLE])
    hide(tr, slice(95, 102), [lm.LEFT_ANKLE])
    hide(tr, slice(None), [lm.RIGHT_ANKLE])
    ev = step_events(tr)
    assert [c.frame for c in ev.contacts] == [23, 83, 113]
    assert [c.frame for c in ev.toe_offs] == [38, 68, 128]


def test_small_and_too_close_peaks_are_ignored():
    tr, body = side_on(16, fps=10)
    tr.world[[1, 6, 13], lm.LEFT_ANKLE, 0] = [0.6, 0.3, 0.12]
    ev = detect_events(tr, body)
    assert ev.contacts == [Contact(1, "left", tr.t[1])]


def test_short_ankle_gap_does_not_reset_same_foot_event_spacing():
    tr, body = side_on(40)
    tr.world[[10, 25], lm.LEFT_ANKLE, 0] = [0.3, 0.6]
    tr.world[[10, 25], lm.RIGHT_ANKLE, 0] = [-0.6, -0.3]
    tr.world[17, [lm.LEFT_ANKLE, lm.RIGHT_ANKLE]] = np.nan
    ev = detect_events(tr, body)
    assert ev.contacts == [Contact(25, "left", tr.t[25])]
    assert ev.toe_offs == [Contact(10, "right", tr.t[10])]


def test_peaks_exactly_six_tenths_apart_survive_timestamp_roundoff():
    tr, body = side_on(40)
    tr.world[[10, 28], lm.LEFT_ANKLE, 0] = 0.6
    ev = detect_events(tr, body)
    assert [c.frame for c in ev.contacts if c.foot == "left"] == [10, 28]


def test_later_of_two_equal_close_peaks_wins():
    tr, body = side_on(630)
    # Many pairs of two heights, or an unstable sort may keep the order by luck.
    first = 5 + 30 * np.arange(20)
    for frames in (first, first + 4):
        tr.world[frames, lm.LEFT_ANKLE, 0] = np.tile([0.3, 0.6], 10)
    ev = detect_events(tr, body)
    assert [c.frame for c in ev.contacts if c.foot == "left"] == (first + 4).tolist()


def test_stance_slices_end_at_toe_off():
    tr = synth_walk(n_steps=8)
    ev = step_events(tr)
    assert stance_slices(ev, "left", len(tr), tr.fps) == [
        slice(23, 38), slice(53, 68), slice(83, 98), slice(113, 128),
    ]


def test_stance_stops_at_next_same_foot_toe_off_time_limit_or_track_end():
    events = GaitEvents(
        contacts=[
            Contact(0, "left", 0), Contact(10, "right", 1),
            Contact(20, "right", 2), Contact(30, "right", 3),
        ],
        toe_offs=[
            Contact(8, "right", 0.8), Contact(11, "left", 1.1),
            Contact(14, "right", 1.4), Contact(29, "right", 2.9),
        ],
    )
    assert stance_slices(events, "right", 32, 10) == [
        slice(10, 14), slice(20, 26), slice(30, 32),
    ]


def test_missing_toe_off_never_extends_stance_beyond_point_six_seconds():
    events = GaitEvents([Contact(0, "left", 0)], [])
    assert stance_slices(events, "left", 100, 29.97) == [slice(0, 17)]
