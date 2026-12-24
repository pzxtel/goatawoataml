import numpy as np

from goata import track as lm
from goata.gait import (
    Contact, GaitEvents, body_frame, detect_events, horizontal, stance_slices,
)
from tests.synth import synth_walk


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


def test_contacts_count_and_alternate():
    tr = synth_walk(n_steps=8)
    ev = detect_events(tr, body_frame(tr))
    assert 6 <= len(ev.contacts) <= 8
    feet = [c.foot for c in ev.contacts]
    assert all(a != b for a, b in zip(feet, feet[1:]))


def test_events_use_ankles_relative_to_hips_and_original_timestamps():
    tr = synth_walk(n_steps=2, yaw_deg=90)
    tr.t += 3.5
    tr.world[:, :, 0] += np.arange(len(tr))[:, None] * 0.1
    tr.world[:, [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]] = np.nan
    ev = detect_events(tr, body_frame(tr))
    assert ev.contacts == [Contact(23, "left", tr.t[23]), Contact(38, "right", tr.t[38])]
    assert ev.toe_offs == [Contact(23, "right", tr.t[23]), Contact(38, "left", tr.t[38])]


def test_missing_ankle_segments_do_not_create_events_at_gap_edges():
    tr = synth_walk(n_steps=8)
    tr.world[50:57, lm.LEFT_ANKLE] = np.nan
    tr.world[95:102, lm.LEFT_ANKLE] = np.nan
    tr.world[:, lm.RIGHT_ANKLE] = np.nan
    ev = detect_events(tr, body_frame(tr))
    assert [c.frame for c in ev.contacts] == [23, 83, 113]
    assert [c.frame for c in ev.toe_offs] == [38, 68, 128]


def test_small_and_too_close_peaks_are_ignored():
    tr = synth_walk(n_steps=0, fps=10)
    tr.world[[1, 3, 8], lm.LEFT_ANKLE, 2] = [-0.2, -0.1, -0.04]
    ev = detect_events(tr, body_frame(tr))
    assert ev.contacts == [Contact(1, "left", tr.t[1])]


def test_short_ankle_gap_does_not_reset_same_foot_event_spacing():
    tr = synth_walk(n_steps=0, fps=30)
    tr.world[[10, 16], lm.LEFT_ANKLE, 2] = [-0.1, -0.2]
    tr.world[[10, 16], lm.RIGHT_ANKLE, 2] = [0.2, 0.1]
    tr.world[13, [lm.LEFT_ANKLE, lm.RIGHT_ANKLE]] = np.nan
    ev = detect_events(tr, body_frame(tr))
    assert ev.contacts == [Contact(16, "left", tr.t[16])]
    assert ev.toe_offs == [Contact(10, "right", tr.t[10])]


def test_peaks_exactly_four_tenths_apart_survive_timestamp_roundoff():
    tr = synth_walk(n_steps=16, fps=30)
    tr.world[:, lm.LEFT_ANKLE, 2] = 0
    tr.world[[10, 22], lm.LEFT_ANKLE, 2] = -0.2
    ev = detect_events(tr, body_frame(tr))
    assert [c.frame for c in ev.contacts if c.foot == "left"] == [10, 22]


def test_later_of_two_equal_close_peaks_wins():
    tr = synth_walk(n_steps=40)
    # Many pairs of two heights, or an unstable sort may keep the order by luck.
    first = 5 + 30 * np.arange(20)
    tr.world[:, lm.LEFT_ANKLE, 2] = 0
    for frames in (first, first + 4):
        tr.world[frames, lm.LEFT_ANKLE, 2] = -np.tile([0.1, 0.2], 10)
    ev = detect_events(tr, body_frame(tr))
    assert [c.frame for c in ev.contacts if c.foot == "left"] == (first + 4).tolist()


def test_stance_slices_end_at_toe_off():
    tr = synth_walk(n_steps=8)
    ev = detect_events(tr, body_frame(tr))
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
