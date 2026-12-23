from pathlib import Path

import cv2
import numpy as np
import pytest

from goata import preview
from goata.laws import LAWS, score_walk
from goata.track import LEFT_HIP, LEFT_KNEE
from tests.synth import synth_walk


def test_panel_fits_every_law():
    # The last law's reason must clear the footer's rule.
    assert 126 + 33 * (len(LAWS) - 1) + 13 < preview._PANEL_HEIGHT - 43


def test_partial_scores_grow_over_time():
    track = synth_walk(n_steps=10)
    assert preview.partial_scores(track, 0.5) is None
    early = preview.partial_scores(track, 2.0)
    late = preview.partial_scores(track, track.t[-1])
    assert late.n_contacts > early.n_contacts


def test_partial_scores_use_elapsed_time_and_only_observed_samples():
    track = synth_walk(n_steps=10)
    track.t += 7.25
    assert preview.partial_scores(track, 8.24) is None
    assert preview.partial_scores(track, 8.25) == score_walk(track.slice(0, 31))
    # At 10.24 the next sample is at 10.25, closer than the last observed sample.
    assert preview.partial_scores(track, 10.24) == score_walk(track.slice(0, 90))


@pytest.fixture
def display(monkeypatch):
    frames, delays, closed = [], [], []

    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, image: frames.append(image.copy()))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", closed.append)

    def wait(delay):
        delays.append(delay)
        return -1

    monkeypatch.setattr(cv2, "waitKey", wait)
    return frames, delays, closed


@pytest.mark.parametrize("width,height", [(200, 120), (120, 200)])
def test_preview_crops_to_first_stretch_and_draws_nearest_visible_bone(
    monkeypatch, display, width, height,
):
    track = synth_walk().slice(0, 3)
    track.t[:] = [5.0, 5.2, 5.9]
    track.image[:] = np.nan
    track.image[0, LEFT_HIP] = (0.25, 0.5)
    track.image[1, [LEFT_HIP, LEFT_KNEE]] = [(0.25, 0.25), (0.75, 0.25)]
    track.image[2, [LEFT_HIP, LEFT_KNEE]] = [(0.25, 0.75), (0.75, 0.75)]
    rgb = np.full((height, width, 3), (19, 37, 61), dtype=np.uint8)
    monkeypatch.setattr(
        preview, "read_frames",
        lambda video: ((t, rgb) for t in [0.0, 5.0, 5.15, 5.9, 6.0]),
    )

    preview.show_preview(Path("synthetic.mov"), track)

    frames, delays, closed = display
    assert len(frames) == 3
    # The stand-in for waitKey returns immediately, so the delays are
    # measured from the first displayed frame, minus rendering overhead.
    assert delays[0] == pytest.approx(150, abs=100)
    assert delays[1] == pytest.approx(900, abs=100)
    assert len(closed) == 1
    canvas_height, canvas_width = frames[0].shape[:2]
    assert canvas_width > width and canvas_height >= height
    top = (canvas_height - height) // 2
    assert np.all(frames[0][top:top + height, :width] == (61, 37, 19))
    assert np.any(frames[1][top + height // 4, width // 2] != (61, 37, 19))
    assert np.any(frames[2][top + 3 * height // 4, width // 2] != (61, 37, 19))


def test_preview_scores_refresh_every_half_second(monkeypatch, display):
    track = synth_walk(n_steps=10)
    rgb = np.zeros((120, 200, 3), dtype=np.uint8)
    monkeypatch.setattr(
        preview, "read_frames",
        lambda video: ((t, rgb) for t in [0.0, 1.0, 1.5, 2.0, 2.45, 2.5]),
    )

    preview.show_preview(Path("synthetic.mov"), track)

    frames, _, _ = display
    collecting, ready = (frame[:, 200:] for frame in frames[:2])
    before_fourth_contact, cached, refreshed = (frame[:, 200:] for frame in frames[3:])
    assert not np.array_equal(collecting, ready)
    np.testing.assert_array_equal(before_fourth_contact, cached)
    assert not np.array_equal(cached, refreshed)


def test_quit_closes_window_and_video_iterator(monkeypatch, display):
    track = synth_walk()
    decoder_closed = []

    def frame_source(video):
        try:
            for timestamp in track.t:
                yield timestamp, np.zeros((120, 200, 3), dtype=np.uint8)
        finally:
            decoder_closed.append(True)

    monkeypatch.setattr(preview, "read_frames", frame_source)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord("q"))

    preview.show_preview(Path("synthetic.mov"), track)

    frames, _, closed = display
    assert len(frames) == len(closed) == len(decoder_closed) == 1
