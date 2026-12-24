from queue import Queue
from threading import Event

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, TimerBase
from matplotlib.colors import to_hex
from matplotlib.patches import FancyArrowPatch

from goata.cli import main
from goata.label import LabelSession, _Playback, _review, _skeleton, _video_frames, label_queue, project
from goata.laws import score_walk
from goata.record import link_video, load_record, new_record, save_record
from goata.track import LEFT_KNEE, LEFT_WRIST
from tests.synth import synth_walk
from tests.test_arrows import pose
from tests.test_rescore import make_old, save_walk


def _rec(trust="auto"):
    track = synth_walk()
    return new_record(track, score_walk(track), "recorded", trust, "p01" if trust == "trusted" else "")


def test_keys_set_labels_and_correct_trust():
    session = LabelSession(_rec(), blind=False)
    session.handle_key("w")
    session.handle_key("b")
    session.handle_key("down")
    session.handle_key("c")
    session.handle_key("up")
    assert session.selected == 0
    session.selected = session.rows.index("overall")
    session.handle_key("b")
    session.handle_key("c")
    meta = session.finish()
    assert meta["labels"]["laws"]["straight_feet"] == "woata"
    assert meta["labels"]["laws"]["narrow_base"] == "cant_tell"
    assert meta["labels"]["overall"] == "borderline"
    assert meta["trust"] == "corrected"


def test_trusted_stays_trusted_and_blind_hides_scores():
    rec = _rec("trusted")
    session = LabelSession(rec, blind=True)
    session.handle_key("g")
    lines = session.info_lines()
    assert len(lines) == 11
    assert lines[0] == "> Straight feet        goata"
    assert lines[-1] == "  Overall              "
    assert not any(c.isdigit() for line in lines for c in line)
    assert all("rule" not in line for line in lines)
    assert session.finish()["trust"] == "trusted"
    rec.meta["overall"] = 87.7
    lines = LabelSession(rec, blind=False).info_lines()
    assert lines[0] == "> Straight feet        goata  rule 100"
    assert lines[6] == "  Heel away              rule can't tell"
    assert lines[-1] == "  Overall                rule 88"


def test_playback_and_action_keys():
    session = LabelSession(_rec(), blind=False)
    assert session.view == "front"
    for view in ("side", "top", "front"):
        session.handle_key("v")
        assert session.view == view
    assert session.playing
    session.handle_key("space")
    assert not session.playing
    session.handle_key(" ")
    assert session.playing
    assert session.handle_key("n") == "next"
    assert session.handle_key("q") == "quit"


@pytest.mark.parametrize(("view", "expected"), [
    ("front", [-2, 3]), ("side", [1, 3]), ("top", [1, 2]),
])
def test_projection(view, expected):
    points = np.zeros((33, 3))
    points[0] = [2, -3, -1]
    out = project(points, forward=np.array([0., 0, -1]), left=np.array([1., 0, 0]), view=view)
    assert out.shape == (33, 2)
    assert out[0] == pytest.approx(expected)


def test_front_display_matches_camera_and_side_and_top_face_right():
    plt.switch_backend("Agg")
    track = synth_walk()
    # Left wrist is on the viewer's right and behind the walker.
    track.world[0, LEFT_WRIST] = [.42, -.3, .25]
    fig = plt.figure()
    try:
        draw, (pose, _) = _skeleton(fig, track, .02, .4, arrows=True)
        for view, right in (("front", True), ("side", False), ("top", False), ("front", True)):
            draw(0, view)
            fig.canvas.draw()
            wrist = pose.lines[1].get_xydata()[0]
            x = pose.transData.transform(wrist)[0]
            assert (x > pose.transAxes.transform([.5, .5])[0]) == right
    finally:
        plt.close(fig)


def test_loop_keeps_last_skeleton_until_next_video_frame_arrives(monkeypatch):
    track = synth_walk().slice(0, 2)
    playback = _Playback(track, None)
    playback.buffer = Queue()
    playback.buffer.put("first")
    playback.buffer.put("last")
    now = 0.
    monkeypatch.setattr("goata.label.monotonic", lambda: now)
    assert playback.advance()
    now = track.t[-1]
    assert playback.advance()
    now = playback.period + 1
    assert not playback.advance()
    assert (playback.index, playback.rgb) == (1, "last")
    playback.buffer.put("first")
    assert playback.advance()
    assert (playback.index, playback.rgb) == (0, "first")


def test_queue_unlabelled_trusted_first(tmp_path):
    for name, trust, overall in (
        ("a", "auto", "goata"), ("b", "trusted", "woata"), ("c", "auto", None),
        ("d", "trusted", None), ("e", "trusted", None), ("f", "corrected", None),
    ):
        rec = _rec(trust)
        rec.meta["labels"]["overall"] = overall
        rec.meta["id"] = rec.id = name
        save_record(rec, tmp_path)
    assert label_queue(tmp_path) == ["d", "e", "c", "f", "a", "b"]


def test_video_uses_nearest_absolute_timestamp_and_stops_early(tmp_path, monkeypatch):
    def read(video):
        for i, t in enumerate([0., 8.0, 8.1, 8.5, 9.0]):
            yield t, np.full((3, 4, 3), i, dtype=np.uint8)
        pytest.fail("Decoded past the end of the tracked stretch")

    monkeypatch.setattr("goata.label.read_frames", read)
    frames = _video_frames(tmp_path / "clip.mov", np.array([8.04, 8.08, 8.2, 8.4, 8.6]))
    assert [rgb[0, 0, 0] for rgb in frames] == [1, 2, 2, 3, 3]


def _text(fig):
    return "\n".join(t.get_text() for ax in fig.axes for t in ax.texts)


def _press(fig, key):
    fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, key))


def test_label_cli_missing_video_is_blind_then_reviews_auto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plt.switch_backend("Agg")
    dataset = tmp_path / "dataset"
    trusted, auto = _rec("trusted"), _rec()
    for rec in (trusted, auto):
        save_record(rec, dataset)
    original_track = (dataset / f"{auto.id}.npz").read_bytes()

    def review(**kwargs):
        fig = plt.gcf()
        assert fig.canvas.toolbar is None
        fig.canvas.draw()
        pose = next(ax for ax in fig.axes if any(line.get_marker() == "o" for line in ax.lines))
        for line in pose.lines:
            for x, y in line.get_xydata():
                assert pose.bbox.contains(*pose.transData.transform([x, y]))
        text = _text(fig).lower()
        if "blind" in text:
            assert "video unavailable" in text
            assert all(item not in text for item in ("rule", "deg", "ratio", "no side", trusted.id))
            _press(fig, " ")
            _press(fig, "v")
            assert "paused" in _text(fig).lower() and "side" in _text(fig).lower()
            _press(fig, "g")
            _press(fig, "n")
            _press(fig, "down")  # A queued event must not cancel save and next.
        else:
            assert "deg" in text and "ratio" in text and "no side/diagonal view" in text
            _press(fig, "w")
            _press(fig, "q")
            _press(fig, "g")

    monkeypatch.setattr(plt, "show", review)
    assert main(["label"]) == 0
    assert load_record(dataset, trusted.id).meta["labels"]["laws"] == {"straight_feet": "goata"}
    saved = load_record(dataset, auto.id).meta
    assert saved["trust"] == "corrected"
    assert saved["labels"]["laws"]["straight_feet"] == "woata"
    assert (dataset / f"{auto.id}.npz").read_bytes() == original_track


def test_window_close_does_not_promote_auto(tmp_path, monkeypatch):
    plt.switch_backend("Agg")
    rec = _rec()
    save_record(rec, tmp_path)
    monkeypatch.setattr(plt, "show", lambda **kwargs: plt.close(plt.gcf()))
    assert main(["label", str(tmp_path), "--private", str(tmp_path / "links")]) == 0
    assert load_record(tmp_path, rec.id).meta == rec.meta


def test_trusted_video_replays_with_track_and_pauses(tmp_path, monkeypatch):
    plt.switch_backend("Agg")
    rec = _rec("trusted")
    rec.track = rec.track.slice(0, 3)
    rec.track.t = np.array([5., 5.1, 5.4])
    dataset, private = tmp_path / "walks", tmp_path / "links"
    save_record(rec, dataset)
    video = tmp_path / "test.mov"
    video.touch()
    link_video(private, rec.id, video)
    buffered = Event()
    passes = 0

    def read(path):
        nonlocal passes
        assert path == video
        passes += 1
        for i, t in enumerate([0., 4.99, 5.16, 5.4]):
            yield t, np.full((3, 4, 3), i, dtype=np.uint8)
            if passes == 2 and i == 2:
                buffered.set()  # The first frame of the second loop is ready.

    monkeypatch.setattr("goata.label.read_frames", read)
    timers = []
    monkeypatch.setattr(TimerBase, "start", lambda timer: timers.append(timer))
    now = 10.
    monkeypatch.setattr("goata.label.monotonic", lambda: now)

    def review(**kwargs):
        nonlocal now
        fig = plt.gcf()
        tick, _, _ = timers[-1].callbacks[0]
        assert buffered.wait(timeout=5)
        tick()
        image, = [im for ax in fig.axes for im in ax.images]
        assert image.get_array()[0, 0, 0] == 1
        now += .12
        tick()
        assert image.get_array()[0, 0, 0] == 2
        _press(fig, " ")
        now += 3
        tick()
        assert image.get_array()[0, 0, 0] == 2
        _press(fig, " ")
        tick()
        now += .35
        tick()
        assert image.get_array()[0, 0, 0] == 3
        now += .3
        tick()
        assert image.get_array()[0, 0, 0] == 1
        assert "rule" not in _text(fig).lower()
        _press(fig, "q")

    monkeypatch.setattr(plt, "show", review)
    assert main(["label", str(dataset), "--private", str(private)]) == 0


@pytest.mark.parametrize(("version", "error"), [("2", "older rules"), ("4", "newer rules")])
def test_label_cli_stops_on_outdated_walks_before_opening(tmp_path, monkeypatch, capsys, version, error):
    dataset, private = tmp_path / "walks", tmp_path / "private"
    make_old(dataset, save_walk(dataset, "trusted", "p01").id, rules_version=version)
    saved = next(dataset.glob("*.json")).read_bytes()
    monkeypatch.setattr("goata.label._review", lambda *args: pytest.fail("Opened a window"))

    assert main(["label", str(dataset), "--private", str(private)]) == 1
    assert error in capsys.readouterr().err
    assert next(dataset.glob("*.json")).read_bytes() == saved
    assert not private.exists()


def _arrows(fig):
    return {a.get_gid(): a for a in fig.findobj(FancyArrowPatch)}


def _knee_walk(trust):
    track = synth_walk(knee_forward=0.06)
    return new_record(track, score_walk(track), "recorded", trust, "p01" if trust == "trusted" else "")


@pytest.mark.parametrize("blind", [True, False])
def test_blind_review_has_no_arrows(monkeypatch, blind):
    plt.switch_backend("Agg")
    rec = _knee_walk("trusted" if blind else "auto")
    timers = []
    monkeypatch.setattr(TimerBase, "start", lambda timer: timers.append(timer))
    now = 0.
    monkeypatch.setattr("goata.label.monotonic", lambda: now)
    seen = set()

    def review(**kwargs):
        nonlocal now
        fig = plt.gcf()
        tick, _, _ = timers[-1].callbacks[0]
        for _ in range(3):  # front, side, top
            for _ in range(len(rec.track) + 1):
                tick()
                seen.update(name for name, a in _arrows(fig).items() if a.get_visible())
                now += 1 / rec.track.fps
            _press(fig, "v")
        _press(fig, "q")

    monkeypatch.setattr(plt, "show", review)
    assert _review(LabelSession(rec, blind=blind), None) == "quit"
    assert seen == (set() if blind else {"left knee", "left foot", "right knee", "right foot"})


def test_unreadable_knee_hides_the_previous_arrow():
    plt.switch_backend("Agg")
    track = synth_walk(knee_forward=0.06)
    fig = plt.figure()
    try:
        draw, _ = _skeleton(fig, track, .02, .4, arrows=True)
        draw(30, "front")
        assert _arrows(fig)["left knee"].get_visible()
        track.world[31, LEFT_KNEE] = np.nan
        draw(31, "front")
        assert not _arrows(fig)["left knee"].get_visible()
        assert _arrows(fig)["left foot"].get_visible()
    finally:
        plt.close(fig)


@pytest.mark.parametrize(("knee_out_deg", "color", "style", "side"), [
    (20, "#3cdc50", "solid", 1), (-20, "#f03c3c", "dashed", -1),
])
def test_review_knee_arrow_in_the_front_view(knee_out_deg, color, style, side):
    plt.switch_backend("Agg")
    # The synthetic walker's feet stay level, so the loaded leg comes from the arrow pose.
    track = synth_walk()
    fig = plt.figure()
    try:
        draw, (ax, _) = _skeleton(fig, track, .02, .4, arrows=True)
        track.world[30] = pose(knee_out_deg)
        draw(30, "front")
        arrow = _arrows(fig)["left knee"]
        assert arrow.get_visible()
        assert to_hex(arrow.get_edgecolor()) == color
        assert arrow.get_linestyle() in (style, {"solid": "-", "dashed": "--"}[style])
        # On screen, the walker's left is on the viewer's right.
        start, end = ax.transData.transform(arrow._posA_posB)
        assert side * (end[0] - start[0]) > 0
        track.world[30, LEFT_KNEE] = np.nan
        draw(30, "front")
        assert not arrow.get_visible()
    finally:
        plt.close(fig)
