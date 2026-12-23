"""Keyboard-driven review of skeletons and blind labeling of trusted walks."""

from collections.abc import Iterator
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from goata import track as lm
from goata.arrows import leg_arrows
from goata.gait import body_frame, detect_events
from goata.laws import LAWS
from goata.pose import read_frames
from goata.record import WalkRecord, iter_metas, load_record, save_meta, video_for
from goata.rescore import rules_problem

_VIEWS = ("front", "side", "top")
_LABELS = {"g": "goata", "w": "woata", "c": "cant_tell", "b": "borderline"}


def label_queue(dataset: Path) -> list[str]:
    def priority(meta):
        if meta["labels"]["overall"]:
            return 2
        return 0 if meta["trust"] == "trusted" else 1

    return [rec_id for _, rec_id in sorted((priority(m), m["id"]) for m in iter_metas(dataset))]


def project(points: np.ndarray, forward: np.ndarray, left: np.ndarray, view: str) -> np.ndarray:
    """Project hip-centred world landmarks into a plane that turns with the walker."""
    axes = {"front": (-left, lm.UP), "side": (forward, lm.UP), "top": (forward, left)}
    return points @ np.column_stack(axes[view])


class LabelSession:
    def __init__(self, rec: WalkRecord, blind: bool):
        self.rec = rec
        self.blind = blind
        self.rows = [law.name for law in LAWS] + ["overall"]
        self.selected = 0
        self.labels = deepcopy(rec.meta["labels"])
        self.view = "front"
        self.playing = True

    def handle_key(self, key: str) -> str | None:
        if key in ("up", "down"):
            self.selected = (self.selected + (1 if key == "down" else -1)) % len(self.rows)
        elif key in _LABELS:
            row = self.rows[self.selected]
            if row == "overall":
                if key != "c":
                    self.labels["overall"] = _LABELS[key]
            elif key != "b":
                self.labels["laws"][row] = _LABELS[key]
        elif key == "v":
            self.view = _VIEWS[(_VIEWS.index(self.view) + 1) % len(_VIEWS)]
        elif key in (" ", "space"):
            self.playing = not self.playing
        elif key == "n":
            return "next"
        elif key == "q":
            return "quit"
        return None

    def _rows(self):
        for i, row in enumerate(self.rows):
            overall = row == "overall"
            label = "Overall" if overall else LAWS[i].label
            current = self.labels["overall"] if overall else self.labels["laws"].get(row)
            rule = ""
            if not self.blind:
                meta = self.rec.meta
                score = meta["overall"] if overall else meta["laws"][row]["score"]
                rule = "can't tell" if score is None else f"{score:.0f}"
            yield i == self.selected, label, current or "", rule

    def info_lines(self) -> list[str]:
        return [
            f"{'>' if selected else ' '} {label:<20} {current}" + (f"  rule {rule}" if rule else "")
            for selected, label, current, rule in self._rows()
        ]

    def finish(self) -> dict:
        meta = self.rec.meta
        meta["labels"] = self.labels
        if meta["trust"] == "auto":
            meta["trust"] = "corrected"
        return meta


def _video_frames(video: Path, times: np.ndarray, stop: Event | None = None) -> Iterator[np.ndarray]:
    """Match sorted track timestamps to video with just one frame of lookahead."""
    with closing(read_frames(video)) as frames:
        previous = following = next(frames, None)
        if previous is None:
            raise ValueError("Empty video")
        for t in times:
            while following is not None and following[0] < t:
                if stop is not None and stop.is_set():
                    return
                previous, following = following, next(frames, None)
            if following is not None and following[0] - t < t - previous[0]:
                yield following[1]
            else:
                yield previous[1]


def _decode(video: Path, times: np.ndarray, buffer: Queue, stop: Event) -> None:
    """Decode off the GUI thread, including any lead-in before this stretch."""
    def send(frame):
        while not stop.is_set():
            try:
                buffer.put(frame, timeout=0.05)
                return
            except Full:
                pass

    try:
        while not stop.is_set():
            with closing(_video_frames(video, times, stop)) as frames:
                for rgb in frames:
                    if stop.is_set():
                        return
                    scale = min(480 / rgb.shape[1], 640 / rgb.shape[0])
                    if scale < 1:
                        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    send(rgb)
    except (OSError, ValueError, cv2.error):
        send(None)


class _Playback:
    """Keep skeleton and video on the same frame, even if decoding falls behind."""

    def __init__(self, track: lm.Track, video: Path | None):
        self.times = track.t - track.t[0]
        self.period = track.duration + (1 / track.fps if len(track) > 1 else 1)
        self.index = -1
        self.start = None
        self.rgb = None
        self.buffer = None
        self.worker = None
        if video:
            self.buffer = Queue(maxsize=5)
            self.stop = Event()
            self.worker = Thread(target=_decode, args=(video, track.t, self.buffer, self.stop), daemon=True)
            self.worker.start()

    def advance(self) -> bool:
        now = monotonic()
        if self.start is None:
            self.start = now - self.times[max(0, self.index)]
        elapsed = now - self.start
        if self.index == len(self.times) - 1 and elapsed >= self.period:
            # Keep the displayed pair together while the decoder seeks to the start.
            if self.buffer is not None and self.buffer.empty():
                return False
            self.index, self.start, elapsed = -1, now, 0
        target = np.searchsorted(self.times, elapsed, side="right") - 1
        previous = self.index
        while self.index < target:
            if self.buffer is None:
                self.index = target
                break
            try:
                self.rgb = self.buffer.get_nowait()
            except Empty:
                self.start = None
                break
            if self.rgb is None:
                self.buffer = None  # Decode failed. Continue with just the skeleton.
            self.index += 1
        return self.index != previous

    def close(self):
        if self.worker:
            self.stop.set()
            self.worker.join(timeout=.5)


_BG, _PANEL = "#0c141e", "#142232"
_TEXT, _MUTED = "#f2f7ff", "#b2c6d9"
_LEFT, _RIGHT = "#66e6c4", "#ffbb76"
_KNEE_COLORS = {"outside": "#3cdc50", "inside": "#f03c3c", "unloaded": "#969696"}
_ARROW_M = 0.25
_BONES = (
    (_TEXT, [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.RIGHT_HIP, lm.LEFT_HIP, lm.LEFT_SHOULDER]),
    (_LEFT, [lm.LEFT_WRIST, 13, lm.LEFT_SHOULDER]),
    (_RIGHT, [lm.RIGHT_WRIST, 14, lm.RIGHT_SHOULDER]),
    (_LEFT, [lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX, lm.LEFT_ANKLE]),
    (_RIGHT, [lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE, lm.RIGHT_HEEL, lm.RIGHT_FOOT_INDEX, lm.RIGHT_ANKLE]),
)


def _panel(fig, bounds):
    ax = fig.add_axes(bounds, facecolor=_PANEL)
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    ax.spines[:].set_visible(False)
    return ax


def _text(ax, x, y, value, size=11, color=_TEXT, **kwargs):
    return ax.text(x, y, value, transform=ax.transAxes, va="center", fontsize=size, color=color, **kwargs)


def _label_table(fig, session, x):
    ax = _panel(fig, [x, .17, .98 - x, .72])
    _text(ax, .04, .95, "LAW", 10, _MUTED, weight="bold")
    _text(ax, .55, .95, "LABEL", 10, _MUTED, weight="bold")
    if not session.blind:
        _text(ax, .96, .95, "RULE", 10, _MUTED, weight="bold", ha="right")
    height = .9 / len(session.rows)
    rows = []
    for i, row in enumerate(session.rows):
        top = .9 - i * height
        center = top - height / 2
        y = center if session.blind or row == "overall" else center + .016
        highlight = ax.axhspan(top - height, top, color="#225064", lw=0)
        name = _text(ax, .035, y, "", 12, weight="bold")
        label = _text(ax, .55, y, "", 12, _LEFT)
        score = None
        if not session.blind:
            score = _text(ax, .96, y, "", 12, ha="right")
            if row != "overall":
                result = session.rec.meta["laws"][row]
                measurement = result["measurement"]
                detail = result["reason"] if measurement is None else f"{measurement:z.3f} {LAWS[i].unit}"
                _text(ax, .063, center - .023, detail, 10, _MUTED)
        rows.append((highlight, name, label, score))

    def refresh():
        for (selected, law, current, rule), (highlight, name, label, score) in zip(session._rows(), rows):
            highlight.set_visible(selected)
            name.set_text(law)
            label.set_text(current.replace("cant_tell", "can't tell") or "—")
            if score is not None:
                score.set_text(rule)

    return refresh


def _arrow_patches(ax):
    patches = {}
    for foot in ("left", "right"):
        for part in ("foot", "knee"):
            patches[foot, part] = ax.add_patch(FancyArrowPatch(
                (0, 0), (0, 0), arrowstyle="->", mutation_scale=12, lw=2, shrinkA=0, shrinkB=0,
                zorder=3, visible=False, gid=f"{foot} {part}",
            ))
    return patches


def _draw_arrows(patches, world, points, forward, left, view):
    for leg in leg_arrows(world, forward, left):
        knee, toe, color = (
            (lm.LEFT_KNEE, lm.LEFT_FOOT_INDEX, _LEFT) if leg.foot == "left"
            else (lm.RIGHT_KNEE, lm.RIGHT_FOOT_INDEX, _RIGHT)
        )
        for part, joint, direction, ink, dashed in (
            ("foot", toe, leg.toe, color, False),
            ("knee", knee, leg.knee, _KNEE_COLORS[leg.state], leg.state == "inside"),
        ):
            patch = patches[leg.foot, part]
            start = points[joint]
            shown = direction is not None and bool(np.isfinite(start).all())
            patch.set_visible(shown)
            if not shown:
                continue
            if view == "front":
                # Seen level, an arrow towards the camera would be a dot.
                step = np.array([-left @ direction, -0.5 * forward @ direction])
            else:
                step = project(direction, forward, left, view)
            patch.set_positions(start, start + _ARROW_M * step)
            patch.set_color(ink)
            patch.set_linestyle("--" if dashed else "-")


def _skeleton(fig, track, x, width, arrows: bool):
    body = body_frame(track)
    events = detect_events(track, body)
    ax = _panel(fig, [x, .23, width, .66])
    ax.set_aspect("equal", adjustable="box")
    aspect = ax.bbox.width / ax.bbox.height
    lines = [(ax.plot([], [], "o-", color=color, lw=2.5, ms=5)[0], path) for color, path in _BONES]
    head, = ax.plot([], [], "o-", color=_TEXT, ms=17, lw=2, markevery=[0])
    patches = _arrow_patches(ax) if arrows else None
    timeline = _panel(fig, [x, .17, width, .06])
    _text(timeline, .04, .5, "L", 10, _LEFT, weight="bold")
    _text(timeline, .09, .5, "R", 10, _RIGHT, weight="bold")
    _text(timeline, .14, .5, "Contacts", 10, _MUTED)
    duration = track.duration or 1
    for contact in events.contacts:
        color = _LEFT if contact.foot == "left" else _RIGHT
        pos = .41 + .54 * (contact.t - track.t[0]) / duration
        timeline.axvline(pos, .3, .7, color=color, lw=3)
    cursor = timeline.axvline(.41, .12, .88, color=_TEXT, lw=1.5)

    def draw(index, view):
        points = project(track.world[index], body.forward[index], body.left[index], view)
        for line, path in lines:
            line.set_data(*points[path].T)
        ears = points[[lm.LEFT_EAR, lm.RIGHT_EAR]].mean(axis=0)
        shoulders = points[[lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER]].mean(axis=0)
        head.set_data(*np.array([ears, shoulders]).T)
        if patches:
            _draw_arrows(patches, track.world[index], points, body.forward[index], body.left[index], view)
        pos = .41 + .54 * (track.t[index] - track.t[0]) / duration
        cursor.set_xdata([pos, pos])
        # Keep the scale fixed within a view, including across missing points.
        low, high = (-.65, .65) if view == "top" else (-1.12, .92)
        if ax.get_ylim() != (low, high):
            half_width = (high - low) * aspect / 2
            ax.set_ylim(low, high)
            ax.set_xlim(-max(.65, half_width), max(.65, half_width))
        # A front-facing walker's anatomical left appears on the viewer's right.
        if ax.xaxis_inverted() != (view == "front"):
            ax.xaxis.set_inverted(view == "front")

    return draw, (ax, timeline)


def _review(session: LabelSession, video: Path | None) -> str | None:
    track = session.rec.track
    with plt.rc_context({"toolbar": "None"}):
        fig = plt.figure(figsize=(12, 6.8), facecolor=_BG)
    canvas = fig.canvas
    canvas.manager.set_window_title("GOATA  /  Label walks")
    canvas.mpl_disconnect(canvas.manager.key_press_handler_id)
    chrome = _panel(fig, [0, 0, 1, 1])
    chrome.set_facecolor(_BG)
    mode = "Blind review" if session.blind else "Walk review"
    _text(chrome, .025, .947, f"GOATA   /   {mode}", 16, weight="bold")
    status = _text(chrome, .97, .947, "", 13, _LEFT, weight="bold", ha="right")
    _text(chrome, .025, .105, "↑ ↓   Select law or overall       G   Goata       W   Woata"
          "       C   Can't tell (law)       B   Borderline (overall)", 12)
    _text(chrome, .025, .05, "Space   Play / pause       V   Change view       N   Save & next"
          "       Q   Save & quit       Close window   Discard & quit", 11, _MUTED)

    x = .30 if session.blind else .02
    split = .57 if session.blind else .44
    draw, animated = _skeleton(fig, track, x, split - x - .015, arrows=not session.blind)
    refresh = _label_table(fig, session, split)
    refresh()
    image = None
    if session.blind:
        video_ax = _panel(fig, [.02, .17, .265, .72])
        animated += (video_ax,)
        message = "Loading video…" if video else "Video unavailable"
        notice = _text(video_ax, .5, .5, message, 13, _MUTED, ha="center")

    action = None
    playback = _Playback(track, video)

    def redraw():
        draw(max(0, playback.index), session.view)
        state = "Playing" if session.playing else "Paused"
        status.set_text(f"{session.view.capitalize()} view    /    {state}")
        canvas.draw_idle()

    def tick():
        nonlocal image
        if playback.index >= 0 and not session.playing:
            return
        if not playback.advance():
            return
        if video:
            if playback.rgb is None:
                if image is not None:
                    image.remove()
                    image = None
                notice.set_text("Video unavailable")
            elif image is None:
                notice.set_text("")
                video_ax.set_autoscale_on(True)
                image = video_ax.imshow(playback.rgb, interpolation="nearest")
                redraw()
                return
            else:
                image.set_data(playback.rgb)
        if canvas.supports_blit:
            # Redraw just the moving panels. Redrawing all table text per frame is costly.
            draw(playback.index, session.view)
            for ax in animated:
                fig.draw_artist(ax)
            canvas.blit()
        else:
            redraw()

    def on_key(event):
        nonlocal action
        if action:
            return  # Ignore queued keys while the window is closing.
        action = session.handle_key(event.key)
        if action:
            plt.close(fig)
            return
        if event.key in (" ", "space"):
            playback.start = None
        refresh()
        redraw()

    timer = canvas.new_timer(interval=15)
    timer.add_callback(tick)
    canvas.mpl_connect("key_press_event", on_key)
    canvas.mpl_connect("close_event", lambda event: timer.stop())
    try:
        redraw()
        timer.start()
        plt.show(block=True)
    finally:
        timer.stop()
        playback.close()
        plt.close(fig)
    return action


def run_label_tool(dataset: Path, private: Path) -> None:
    if problem := rules_problem(iter_metas(dataset), dataset):
        raise ValueError(problem)
    ids = label_queue(dataset)
    if not ids:
        print("No walks to label.")
    for rec_id in ids:
        rec = load_record(dataset, rec_id)
        session = LabelSession(rec, blind=rec.meta["trust"] == "trusted")
        video = video_for(private, rec_id) if session.blind else None
        action = _review(session, video if video and video.is_file() else None)
        if action is None:
            break
        session.finish()
        save_meta(rec, dataset)
        if action == "quit":
            break
