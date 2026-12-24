"""Replay the first tracked stretch with an on-screen gait readout."""

from contextlib import closing, suppress
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from goata import track as lm
from goata.arrows import LegArrows, image_step, leg_arrows
from goata.gait import body_frame
from goata.laws import LAWS, WalkScores, score_walk
from goata.pose import read_frames

_WINDOW = "GOATA gait preview"
_PANEL_WIDTH = 320
_PANEL_HEIGHT = 523
_BACKGROUND = (24, 20, 17)
_TEXT = (241, 237, 231)
_MUTED = (172, 160, 148)
_ACCENT = (172, 224, 114)
_RIGHT_LEG = (112, 184, 255)
_KNEE_COLORS = {"outside": (80, 220, 60), "inside": (60, 60, 240), "unloaded": (150, 150, 150)}
_LEFT_ELBOW, _RIGHT_ELBOW = 13, 14
_BONE_PATHS = (
    (_TEXT, (lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.RIGHT_HIP, lm.LEFT_HIP, lm.LEFT_SHOULDER)),
    (_ACCENT, (lm.LEFT_WRIST, _LEFT_ELBOW, lm.LEFT_SHOULDER)),
    (_ACCENT, (lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX, lm.LEFT_ANKLE)),
    (_RIGHT_LEG, (lm.RIGHT_WRIST, _RIGHT_ELBOW, lm.RIGHT_SHOULDER)),
    (_RIGHT_LEG, (lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE, lm.RIGHT_HEEL, lm.RIGHT_FOOT_INDEX, lm.RIGHT_ANKLE)),
)


def partial_scores(track: lm.Track, t_now: float) -> WalkScores | None:
    """Score only samples observed so far, after one second of tracked time."""
    if not len(track) or t_now < track.t[0] + 1.0:
        return None
    stop = int(np.searchsorted(track.t, t_now, side="right"))
    return score_walk(track.slice(0, stop))


def _draw_panel(panel: np.ndarray, scores: WalkScores | None) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX

    def write(text: str, y: int, size: float, color: tuple, *, align_right: bool = False) -> None:
        x = 20
        if align_right:
            width = cv2.getTextSize(text, font, size, 1)[0][0]
            x = _PANEL_WIDTH - 20 - width
        cv2.putText(panel, text, (x, y), font, size, color, 1, cv2.LINE_AA)

    def score_text(score: float | None) -> str:
        if scores is None:
            return "--"
        return "Can't tell" if score is None else f"{score:z.0f}"

    write("GOATA  /  GAIT READOUT", 31, 0.49, _ACCENT)
    write("Overall", 76, 0.72, _TEXT)
    overall = scores.overall if scores is not None else None
    headline = "Collecting..." if scores is None else score_text(overall)
    write(headline, 76, 0.72, _ACCENT if overall is not None else _MUTED, align_right=True)
    cv2.line(panel, (20, 97), (_PANEL_WIDTH - 20, 97), (62, 54, 47), 1)

    for i, law in enumerate(LAWS):
        y = 126 + 33 * i
        result = scores.laws[law.name] if scores is not None else None
        score = result.score if result is not None else None
        write(law.label, y, 0.48, _TEXT)
        write(score_text(score), y, 0.48, _ACCENT if score is not None else _MUTED, align_right=True)
        if result is not None and result.reason:
            write(result.reason, y + 13, 0.37, _MUTED, align_right=True)

    footer = panel.shape[0] - 20
    cv2.line(panel, (20, footer - 23), (_PANEL_WIDTH - 20, footer - 23), (62, 54, 47), 1)
    write("Q  Quit preview", footer, 0.48, _MUTED)


def _draw_arrow(
    bgr: np.ndarray, start: np.ndarray, step: np.ndarray, color: tuple, dashed: bool
) -> None:
    end = start + step
    # A dashed shaft is every other fifth; the head is two short lines back from the tip.
    parts = [(start + step * a / 5, start + step * (a + 1) / 5) for a in (0, 2, 4)]
    if not dashed:
        parts = [(start, end)]
    back = -0.3 * step
    side = 0.6 * np.array([-back[1], back[0]])
    parts += [(end, end + back + side), (end, end + back - side)]
    for width, ink in ((4, (20, 20, 20)), (2, color)):
        for a, b in parts:
            cv2.line(bgr, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), ink, width, cv2.LINE_AA)


def _draw_arrows(bgr: np.ndarray, pixels: np.ndarray, arrows: list[LegArrows]) -> None:
    def middle(*joints: int) -> np.ndarray | None:
        seen = pixels[list(joints)]
        seen = seen[np.isfinite(seen).all(axis=1)]
        return seen.mean(axis=0) if len(seen) else None  # one side will do

    shoulders = middle(lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER)
    hips = middle(lm.LEFT_HIP, lm.RIGHT_HIP)
    if shoulders is None or hips is None:
        return
    length = 0.6 * np.linalg.norm(shoulders - hips)
    legs = {"left": (lm.LEFT_KNEE, lm.LEFT_FOOT_INDEX, _ACCENT),
            "right": (lm.RIGHT_KNEE, lm.RIGHT_FOOT_INDEX, _RIGHT_LEG)}
    for leg in arrows:
        knee, toe, leg_color = legs[leg.foot]
        for joint, direction, color, dashed in (
            (toe, leg.toe, leg_color, False),
            (knee, leg.knee, _KNEE_COLORS[leg.state], leg.state == "inside"),
        ):
            if direction is None or not np.isfinite(pixels[joint]).all():
                continue
            _draw_arrow(bgr, pixels[joint], length * image_step(direction), color, dashed)


def _render(
    rgb: np.ndarray, points: np.ndarray, scores: WalkScores | None, arrows: list[LegArrows]
) -> np.ndarray:
    height, width = rgb.shape[:2]
    scale = min(1, 860 / width, 620 / height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if scale < 1:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    for color, path in _BONE_PATHS:
        for start, end in zip(path, path[1:]):
            segment = points[[start, end]]
            if np.isfinite(segment).all():
                a, b = np.rint(segment * (width - 1, height - 1)).astype(int)
                cv2.line(bgr, tuple(a), tuple(b), (20, 20, 20), 4, cv2.LINE_AA)
                cv2.line(bgr, tuple(a), tuple(b), color, 2, cv2.LINE_AA)
    _draw_arrows(bgr, points * (width - 1, height - 1), arrows)

    canvas_height = max(height, _PANEL_HEIGHT)
    canvas = np.empty((canvas_height, width + _PANEL_WIDTH, 3), dtype=np.uint8)
    canvas[:, :width] = (10, 10, 10)
    top = (canvas_height - height) // 2
    canvas[top:top + height, :width] = bgr
    # OpenCV drawing requires a contiguous destination.
    panel = np.full((canvas_height, _PANEL_WIDTH, 3), _BACKGROUND, dtype=np.uint8)
    _draw_panel(panel, scores)
    canvas[:, width:] = panel
    return canvas


def show_preview(video: Path, track: lm.Track) -> None:
    """Show upright video frames and the cleaned skeleton, using the source timestamps."""
    if not len(track):
        return
    start, end = track.t[0], track.t[-1]
    scores = None
    body = body_frame(track)
    next_score = start + 1.0
    clock_start = None
    window_open = False
    try:
        with closing(read_frames(video)) as frames:
            frame = next((frame for frame in frames if frame[0] >= start), None)
            last_interval = 0.0
            while frame is not None and frame[0] <= end:
                timestamp, rgb = frame
                right = int(np.searchsorted(track.t, timestamp))
                left = max(0, right - 1)
                nearest = left if timestamp - track.t[left] <= track.t[right] - timestamp else right
                if timestamp >= next_score:
                    scores = partial_scores(track, timestamp)
                    next_score = timestamp + 0.5
                if not window_open:
                    cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
                    window_open = True
                arrows = leg_arrows(track.world[nearest], body.forward[nearest], body.left[nearest])
                cv2.imshow(_WINDOW, _render(rgb, track.image[nearest], scores, arrows))
                if clock_start is None:
                    clock_start = monotonic() - (timestamp - start)

                frame = next(frames, None) if timestamp < end else None
                if frame is not None and frame[0] <= end:
                    last_interval = frame[0] - timestamp
                deadline = clock_start + (timestamp - start) + last_interval
                delay = max(1, round((deadline - monotonic()) * 1000))
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except cv2.error as error:
        raise ValueError(f"Could not display preview for {video.name}: {error}") from error
    finally:
        if window_open:
            with suppress(cv2.error):
                cv2.destroyWindow(_WINDOW)
