"""Decode walking videos and prepare MediaPipe skeleton tracks."""

import ctypes
import hashlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import av
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from goata.track import LEFT_HIP, N_LANDMARKS, RIGHT_HIP, Track

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
# The model the phone app is built with. Another one can move the landmarks.
MODEL_SHA256 = "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"
DEAD_PROXY = "0.0.0.0:0"  # Windows refuses it at once; a dead port on 127.0.0.1 takes 2 s.


def ensure_model(models_dir: Path) -> Path:
    """Cache the full landmarker model, publishing only complete downloads of the expected one."""
    model = models_dir / "pose_landmarker_full.task"
    if not model.is_file():
        models_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=models_dir, delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            urlretrieve(MODEL_URL, pending)
            if hashlib.sha256(pending.read_bytes()).hexdigest() != MODEL_SHA256:
                raise ValueError(
                    "The downloaded pose model is not the expected one. Run the command again. "
                    "If that doesn't help, the published model has changed: update GoataWoataML."
                )
            pending.replace(model)
        finally:
            pending.unlink(missing_ok=True)
    return model


class _ProxyInfo(ctypes.Structure):
    _fields_ = [("access", ctypes.c_ulong), ("proxy", ctypes.c_char_p), ("bypass", ctypes.c_char_p)]


def _block_statistics() -> None:
    """Stop MediaPipe reporting usage to Google, which it has no setting for.

    It sends through WinINet, so give WinINet a dead proxy, in this process only.
    """
    # shortcut: Windows only, like this tool; MediaPipe sends another way on Linux and macOS
    if sys.platform == "win32":
        info = _ProxyInfo(3, DEAD_PROXY.encode(), None)  # 3: INTERNET_OPEN_TYPE_PROXY
        # 38: INTERNET_OPTION_PROXY. oledll raises OSError if Windows refuses it.
        ctypes.oledll.urlmon.UrlMkSetSessionOption(38, ctypes.byref(info), ctypes.sizeof(info), 0)


class _UnsupportedRotation(ValueError):
    pass


def rotate_frame(img: np.ndarray, degrees: int) -> np.ndarray:
    """Apply the counterclockwise display rotation used by PyAV."""
    if degrees not in (0, 90, 180, 270, -90):
        raise _UnsupportedRotation(f"Unsupported display rotation: {degrees}")
    return np.ascontiguousarray(np.rot90(img, degrees // 90))


def read_frames(video: Path) -> Iterator[tuple[float, np.ndarray]]:
    """Yield seconds from the first frame and upright RGB uint8 pixels."""
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            start_pts = None
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("Missing video presentation timestamp")
                if start_pts is None:
                    start_pts = frame.pts
                    start_base = frame.time_base
                if frame.time_base == start_base:
                    elapsed = (frame.pts - start_pts) * start_base
                else:
                    elapsed = frame.pts * frame.time_base - start_pts * start_base
                rgb = frame.to_ndarray(format="rgb24")
                rotation = frame.rotation
                yield float(elapsed), rotate_frame(rgb, 180 if rotation == -180 else rotation)
            if start_pts is None:
                raise ValueError("No decodable video frames")
    except FileNotFoundError:
        raise
    except _UnsupportedRotation as error:
        raise ValueError(f"Can't read {video.name}: {error}") from error
    except (av.FFmpegError, OSError, IndexError, ValueError) as error:
        raise ValueError(
            f"Can't read {video.name}: re-export it as H.264 "
            "(iPhone: Settings → Camera → Formats → Most Compatible)"
        ) from error


def extract_raw(
    video: Path,
    model_path: Path,
    on_frame: Callable[[float, np.ndarray, np.ndarray | None], None] | None = None,
) -> Track:
    """Extract one time-aligned row per decoded frame."""
    _block_statistics()
    # shortcut: MediaPipe picks and tracks the most prominent person;
    # real multi-person tracking comes with the live app
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    times, world, image, visibility = [], [], [], []
    missing_world = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    missing_image = np.full((N_LANDMARKS, 2), np.nan, dtype=np.float32)
    missing_visibility = np.full(N_LANDMARKS, np.nan, dtype=np.float32)
    timestamp_ms = -1
    aspect = np.nan
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for t, rgb in read_frames(video):
            timestamp_ms = max(round(t * 1000), timestamp_ms + 1)
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(frame, timestamp_ms)
            if not times:
                # shortcut: assumes square pixels and one size per clip; read the stream's pixel shape if odd footage turns up
                aspect = rgb.shape[1] / rgb.shape[0]
            times.append(t)
            image_landmarks = None
            if result.pose_landmarks and result.pose_world_landmarks:
                points = result.pose_landmarks[0]
                image_landmarks = np.array([(p.x, p.y) for p in points], dtype=np.float32)
                image.append(image_landmarks)
                world.append([(p.x, p.y, p.z) for p in result.pose_world_landmarks[0]])
                visibility.append([p.visibility for p in points])
            else:
                world.append(missing_world)
                image.append(missing_image)
                visibility.append(missing_visibility)
            if on_frame is not None:
                on_frame(t, rgb, None if image_landmarks is None else image_landmarks.copy())

    return Track(
        np.array(times, dtype=np.float64),
        np.array(world, dtype=np.float32).reshape(-1, N_LANDMARKS, 3),
        np.array(image, dtype=np.float32).reshape(-1, N_LANDMARKS, 2),
        np.array(visibility, dtype=np.float32).reshape(-1, N_LANDMARKS),
        aspect,
        np.zeros(len(times), np.float32),  # The PC assumes a level tripod.
    )


def _smooth(t: np.ndarray, points: np.ndarray, window_s: float, tolerance: float) -> np.ndarray:
    if window_s <= 0:
        return points
    half = window_s / 2 + tolerance
    start = np.searchsorted(t, t - half, side="left")
    stop = np.searchsorted(t, t + half, side="right")
    valid = np.isfinite(points)
    totals = np.cumulative_sum(np.where(valid, points, 0), axis=0, dtype=float, include_initial=True)
    counts = np.cumulative_sum(valid, axis=0, include_initial=True)
    return np.divide(
        totals[stop] - totals[start], counts[stop] - counts[start],
        out=np.full_like(points, np.nan), where=valid,
    )


def clean(
    track: Track,
    min_vis: float = 0.5,
    max_gap_s: float = 0.25,
    smooth_s: float = 0.1,
    min_len_s: float = 2.0,
) -> list[Track]:
    """Mask low-confidence and offscreen points, bridge brief hip gaps, and smooth."""
    if not len(track):
        return []
    t, visibility, roll = track.t, track.visibility, track.roll.copy()
    visible = np.isfinite(visibility) & (visibility >= min_vis)
    # MediaPipe can predict confident 3D landmarks beyond the image boundaries.
    visible &= ((track.image >= 0) & (track.image <= 1)).all(axis=2)
    world = np.where((visible & np.isfinite(track.world).all(axis=2))[:, :, None], track.world, np.nan)
    image = np.where(visible[:, :, None], track.image, np.nan)
    missing = np.isnan(world[:, [LEFT_HIP, RIGHT_HIP], 0]).any(axis=1)
    if np.any(t[1:] <= t[:-1]):
        # Smoothing requires sorted times. Prefer a tracked row at each duplicate.
        order = np.lexsort((missing, t))
        rows = order[np.r_[True, np.diff(t[order]) != 0]]
        t, world, image, visibility, roll, missing = (
            a[rows] for a in (t, world, image, visibility, roll, missing)
        )

    # Allow roundoff in inclusive comparisons of elapsed video times.
    tolerance = 4 * np.spacing(max(1.0, abs(float(t[0])), abs(float(t[-1]))))
    boundaries = np.flatnonzero(np.diff(missing, prepend=False, append=False))
    spans = []
    first = 0
    for start, stop in boundaries.reshape(-1, 2):
        # Measure the missing run up to the first recovered frame.
        if (
            start > 0 and stop < len(t) and t[start - 1] < t[stop]
            and t[stop] - t[start] <= max_gap_s + tolerance
        ):
            weight = ((t[start:stop] - t[start - 1]) / (t[stop] - t[start - 1]))[:, None, None]
            for points in (world, image):
                gap = points[start:stop]
                estimate = (1 - weight) * points[start - 1] + weight * points[stop]
                np.copyto(gap, estimate, where=np.isnan(gap))
            gap = roll[start:stop]
            w = weight[:, 0, 0]
            np.copyto(gap, (1 - w) * roll[start - 1] + w * roll[stop], where=np.isnan(gap))
        else:
            spans.append((first, start))
            first = stop
    spans.append((first, len(t)))

    pieces = []
    for start, stop in spans:
        if start == stop or t[stop - 1] - t[start] < min_len_s - tolerance:
            continue
        frames = slice(start, stop)
        piece_t = t[frames].copy()
        pieces.append(Track(
            piece_t,
            _smooth(piece_t, world[frames], smooth_s, tolerance),
            _smooth(piece_t, image[frames], smooth_s, tolerance),
            visibility[frames].copy(),
            track.aspect,
            roll[frames].copy(),
        ))
    return pieces
