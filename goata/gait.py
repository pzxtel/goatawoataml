"""Hip-based body axes and ankle-based gait events."""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks

from goata.track import LEFT_ANKLE, LEFT_HIP, RIGHT_ANKLE, RIGHT_HIP, UP, Track


@dataclass
class BodyFrame:
    forward: np.ndarray  # (F, 3) horizontal unit vectors
    left: np.ndarray  # (F, 3) horizontal unit vectors


@dataclass(frozen=True)
class Contact:
    frame: int
    foot: str  # 'left' or 'right'
    t: float


@dataclass
class GaitEvents:
    contacts: list[Contact]
    toe_offs: list[Contact]


def _frames(seconds: float, fps: float) -> float:
    """Remove timestamp roundoff before a frame count is floored or ceiled."""
    return round(seconds * fps, 9)


def horizontal(v: np.ndarray) -> np.ndarray:
    """Project onto the ground and normalise, leaving undefined directions NaN."""
    flat = v - np.sum(v * UP, axis=-1, keepdims=True) * UP
    length = np.linalg.norm(flat, axis=-1, keepdims=True)
    return flat / np.where(length > 0, length, np.nan)


def body_frame(track: Track) -> BodyFrame:
    """Estimate facing and left directions over a centred half-second window."""
    hips = track.world[:, LEFT_HIP] - track.world[:, RIGHT_HIP]
    radius = int(_frames(0.25, track.fps)) if len(track) > 1 else 0
    window = np.ones(2 * radius + 1)

    def smooth(axis: np.ndarray) -> np.ndarray:
        # A sum has the same direction as the mean of the available vectors.
        unit = np.nan_to_num(horizontal(axis))
        return horizontal(convolve1d(unit, window, axis=0, mode="constant"))

    return BodyFrame(forward=smooth(np.cross(hips, UP)), left=smooth(hips))


def _event_frames(signal: np.ndarray, distance: float) -> np.ndarray:
    """Measure prominence within each visible stretch, spacing across the track."""
    finite = np.isfinite(signal)
    # Only genuine local peaks compete for spacing. Filling gaps in the
    # original signal would create artificial peaks at dropout boundaries.
    candidates = np.full(len(signal), -np.inf)
    edges = np.diff(finite, prepend=False, append=False)
    for start, stop in np.flatnonzero(edges).reshape(-1, 2):
        peaks, _ = find_peaks(signal[start:stop], prominence=0.05)
        candidates[start + peaks] = signal[start + peaks]
    # Rank the heights: scipy's order for equal peaks is unstable. The later one wins.
    peaks = np.flatnonzero(np.isfinite(candidates))
    candidates[peaks[np.argsort(candidates[peaks], kind="stable")]] = np.arange(len(peaks))
    return find_peaks(candidates, distance=distance)[0]


def detect_events(track: Track, body: BodyFrame) -> GaitEvents:
    """Find Zeni peaks and troughs in each ankle's fore-aft displacement."""
    events = GaitEvents([], [])
    if len(track) < 3:
        return events

    mid_hip = (track.world[:, LEFT_HIP] + track.world[:, RIGHT_HIP]) / 2
    distance = max(1, _frames(0.4, track.fps))
    for foot, ankle in (("left", LEFT_ANKLE), ("right", RIGHT_ANKLE)):
        signal = np.sum((track.world[:, ankle] - mid_hip) * body.forward, axis=1)
        for values, output in ((signal, events.contacts), (-signal, events.toe_offs)):
            for frame in _event_frames(values, distance):
                output.append(Contact(int(frame), foot, float(track.t[frame])))

    events.contacts.sort(key=lambda c: c.frame)
    events.toe_offs.sort(key=lambda c: c.frame)
    return events


def stance_slices(
    events: GaitEvents, foot: str, n_frames: int, fps: float
) -> list[slice]:
    """Return half-open stances up to the next same-foot toe-off or 0.6 s."""
    if not events.contacts:
        return []
    cap = int(_frames(0.6, fps))
    toe_offs = [c.frame for c in events.toe_offs if c.foot == foot]
    stances = []
    for contact in events.contacts:
        if contact.foot != foot:
            continue
        start = contact.frame
        stop = min(start + cap, n_frames)
        i = bisect_right(toe_offs, start)
        if i < len(toe_offs):
            stop = min(stop, toe_offs[i])
        if 0 <= start < stop:
            stances.append(slice(start, stop))
    return stances
