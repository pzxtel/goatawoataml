"""Hip-based body axes and ankle-based gait events."""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks

from goata.track import (
    LEFT_ANKLE, LEFT_HIP, LEFT_SHOULDER, RIGHT_ANKLE, RIGHT_HIP, RIGHT_SHOULDER, UP, Track,
)


@dataclass
class BodyFrame:
    forward: np.ndarray  # (F, 3) horizontal unit vectors, or zero in goata.flat's
    left: np.ndarray  # (F, 3) horizontal unit vectors, or zero in goata.flat's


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


def _event_frames(signal: np.ndarray, distance: float, prominence: float) -> np.ndarray:
    """Measure prominence within each visible stretch, spacing across the track."""
    finite = np.isfinite(signal)
    # Only genuine local peaks compete for spacing. Filling gaps in the
    # original signal would create artificial peaks at dropout boundaries.
    candidates = np.full(len(signal), -np.inf)
    edges = np.diff(finite, prepend=False, append=False)
    for start, stop in np.flatnonzero(edges).reshape(-1, 2):
        peaks, _ = find_peaks(signal[start:stop], prominence=prominence)
        candidates[start + peaks] = signal[start + peaks]
    # Rank the heights: scipy's order for equal peaks is unstable. The later one wins.
    peaks = np.flatnonzero(np.isfinite(candidates))
    candidates[peaks[np.argsort(candidates[peaks], kind="stable")]] = np.arange(len(peaks))
    return find_peaks(candidates, distance=distance)[0]


def _travelling(track: Track, contacts: list[Contact]) -> list[Contact]:
    """Keep the contacts around which the walker nears, recedes or crosses the picture."""
    if not contacts:
        return []  # an infinite aspect has none, and can't be multiplied
    image = track.image * [track.aspect, 1]
    hips = (image[:, LEFT_HIP] + image[:, RIGHT_HIP]) / 2
    shoulders = (image[:, LEFT_SHOULDER] + image[:, RIGHT_SHOULDER]) / 2
    trunk = np.linalg.norm(shoulders - hips, axis=1)

    def travels(contact: Contact) -> bool:
        # Averages over the second before and the second after: jitter cancels out in them.
        since = track.t - contact.t
        before, after = (since >= -1) & (since <= 0), (since >= 0) & (since <= 1)
        sizes = np.nanmean(trunk[before]), np.nanmean(trunk[after])
        moved = np.linalg.norm(np.nanmean(hips[after], axis=0) - np.nanmean(hips[before], axis=0))
        return max(sizes) >= 1.03 * min(sizes) or moved >= 0.15 * min(sizes)

    return [contact for contact in contacts if travels(contact)]


def detect_events(track: Track, body: BodyFrame) -> GaitEvents:
    """Find contacts (peaks) and toe-offs (troughs) in the flat track and axes of goata.flat.

    Side and diagonal frames read how far each ankle is ahead of mid-hip; front and back
    frames read how much lower in the picture it is than the other ankle. A contact counts
    only while the walker travels: the jitter of a person standing still looks like steps.
    """
    events = GaitEvents([], [])
    if len(track) < 3:
        return events

    distance = max(1, _frames(0.6, track.fps))
    ahead, across = body.forward[:, 0], body.left[:, 0]
    for foot, ankle, other in (("left", LEFT_ANKLE, RIGHT_ANKLE), ("right", RIGHT_ANKLE, LEFT_ANKLE)):
        x, y = track.world[:, ankle, 0], track.world[:, ankle, 1]
        for signal, prominence in (
            (np.where(ahead != 0, x * ahead, np.nan), 0.15),
            (np.where(across != 0, (y - track.world[:, other, 1]) * across, np.nan), 0.03),
        ):
            for values, output in ((signal, events.contacts), (-signal, events.toe_offs)):
                for frame in _event_frames(values, distance, prominence):
                    output.append(Contact(int(frame), foot, float(track.t[frame])))

    events.contacts = _travelling(track, events.contacts)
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
