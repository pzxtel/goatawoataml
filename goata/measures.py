"""Raw gait measurements in the walker's local frame."""

from dataclasses import dataclass

import numpy as np

from goata import track as lm
from goata.gait import BodyFrame, Contact, GaitEvents, stance_slices
from goata.track import UP, Track


@dataclass
class MeasureContext:
    track: Track
    body: BodyFrame
    events: GaitEvents
    frames: np.ndarray  # (F,) boolean mask of allowed views
    contacts: list[Contact]  # contacts in those views


@dataclass(frozen=True)
class _Foot:
    name: str
    outward: int  # sign along the left axis
    hip: int
    knee: int
    ankle: int
    heel: int
    toe: int


_FEET = (
    _Foot("left", 1, lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX),
    _Foot("right", -1, lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE, lm.RIGHT_HEEL, lm.RIGHT_FOOT_INDEX),
)


def _points(ctx: MeasureContext, frames: np.ndarray, *indices: int) -> tuple[np.ndarray, ...]:
    """Treat non-finite coordinates as missing without modifying the track."""
    points = np.array([ctx.track.world[frames, i] for i in indices], dtype=float)
    points[~np.isfinite(points)] = np.nan
    return tuple(points)


def _dot(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return np.sum(v * axis, axis=1)


def _roundoff(ctx: MeasureContext) -> float:
    # Landmarks carry float32 precision whatever the array dtype.
    # Metre-scale coordinates accumulate a few units of rounding error
    # through subtraction, axis smoothing and projection.
    return 8 * float(np.finfo(np.float32).eps)


def _angle(ctx: MeasureContext, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Signed degrees, leaving zero-length projections undefined."""
    defined = np.hypot(x, y) > _roundoff(ctx)
    return np.where(defined, np.degrees(np.arctan2(y, x)), np.nan)


def _enough(valid: np.ndarray) -> bool:
    """Require at least half the relevant samples, including an exact tie."""
    return valid.size > 0 and 2 * np.count_nonzero(valid) >= valid.size


def _mean(values: np.ndarray) -> float | None:
    valid = np.isfinite(values)
    return float(values[valid].mean()) if _enough(valid) else None


def _contacts(ctx: MeasureContext) -> list[Contact]:
    return [c for c in ctx.contacts if ctx.frames[c.frame]]


def _midstance(ctx: MeasureContext, foot: _Foot) -> np.ndarray:
    # Find the true stance before intersecting with the view mask. A turn
    # can invalidate the middle even when the contact itself was in view.
    events = GaitEvents(_contacts(ctx), ctx.events.toe_offs)
    mask = np.zeros(len(ctx.track), bool)
    for stance in stance_slices(events, foot.name, len(ctx.track), ctx.track.fps):
        # Trim equal whole thirds, keeping any remainder in the centre.
        trim = (stance.stop - stance.start) // 3
        mask[stance.start + trim : stance.stop - trim] = True
    return np.flatnonzero(mask & ctx.frames)


def toe_out_deg(ctx: MeasureContext) -> float | None:
    means = []
    for foot in _FEET:
        frames = _midstance(ctx, foot)
        heel, toe = _points(ctx, frames, foot.heel, foot.toe)
        # The horizontal axes already discard the vertical component.
        out = foot.outward * _dot(toe - heel, ctx.body.left[frames])
        mean = _mean(_angle(ctx, out, _dot(toe - heel, ctx.body.forward[frames])))
        if mean is None:
            return None
        means.append(mean)
    return sum(means) / 2


def step_width_ratio(ctx: MeasureContext) -> float | None:
    frames = np.array([c.frame for c in _contacts(ctx)], dtype=int)
    left, right, hip_l, hip_r = _points(
        ctx, frames, lm.LEFT_ANKLE, lm.RIGHT_ANKLE, lm.LEFT_HIP, lm.RIGHT_HIP
    )
    width = np.abs(_dot(left - right, ctx.body.left[frames]))
    hips = np.linalg.norm(hip_l - hip_r, axis=1)
    valid = np.isfinite(width) & np.isfinite(hips) & (hips > _roundoff(ctx))
    if not _enough(valid):
        return None
    return float(width[valid].mean() / hips[valid].mean())


def knee_valgus_deg(ctx: MeasureContext) -> float | None:
    angles = []
    for foot in _FEET:
        loading = np.zeros(len(ctx.track), bool)
        for contact in _contacts(ctx):
            if contact.foot == foot.name:
                # Keep the end exclusive even when adding the time origin
                # rounds the cutoff and its matching frame in opposite directions.
                cutoff = contact.t + 0.15
                tolerance = 4 * np.spacing(max(1.0, abs(cutoff)))
                stop = np.searchsorted(ctx.track.t, cutoff - tolerance)
                loading[contact.frame:stop] = True
        frames = loading & ctx.frames
        hip, knee, ankle = _points(ctx, frames, foot.hip, foot.knee, foot.ankle)
        # Signed angle from hip-ankle to hip-knee in (down, medial) axes.
        medial = -foot.outward * ctx.body.left[frames]
        ax, ay = (ankle - hip) @ -UP, _dot(ankle - hip, medial)
        kx, ky = (knee - hip) @ -UP, _dot(knee - hip, medial)
        angles.append(_angle(ctx, ax * ky - ay * kx, ax * kx + ay * ky))
    return _mean(np.concatenate(angles))


def column_tilt_deg(ctx: MeasureContext) -> float | None:
    sl, sr, hl, hr = _points(
        ctx, ctx.frames, lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.LEFT_HIP, lm.RIGHT_HIP
    )

    def roll(line: np.ndarray) -> np.ndarray:
        return _angle(ctx, np.abs(line @ UP), np.abs(_dot(line, ctx.body.left[ctx.frames])))

    shoulders, hips = roll(sl - sr), roll(hl - hr)
    valid = np.isfinite(shoulders) & np.isfinite(hips)
    if not _enough(valid):
        return None
    return float(max(shoulders[valid].mean(), hips[valid].mean()))


def trunk_lean_deg(ctx: MeasureContext) -> float | None:
    sl, sr, hl, hr = _points(
        ctx, ctx.frames, lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.LEFT_HIP, lm.RIGHT_HIP
    )
    trunk = (sl + sr - hl - hr) / 2
    return _mean(_angle(ctx, _dot(trunk, ctx.body.forward[ctx.frames]), trunk @ UP))


def contact_pitch_deg(ctx: MeasureContext) -> float | None:
    angles = []
    for foot in _FEET:
        frames = np.array([c.frame for c in _contacts(ctx) if c.foot == foot.name], dtype=int)
        heel, toe = _points(ctx, frames, foot.heel, foot.toe)
        angles.append(_angle(ctx, (toe - heel) @ UP, _dot(toe - heel, ctx.body.forward[frames])))
    return _mean(np.concatenate(angles))


def limb_sync_corr(ctx: MeasureContext) -> float | None:
    points = _points(
        ctx, ctx.frames, lm.LEFT_WRIST, lm.RIGHT_ANKLE, lm.RIGHT_WRIST, lm.LEFT_ANKLE
    )
    signals = np.array([_dot(p, ctx.body.forward[ctx.frames]) for p in points])
    valid = np.isfinite(signals).all(axis=0)
    if not _enough(valid):
        return None
    signals = signals[:, valid]
    if np.any(np.ptp(signals, axis=1) <= _roundoff(ctx)):
        return None  # Pearson r is undefined for a constant signal.
    lw, ra, rw, la = signals
    return float((np.corrcoef(lw, ra)[0, 1] + np.corrcoef(rw, la)[0, 1]) / 2)


def head_wobble_ratio(ctx: MeasureContext) -> float | None:
    el, er, al, ar = _points(
        ctx, ctx.frames, lm.LEFT_EAR, lm.RIGHT_EAR, lm.LEFT_ANKLE, lm.RIGHT_ANKLE
    )
    head = (el + er) / 2
    up, lateral = head @ UP, _dot(head, ctx.body.left[ctx.frames])
    height = np.linalg.norm(head - (al + ar) / 2, axis=1)
    valid = np.isfinite(up) & np.isfinite(lateral) & np.isfinite(height) & (height > _roundoff(ctx))
    if not _enough(valid):
        return None
    wobble = np.sqrt(up[valid].var() + lateral[valid].var())
    return float(wobble / height[valid].mean())


def ankle_drop_ratio(ctx: MeasureContext) -> float | None:
    means = []
    for foot in _FEET:
        frames = _midstance(ctx, foot)
        heel, toe, ankle = _points(ctx, frames, foot.heel, foot.toe, foot.ankle)
        offset = ankle - (heel + toe) / 2
        medial = -foot.outward * _dot(offset, ctx.body.left[frames])
        length = np.linalg.norm(toe - heel, axis=1)
        mean = _mean(medial / np.where(length > _roundoff(ctx), length, np.nan))
        if mean is None:
            return None
        means.append(mean)
    return sum(means) / 2
