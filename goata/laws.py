"""Stage 1 GOATA laws, scoring thresholds and rule labels."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean

import numpy as np

from goata import measures
from goata.gait import body_frame, detect_events
from goata.track import Track
from goata.views import VIEWS, classify_views

RULES_VERSION = "2"

MIN_FPS = 15
MIN_CONTACTS = 4
MIN_CONTACTS_PER_FOOT = 2
MIN_FRAME_LAW_SECONDS = 1.0
MIN_VIEW_SECONDS = 0.5
MIN_OVERALL_LAWS = 3
LAW_GOATA_SCORE = 50
OVERALL_GOATA_SCORE = 65
OVERALL_WOATA_SCORE = 35


@dataclass(frozen=True)
class Law:
    name: str
    label: str
    measure: Callable[[measures.MeasureContext], float | None]
    goata_at: float
    woata_at: float
    views: tuple[str, ...]
    step_based: bool
    experimental: bool
    unit: str
    why: str


LAWS: tuple[Law, ...] = (
    Law("straight_feet", "Straight feet", measures.toe_out_deg, 7, 20,
        ("front", "back", "diagonal"), True, False, "deg",
        "Starting guess: 7° allows modest natural toe-out and 20° marks pronounced toe-out."),
    Law("narrow_base", "Narrow base", measures.step_width_ratio, 0.5, 1.2,
        ("front", "back"), True, False, "ratio",
        "Starting guess: half a hip width approximates a fist and 1.2 hip widths marks a wide stance."),
    Law("knee_tracking", "Knee tracking", measures.knee_valgus_deg, 0, 10,
        ("front", "back"), True, False, "deg",
        "Starting guess: 0° is aligned and 10° marks pronounced inward displacement."),
    Law("level_columns", "Level columns", measures.column_tilt_deg, 3, 8,
        ("front", "back"), False, False, "deg",
        "Starting guess: 3° allows a small tilt and 8° marks a clear departure from level."),
    # shortcut: monotonic, so it doesn't penalise stooping; add an upper band once trusted labels show stooped walks
    Law("tail_back", "Tail back", measures.trunk_lean_deg, 5, -3,
        ("side", "diagonal"), False, False, "deg",
        "Starting guess: 5° is a slight forward lean and -3° marks a backward lean."),
    Law("heel_away", "Heel away", measures.contact_pitch_deg, 5, 20,
        ("side", "diagonal"), True, False, "deg",
        "Starting guess: 5° is close to flat at contact and 20° marks a steep heel strike."),
    Law("limb_cadence", "Limb cadence", measures.limb_sync_corr, 0.6, 0.0,
        ("side", "diagonal"), False, False, "correlation",
        "Starting guess: 0.6 indicates substantial opposite-limb synchrony and 0 indicates no correlation."),
    Law("head_control", "Head control", measures.head_wobble_ratio, 0.01, 0.03,
        VIEWS, False, False, "ratio",
        "Starting guess: 1% of body height allows small wobble and 3% marks conspicuous motion."),
    Law("iabh", "IABH (experimental)", measures.ankle_drop_ratio, 0.0, 0.15,
        ("front", "back"), True, True, "ratio",
        "Starting guess: 0 is aligned and 15% of foot length marks a substantial inward offset."),
)

_FOOT_LAWS = frozenset({"straight_feet", "narrow_base", "heel_away", "iabh"})


@dataclass
class LawResult:
    name: str
    measurement: float | None
    score: float | None
    reason: str | None


@dataclass
class WalkScores:
    laws: dict[str, LawResult]
    overall: float | None
    overall_laws: list[str]
    n_contacts: int
    views_seen: list[str]


def law_score(law: Law, m: float) -> float:
    fraction = (m - law.woata_at) / (law.goata_at - law.woata_at)
    return 100.0 * min(max(fraction, 0.0), 1.0)


def score_walk(track: Track) -> WalkScores:
    # Score in float64 so the caller's array dtype cannot change the result.
    track = Track(
        track.t, track.world.astype(np.float64), track.image.astype(np.float64),
        track.visibility.astype(np.float64),
    )
    body = body_frame(track)
    events = detect_events(track, body)
    views = classify_views(body)
    n_contacts = len(events.contacts)

    # Each frame represents the interval until the next timestamp. The
    # final sample has no observed interval and adds no duration.
    durations = np.diff(track.t)
    # Inclusive cutoffs allow roundoff from subtracting shifted timestamps.
    time_scale = max(1.0, abs(float(track.t[0])), abs(float(track.t[-1]))) if len(track) else 1.0
    tolerance = 4 * np.spacing(time_scale)
    views_seen = [
        view for view in VIEWS
        if durations[views[:-1] == view].sum() >= MIN_VIEW_SECONDS - tolerance
    ]

    laws = {}
    overall_scores = {}
    for law in LAWS:
        frames = np.isin(views, law.views)
        measurement = None
        score = None
        if not frames.any():
            reason = "no " + "/".join(law.views) + " view"
        elif round(track.fps, 9) < MIN_FPS:  # rounded as in gait._frames; NaN passes
            reason = "frame rate too low"
        elif n_contacts < MIN_CONTACTS:
            reason = "not enough steps"
        else:
            contacts = [contact for contact in events.contacts if frames[contact.frame]]
            if law.step_based:
                counts = Counter(contact.foot for contact in contacts)
                enough = min(counts["left"], counts["right"]) >= MIN_CONTACTS_PER_FOOT
            else:
                enough = durations[frames[:-1]].sum() >= MIN_FRAME_LAW_SECONDS - tolerance
            if not enough:
                reason = "not enough steps"
            else:
                ctx = measures.MeasureContext(track, body, events, frames, contacts)
                measurement = law.measure(ctx)
                if measurement is None:
                    reason = "feet not visible" if law.name in _FOOT_LAWS else "body not visible"
                else:
                    reason = None
                    score = law_score(law, measurement)
                    if not law.experimental:
                        overall_scores[law.name] = score
        laws[law.name] = LawResult(law.name, measurement, score, reason)

    overall = mean(overall_scores.values()) if len(overall_scores) >= MIN_OVERALL_LAWS else None
    return WalkScores(laws, overall, list(overall_scores), n_contacts, views_seen)


def law_label(score: float | None) -> str:
    if score is None:
        return "cant_tell"
    return "goata" if score >= LAW_GOATA_SCORE else "woata"


def overall_label(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= OVERALL_GOATA_SCORE:
        return "goata"
    if score <= OVERALL_WOATA_SCORE:
        return "woata"
    return "borderline"


def rule_labels(s: WalkScores) -> dict:
    return {
        "laws": {name: law_label(result.score) for name, result in s.laws.items()},
        "overall": overall_label(s.overall),
    }
