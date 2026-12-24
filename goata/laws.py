"""Stage 1 GOATA laws, scoring thresholds and rule labels."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from goata import measures
from goata.flat import flatten
from goata.gait import body_frame, detect_events
from goata.track import Track
from goata.views import VIEWS, classify_views

RULES_VERSION = "4"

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
    missing_reason: str = "body not visible"
    weight: float = 1.0
    two_sided: bool = False  # score the measurement's size, whichever its sign
    flat: bool = False  # measured from the flat picture, not the 3D points


LAWS: tuple[Law, ...] = (
    Law("straight_feet", "Straight feet", measures.toe_out_deg, 7, 20,
        ("front",), True, False, "deg",
        "Starting guess: 7° allows modest natural toe-out and 20° marks pronounced toe-out.",
        missing_reason="feet not visible", weight=2),
    Law("narrow_base", "Narrow base", measures.step_width_ratio, 0.5, 1.2,
        ("front", "back"), True, False, "ratio",
        "Starting guess: half a hip width approximates a fist and 1.2 hip widths marks a wide stance.",
        missing_reason="feet not visible", flat=True),
    Law("knee_vs_foot", "Knee vs foot (exp)", measures.knee_vs_foot_deg, 10, -10,
        ("front",), True, True, "deg",
        "Starting guess: 10° outside the foot is under half the 22.5° bow one GOATA video gives, "
        "because the reading is rough and walking loads less than running.",
        missing_reason="knee direction unclear", weight=0.5),
    Law("knee_bow", "Knee bow", measures.knee_valgus_deg, -5, 5,
        ("front", "back"), True, False, "deg",
        "Starting guess: 5° bowed out scores full and 5° caved in scores zero, "
        "so a straight leg gets half; healthy adults vary by about 3°.",
        flat=True),
    Law("level_columns", "Level columns", measures.column_tilt_deg, 3, 8,
        ("front", "back"), False, False, "deg",
        "Starting guess: 3° allows a small tilt and 8° marks a clear departure from level."),
    Law("back_chain", "Back chain / stack", measures.stack_departure_deg, 0, 5,
        ("side",), True, False, "deg",
        "Starting guess: trunk 0° to 8° and thigh -2° to 10° count as stacked, set from coaching cues "
        "and normal walking studies, and 5° outside either range scores zero.",
        weight=2, two_sided=True, flat=True),
    Law("heel_away", "Heel away", measures.contact_pitch_deg, 5, 20,
        ("side",), True, False, "deg",
        "Starting guess: 5° is close to flat at contact and 20° marks a steep heel strike.",
        missing_reason="feet not visible", flat=True),
    Law("limb_cadence", "Limb cadence", measures.limb_sync_corr, 0.6, 0.0,
        ("side", "diagonal"), False, False, "correlation",
        "Starting guess: 0.6 indicates substantial opposite-limb synchrony and 0 indicates no correlation.",
        weight=0.5),
    Law("head_control", "Head control (exp)", measures.head_wobble_ratio, 0.01, 0.03,
        ("side",), False, True, "ratio",
        "Starting guess: 1% of body height allows small wobble and 3% marks conspicuous motion."),
    Law("ankle_collapse", "Ankle collapse (exp)", measures.ankle_collapse_ratio, 0.0, 0.10,
        ("front",), True, True, "ratio",
        "Starting guess: no inward movement under load is ideal and 10% of foot length, "
        "2.5 cm on a 25 cm foot, marks a collapse.",
        missing_reason="feet not visible"),
)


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
    if law.two_sided:
        m = abs(m)
    fraction = (m - law.woata_at) / (law.goata_at - law.woata_at)
    return 100.0 * min(max(fraction, 0.0), 1.0)


def score_walk(track: Track) -> WalkScores:
    # Score in float64 so the caller's array dtype cannot change the result.
    track = replace(
        track, world=track.world.astype(np.float64), image=track.image.astype(np.float64),
        visibility=track.visibility.astype(np.float64),
    )
    body = body_frame(track)
    views = classify_views(body)
    flat_track, flat_body = flatten(track, body, views)
    events = detect_events(flat_track, flat_body)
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
        if not 0 < track.aspect < np.inf:
            reason = "picture shape not saved"
        elif not frames.any():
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
                points, axes = (flat_track, flat_body) if law.flat else (track, body)
                ctx = measures.MeasureContext(points, axes, events, frames, contacts)
                measurement = law.measure(ctx)
                if measurement is None:
                    reason = law.missing_reason
                else:
                    reason = None
                    score = law_score(law, measurement)
                    if not law.experimental:
                        overall_scores[law.name] = score
        laws[law.name] = LawResult(law.name, measurement, score, reason)

    overall = None
    if len(overall_scores) >= MIN_OVERALL_LAWS:
        weights = {law.name: law.weight for law in LAWS}
        total = sum(weights[name] * score for name, score in overall_scores.items())
        overall = total / sum(weights[name] for name in overall_scores)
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
