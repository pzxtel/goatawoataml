from dataclasses import replace

import numpy as np
import pytest

from goata import track as lm
from goata.laws import LAWS, law_label, law_score, overall_label, rule_labels, score_walk
from goata.track import Track
from tests.synth import synth_walk


def test_law_score_both_directions():
    feet = next(law for law in LAWS if law.name == "straight_feet")
    assert [law_score(feet, m) for m in (0, 7, 13.5, 20, 30)] == [100, 100, 50, 0, 0]
    back = next(law for law in LAWS if law.name == "back_chain")
    assert [law_score(back, m) for m in (-6, -2.5, 0, 2.5, 6)] == [0, 50, 100, 50, 0]


@pytest.mark.parametrize(
    ("yaw", "seen", "hidden", "reason"),
    [
        (0, "straight_feet", "back_chain", "no side/diagonal view"),
        (90, "back_chain", "straight_feet", "no front/back/diagonal view"),
    ],
)
def test_view_gates_laws(yaw, seen, hidden, reason):
    scores = score_walk(synth_walk(yaw_deg=yaw))
    assert scores.laws[seen].score is not None
    assert scores.laws[hidden].reason == reason
    assert scores.laws[hidden].measurement is None
    assert scores.laws[hidden].score is None


def test_turn_scores_front_and_side_using_only_allowed_samples():
    track = synth_walk(n_steps=16, yaw_deg=0, turn_to_yaw=90, step_width=0.08, knee_forward=0.06)
    baseline = score_walk(track)
    # Widen the stance late in the pure side segment. The front-only
    # narrow-base measurement should still see the original 0.08 m.
    side = track.t >= 6
    track.world[side, lm.LEFT_ANKLE, 2] += 0.3
    track.world[side, lm.RIGHT_ANKLE, 2] -= 0.3
    # Lean forward in the pure front segment only. Back chain should still
    # see the stacked trunk through the side and diagonal segment.
    track.world[track.t < 3, lm.LEFT_SHOULDER, 2] -= 0.1
    track.world[track.t < 3, lm.RIGHT_SHOULDER, 2] -= 0.1
    scores = score_walk(track)
    assert scores.views_seen == ["front", "side", "diagonal"]
    assert scores.laws["straight_feet"].score is not None
    assert scores.laws["back_chain"].measurement == pytest.approx(0, abs=0.001)
    assert scores.laws["narrow_base"].measurement == baseline.laws["narrow_base"].measurement
    assert scores.laws["narrow_base"].score == 100


def test_view_gate_precedes_step_gate_and_step_gate_precedes_visibility():
    track = synth_walk(n_steps=3)
    track.world[:, [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]] = np.nan
    scores = score_walk(track)
    assert scores.n_contacts == 3
    assert scores.laws["heel_away"].reason == "no side/diagonal view"
    assert scores.laws["straight_feet"].reason == "not enough steps"
    assert scores.laws["level_columns"].reason == "not enough steps"


def test_step_laws_need_two_contacts_per_foot_in_allowed_views():
    track = synth_walk(n_steps=12, turn_to_yaw=90)
    # Remove two right contacts, leaving four front contacts split 3 left/1 right.
    track.world[:70, lm.RIGHT_ANKLE] = np.nan
    scores = score_walk(track)
    assert scores.n_contacts == 10
    for name in ("straight_feet", "narrow_base", "knee_vs_foot", "knee_bow", "ankle_collapse"):
        assert scores.laws[name].reason == "not enough steps"
    assert scores.laws["heel_away"].score is not None


@pytest.mark.parametrize(
    ("duration", "view_seen", "frame_scored"),
    [(0.499, False, False), (0.5, True, False), (0.999, True, False), (1.0, True, True)],
)
def test_time_gates_use_actual_variable_frame_intervals(duration, view_seen, frame_scored):
    track = synth_walk(n_steps=4).slice(15, 76)
    # Retain enough samples for gait detection while changing the elapsed
    # time. The median interval alone cannot recover any of these durations.
    steps = np.r_[np.tile([1.0, 6.0], 29), 6.0, 6.0]
    track.t[:] = np.r_[0.0, steps.cumsum()] * (duration / steps.sum()) + 8.0
    scores = score_walk(track)
    assert scores.n_contacts == 4
    assert scores.views_seen == (["front"] if view_seen else [])
    columns = scores.laws["level_columns"]
    assert columns.reason == (None if frame_scored else "not enough steps")
    assert (columns.score is not None) == frame_scored


@pytest.mark.parametrize("n_frames", [0, 1, 2])
def test_empty_and_short_tracks(n_frames):
    scores = score_walk(synth_walk().slice(0, n_frames))
    assert scores.n_contacts == 0
    assert scores.views_seen == []
    assert scores.overall is None
    assert scores.laws["straight_feet"].reason == (
        "not enough steps" if n_frames else "no front/back/diagonal view"
    )


def test_frame_law_duration_excludes_time_in_other_views():
    track = synth_walk(yaw_deg=0)
    side = synth_walk(yaw_deg=90)
    track.world[12:-12] = side.world[12:-12]
    scores = score_walk(track)
    assert scores.views_seen == ["front", "side"]
    assert scores.laws["level_columns"].reason == "not enough steps"
    assert scores.laws["back_chain"].score is not None


@pytest.mark.parametrize(("yaw", "foot_law"), [(0, "straight_feet"), (90, "heel_away")])
def test_feet_cut_off(yaw, foot_law):
    track = synth_walk(yaw_deg=yaw)
    track.world[:, [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]] = np.nan
    result = score_walk(track).laws[foot_law]
    assert result.reason == "feet not visible"
    assert result.measurement is None
    assert result.score is None


def test_body_visibility_and_experimental_score_cannot_supply_third_law():
    track = synth_walk()
    missing = [lm.LEFT_KNEE, lm.RIGHT_KNEE, lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER,
               lm.LEFT_EAR, lm.RIGHT_EAR]
    track.world[:, missing] = np.nan
    scores = score_walk(track)
    for name in ("knee_bow", "level_columns", "head_control"):
        assert scores.laws[name].reason == "body not visible"
        assert scores.laws[name].measurement is None
        assert scores.laws[name].score is None
    assert scores.laws["straight_feet"].score is not None
    assert scores.laws["narrow_base"].score is not None
    assert scores.laws["knee_vs_foot"].reason == "knee direction unclear"
    assert scores.laws["ankle_collapse"].score is not None
    assert scores.overall is None
    assert rule_labels(scores)["overall"] is None


def score(name, **walk):
    return score_walk(synth_walk(**walk)).laws[name].score


@pytest.mark.parametrize(("out", "expected"), [(10, 100), (0, 50), (-10, 0)])
def test_knee_vs_foot_score(out, expected):
    assert score("knee_vs_foot", knee_forward=0.06, knee_out_deg=out) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(("valgus", "expected"), [(-5, 100), (0, 50), (5, 0)])
def test_knee_bow_score(valgus, expected):  # the synthetic knee is about 0.2° off at 5°
    assert score("knee_bow", valgus_deg=valgus) == pytest.approx(expected, abs=3)


@pytest.mark.parametrize(("lean", "expected"), [(0, 100), (5, 100), (-3, 40), (11, 40)])
def test_back_chain_loses_points_both_ways(lean, expected):
    got = score("back_chain", yaw_deg=90, trunk_lean_deg=lean, knee_forward=0.06)
    assert got == pytest.approx(expected, abs=0.5)


def test_ankle_collapse_score_is_not_counted():
    scores = score_walk(synth_walk(ankle_collapse=0.05))
    assert scores.laws["ankle_collapse"].score == pytest.approx(50, abs=1)
    assert "ankle_collapse" not in scores.overall_laws


def test_overall_is_weighted():
    track = synth_walk()  # straight leg: knee_vs_foot can't tell, knee_bow 50
    track.world[:, [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.LEFT_EAR, lm.RIGHT_EAR]] = np.nan
    scores = score_walk(track)
    assert scores.laws["knee_vs_foot"].reason == "knee direction unclear"
    assert scores.overall_laws == ["straight_feet", "narrow_base", "knee_bow"]
    assert scores.overall == pytest.approx((2 * 100 + 1 * 100 + 1 * 50) / 4)


def test_two_laws_are_too_few_whatever_their_weights():
    track = synth_walk()
    track.world[:, [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.LEFT_EAR, lm.RIGHT_EAR,
                    lm.LEFT_KNEE, lm.RIGHT_KNEE]] = np.nan
    scores = score_walk(track)
    assert scores.overall_laws == ["straight_feet", "narrow_base"]
    assert scores.overall is None


def test_overall_excludes_experimental_and_covers_goata_extremes():
    good = score_walk(synth_walk(knee_forward=0.06, knee_out_deg=10, valgus_deg=-5, ankle_collapse=0.1))
    assert good.laws["ankle_collapse"].score == pytest.approx(0, abs=1)
    assert good.overall_laws == [
        "straight_feet", "narrow_base", "knee_vs_foot", "knee_bow", "level_columns", "head_control",
    ]
    assert good.overall >= 90
    weights = {law.name: law.weight for law in LAWS}
    assert good.overall == pytest.approx(np.average(
        [good.laws[name].score for name in good.overall_laws],
        weights=[weights[name] for name in good.overall_laws],
    ))
    bad = score_walk(synth_walk(toe_out_deg=25, step_width=0.30, valgus_deg=12,
                                shoulder_tilt_deg=9, head_bob=0.06))
    assert bad.overall <= 10
    assert rule_labels(bad) == {
        "laws": {
            "straight_feet": "woata", "narrow_base": "woata", "knee_vs_foot": "cant_tell",
            "knee_bow": "woata", "level_columns": "woata", "back_chain": "cant_tell",
            "heel_away": "cant_tell", "limb_cadence": "cant_tell", "head_control": "woata",
            "ankle_collapse": "goata",
        },
        "overall": "woata",
    }


def test_rule_label_cutoffs():
    assert [law_label(s) for s in (50, 49.9, None)] == ["goata", "woata", "cant_tell"]
    assert [overall_label(s) for s in (65, 64.9, 35, 35.1, None)] == [
        "goata", "borderline", "woata", "borderline", None,
    ]


def test_low_frame_rate_is_cant_tell():
    s = score_walk(synth_walk(n_steps=16, fps=14, turn_to_yaw=90))
    assert all(r.score is None and r.reason == "frame rate too low" for r in s.laws.values())
    assert s.overall is None


def test_fifteen_fps_passes_the_gate():
    s = score_walk(synth_walk(fps=15))
    assert all(r.reason != "frame rate too low" for r in s.laws.values())


def test_time_shifted_fifteen_fps_passes_the_gate():
    track = synth_walk(fps=15)
    track.t += 1000.1
    assert track.fps < 15  # timestamp roundoff only
    s = score_walk(track)
    assert all(r.reason != "frame rate too low" for r in s.laws.values())


def test_view_gate_precedes_frame_rate_gate():
    s = score_walk(synth_walk(fps=14, yaw_deg=90))
    assert s.laws["narrow_base"].reason == "no front/back view"


def test_float32_and_float64_tracks_score_identically():
    t64 = synth_walk(n_steps=16, turn_to_yaw=90)
    # Noise leaves no exact values for float32 arithmetic to get right by luck.
    world = t64.world + np.random.default_rng(0).normal(0, 1e-3, t64.world.shape)
    t32 = replace(t64, world=world.astype(np.float32), image=t64.image.astype(np.float32), visibility=t64.visibility.astype(np.float32))
    t32_as_64 = replace(t64, world=t32.world.astype(float), image=t32.image.astype(float), visibility=t32.visibility.astype(float))
    a, b = score_walk(t32), score_walk(t32_as_64)
    for name in a.laws:
        assert a.laws[name].measurement == b.laws[name].measurement
        assert a.laws[name].score == b.laws[name].score


def test_roundoff_stays_float32_for_float32_tracks():
    # Feet straight out and flat have no forward or up component to take an angle of.
    track = synth_walk(yaw_deg=65, toe_out_deg=90, contact_pitch_deg=0)
    track.world = track.world.astype(np.float32)
    assert score_walk(track).laws["heel_away"].reason == "feet not visible"
