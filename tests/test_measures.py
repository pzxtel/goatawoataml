from dataclasses import replace

import numpy as np
import pytest

from goata import track as lm
from goata.measures import (
    ankle_collapse_ratio, column_tilt_deg, contact_pitch_deg,
    head_wobble_ratio, knee_valgus_deg, knee_vs_foot_deg, limb_sync_corr,
    stack_departure_deg, step_width_ratio, toe_out_deg,
)
from goata.views import classify_views
from tests.synth import ctx_for, synth_walk

# These need two steps per foot, so one step per foot is not enough for them.
TWO_STEPS = (knee_vs_foot_deg, ankle_collapse_ratio)
ONE_STEP = (
    toe_out_deg, step_width_ratio, knee_valgus_deg, contact_pitch_deg, stack_departure_deg,
)
STEP = ONE_STEP + TWO_STEPS
FRAME = (column_tilt_deg, limb_sync_corr, head_wobble_ratio)


@pytest.mark.parametrize("yaw", [0, 45])
def test_toe_out(yaw):
    assert toe_out_deg(ctx_for(synth_walk(yaw_deg=yaw, toe_out_deg=20))) == pytest.approx(20, abs=2)
    assert toe_out_deg(ctx_for(synth_walk(yaw_deg=yaw))) == pytest.approx(0, abs=2)


def test_step_width():
    assert step_width_ratio(ctx_for(synth_walk(step_width=0.10))) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("valgus", [10, 0, -8])
def test_signed_valgus(valgus):
    assert knee_valgus_deg(ctx_for(synth_walk(valgus_deg=valgus))) == pytest.approx(valgus, abs=2)


def test_tilt():
    assert column_tilt_deg(ctx_for(synth_walk(shoulder_tilt_deg=6))) == pytest.approx(6, abs=1)


def test_pitch():
    assert contact_pitch_deg(ctx_for(synth_walk(contact_pitch_deg=20))) == pytest.approx(20, abs=3)


def test_sync():
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=True))) >= 0.8
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=False))) <= -0.5


def test_head():
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.0))) < 0.005
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.05))) > 0.02


def test_missing_feet_gives_none():
    tr = synth_walk()
    tr.world[:, [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]] = np.nan
    assert toe_out_deg(ctx_for(tr)) is None


@pytest.mark.parametrize("measure", STEP + FRAME)
def test_no_supported_samples(measure):
    assert measure(ctx_for(synth_walk().slice(0, 0))) is None
    ctx = ctx_for(synth_walk(knee_forward=0.06))
    ctx.frames[:] = False
    assert measure(ctx) is None
    ctx.frames[:] = True
    ctx.track.world[:] = np.nan
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", ONE_STEP)
def test_only_selected_contacts_contribute(measure):
    ctx = ctx_for(synth_walk(knee_forward=0.06))
    ctx.contacts = ctx.contacts[:2]
    ctx.track.world[53:] = np.nan
    assert np.isfinite(measure(ctx))
    ctx.contacts.clear()
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", TWO_STEPS)
def test_only_selected_contacts_contribute_with_two_steps_per_foot(measure):
    ctx = ctx_for(synth_walk(knee_forward=0.06))
    ctx.contacts = ctx.contacts[:4]
    ctx.track.world[77:] = np.nan  # The fourth step's loading ends 0.30 s after frame 68.
    assert np.isfinite(measure(ctx))
    ctx.contacts.pop()
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", FRAME)
def test_visibility_is_checked_on_allowed_frames_only(measure):
    ctx = ctx_for(synth_walk())
    ctx.frames[:] = False
    ctx.frames[30:60] = True
    ctx.track.world[30:45] = np.nan
    assert np.isfinite(measure(ctx))  # Exactly half visible is enough.
    ctx.track.world[45] = np.nan
    assert measure(ctx) is None


def test_missing_toe_off_checks_visibility_inside_capped_stance():
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:2]
    ctx.events.toe_offs.clear()
    # The middle thirds at 30 fps are [29, 35) and [44, 50).
    ctx.track.world[29:32, lm.LEFT_HEEL] = np.nan
    ctx.track.world[44:47, lm.RIGHT_HEEL] = np.nan
    assert np.isfinite(toe_out_deg(ctx))
    ctx.track.world[32, lm.LEFT_HEEL] = np.nan
    ctx.track.world[47, lm.RIGHT_HEEL] = np.nan
    assert toe_out_deg(ctx) is None


def test_midstance_needs_both_feet_even_with_unequal_counts():
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:3]
    ctx.track.world[:, lm.RIGHT_FOOT_INDEX] = np.nan
    assert toe_out_deg(ctx) is None


def test_midstance_weights_feet_equally_and_uses_medial_sign():
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:3]
    world = ctx.track.world
    world[:, lm.RIGHT_FOOT_INDEX] = world[:, lm.RIGHT_HEEL] + [-0.1, 0, -np.sqrt(0.03)]
    assert toe_out_deg(ctx) == pytest.approx(15)


def test_turn_excludes_out_of_view_samples_inside_windows():
    ctx = ctx_for(synth_walk(turn_to_yaw=90))
    ctx.contacts = ctx.contacts[2:4]
    ctx.frames = classify_views(ctx.body) == "front"
    # The last contact at 68 is frontal, but its midstance is diagonal.
    assert ctx.frames[68] and not ctx.frames[72]
    assert toe_out_deg(ctx) is None
    ctx.track.world[72, lm.RIGHT_KNEE, 0] += 1
    assert knee_valgus_deg(ctx) == pytest.approx(0, abs=1)


def test_loading_uses_elapsed_time_instead_of_nominal_fps():
    tr = synth_walk()
    tr.t[25:] += 0.1
    ctx = ctx_for(tr)
    ctx.contacts = ctx.contacts[:1]
    # 0.30 s now ends at frame 29; nine nominal frames would reach 32.
    tr.world[23:26, lm.LEFT_KNEE] = np.nan
    tr.world[29:, lm.LEFT_KNEE] = np.nan
    assert knee_valgus_deg(ctx) == pytest.approx(0, abs=1)
    tr.world[26, lm.LEFT_KNEE] = np.nan
    assert knee_valgus_deg(ctx) is None


@pytest.mark.parametrize("measure", [knee_valgus_deg, knee_vs_foot_deg])
@pytest.mark.parametrize("offset", [0.0, 0.607])
def test_loading_excludes_exact_300_ms_boundary_at_any_time_origin(offset, measure):
    tr = synth_walk(n_steps=16, fps=60, knee_forward=0.06)
    tr.t += offset
    ctx = ctx_for(tr)
    for contact in ctx.contacts:
        # At 60 fps the 18th following frame is exactly at the cutoff.
        knee = lm.LEFT_KNEE if contact.foot == "left" else lm.RIGHT_KNEE
        tr.world[contact.frame + 18, knee, 0] = 0
    assert measure(ctx) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("measure", [contact_pitch_deg, step_width_ratio])
def test_visibility_at_contacts_only(measure):
    ctx = ctx_for(synth_walk())
    ctx.track.world[[23, 38, 53, 68]] = np.nan
    assert np.isfinite(measure(ctx))
    ctx.track.world[83] = np.nan
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", STEP + FRAME)
def test_collapsed_geometry_has_no_measurement(measure):
    ctx = ctx_for(synth_walk(knee_forward=0.06))
    ctx.track.world[:] = 0
    assert measure(ctx) is None


def test_vertical_foot_has_no_toe_out():
    ctx = ctx_for(synth_walk())
    world = ctx.track.world
    world[:, lm.LEFT_FOOT_INDEX] = world[:, lm.LEFT_HEEL] + lm.UP
    assert toe_out_deg(ctx) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lateral_foot_has_no_sagittal_pitch_despite_roundoff(dtype):
    tr = synth_walk(yaw_deg=60, toe_out_deg=90, contact_pitch_deg=0)
    tr.world = tr.world.astype(dtype)
    assert contact_pitch_deg(ctx_for(tr)) is None


@pytest.mark.parametrize("yaw", [0, 60])
def test_stationary_wrist_has_no_correlation_despite_roundoff(yaw):
    ctx = ctx_for(synth_walk(yaw_deg=yaw))
    world = ctx.track.world
    world[:, lm.LEFT_WRIST] = world[0, lm.LEFT_WRIST]
    assert limb_sync_corr(ctx) is None


def bent(out, **kwargs):
    return ctx_for(synth_walk(knee_forward=0.06, knee_out_deg=out, **kwargs))


KNEE = {"left": lm.LEFT_KNEE, "right": lm.RIGHT_KNEE}


def since(ctx, contact, start, stop):
    """Frames from start to stop seconds after a contact, end exclusive."""
    elapsed = ctx.track.t - contact.t
    return np.flatnonzero((elapsed >= start - 1e-9) & (elapsed < stop - 1e-9))


def passing_frames(ctx, ankle):
    """Frames where the body has just passed over this ankle."""
    world = ctx.track.world
    mid = (world[:, lm.LEFT_HIP] + world[:, lm.RIGHT_HIP]) / 2
    ahead = np.sum((world[:, ankle] - mid) * ctx.body.forward, axis=1)
    return np.flatnonzero((ahead[:-1] > 1e-6) & (ahead[1:] <= 1e-6)) + 1


@pytest.mark.parametrize("out", [10, 5, 0, -10])
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_knee_vs_foot(out, fps):
    assert knee_vs_foot_deg(bent(out, fps=fps)) == pytest.approx(out, abs=1e-6)


def test_knee_vs_foot_is_relative_to_the_foot():
    assert knee_vs_foot_deg(bent(0, toe_out_deg=20)) == pytest.approx(-20, abs=1e-6)


@pytest.mark.parametrize("walk", [
    {}, {"knee_forward": 0.02}, {"knee_forward": -0.06}, {"valgus_deg": 8},
])
def test_knee_direction_needs_a_forward_bend(walk):
    assert knee_vs_foot_deg(ctx_for(synth_walk(**walk))) is None


def test_knee_that_turns_in_after_loading_changes_nothing():
    ctx = bent(10)
    expected = knee_vs_foot_deg(ctx)
    for contact in ctx.contacts:
        frames = since(ctx, contact, 0.30, 0.50)
        inward = -0.08 if contact.foot == "left" else 0.08  # The left axis is +x.
        ctx.track.world[frames, KNEE[contact.foot], 0] += inward
    assert knee_vs_foot_deg(ctx) == pytest.approx(expected, abs=1e-9)


def test_knee_vs_foot_needs_both_feet():
    ctx = bent(5)
    ctx.track.world[:, lm.LEFT_KNEE] = np.nan
    assert knee_vs_foot_deg(ctx) is None

    ctx = bent(5)
    first = next(c for c in ctx.contacts if c.foot == "left")
    hidden = np.ones(len(ctx.track), bool)
    hidden[since(ctx, first, 0, 0.30)] = False
    ctx.track.world[hidden, lm.LEFT_KNEE] = np.nan
    assert knee_vs_foot_deg(ctx) is None


@pytest.mark.parametrize(("readable", "result"), [(1, None), (2, 5)])
def test_knee_step_needs_two_readable_frames(readable, result):
    ctx = bent(5)
    for contact in ctx.contacts:
        if contact.foot == "left":
            ctx.track.world[since(ctx, contact, 0, 0.30)[readable:], lm.LEFT_KNEE] = np.nan
    value = knee_vs_foot_deg(ctx)
    assert value is None if result is None else value == pytest.approx(result, abs=1e-6)


def test_loading_ends_at_the_same_foots_toe_off():
    ctx = bent(5)
    contact = ctx.contacts[0]
    lift = replace(contact, frame=contact.frame + 3, t=ctx.track.t[contact.frame + 3])
    laws = (knee_vs_foot_deg, knee_valgus_deg)
    expected = [law(ctx) for law in laws]
    ctx.track.world[since(ctx, contact, 0.10, 0.30), KNEE[contact.foot], 0] += 0.1
    assert all(abs(law(ctx) - value) > 0.1 for law, value in zip(laws, expected))
    ctx.events.toe_offs.append(lift)
    ctx.events.toe_offs.sort(key=lambda event: event.frame)
    assert [law(ctx) for law in laws] == pytest.approx(expected, abs=1e-6)


# The thighs outside their range get 0.2: the fitted line cuts a little off the thigh angle's curve.
@pytest.mark.parametrize("fps", [15, 18, 24, 30, 60])
@pytest.mark.parametrize(("lean", "knee", "expected", "within"), [
    (0, 0.06, 0, 0.02), (5, 0.06, 0, 0.02), (8, 0.06, 0, 0.02), (-3, 0.06, -3, 0.02),
    (11, 0.06, 3, 0.02), (5, 0.0, 0, 0.02), (5, 0.12, 5.0, 0.2), (5, -0.05, -4.2, 0.2),
])
def test_stack(lean, knee, expected, within, fps):
    ctx = ctx_for(synth_walk(yaw_deg=90, trunk_lean_deg=lean, knee_forward=knee, fps=fps))
    assert stack_departure_deg(ctx) == pytest.approx(expected, abs=within)


@pytest.mark.parametrize("side", [-1, 0])
def test_stack_needs_two_readable_frames_to_fit_a_line(side):
    """At 15 fps only the two frames around the passing moment are used."""
    ctx = ctx_for(synth_walk(yaw_deg=90, knee_forward=0.06, fps=15))
    for ankle, knee in ((lm.LEFT_ANKLE, lm.LEFT_KNEE), (lm.RIGHT_ANKLE, lm.RIGHT_KNEE)):
        ctx.track.world[passing_frames(ctx, ankle) + side, knee] = np.nan
    assert stack_departure_deg(ctx) is None


def test_stack_keeps_opposite_faults():
    ctx = ctx_for(synth_walk(yaw_deg=90, trunk_lean_deg=-3, knee_forward=0.06))
    stooped = synth_walk(yaw_deg=90, trunk_lean_deg=11, knee_forward=0.06)
    # Between the fourth and fifth passing moments, clear of the frames either one reads.
    half = ctx.contacts[4].frame
    ctx.track.world[half:] = stooped.world[half:]
    assert abs(stack_departure_deg(ctx)) == pytest.approx(3, abs=0.02)


def test_stack_ignores_a_step_whose_passing_is_hidden():
    walk = dict(yaw_deg=90, knee_forward=0.06)
    ctx = ctx_for(synth_walk(**walk))
    stooped = synth_walk(trunk_lean_deg=20, **walk)
    passing = passing_frames(ctx, lm.LEFT_ANKLE)
    i = passing[1]
    shoulders = np.ix_(range(i - 3, i + 5), [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER])
    ctx.track.world[shoulders] = stooped.world[shoulders]
    assert stack_departure_deg(ctx) > 1
    ctx.track.world[i - 1 : i + 2, lm.LEFT_ANKLE] = np.nan
    assert stack_departure_deg(ctx) == pytest.approx(0, abs=0.02)

    ctx = ctx_for(synth_walk(**walk))
    hidden = [(j, lm.LEFT_ANKLE) for j in passing]
    hidden += [(passing_frames(ctx, lm.RIGHT_ANKLE)[0], lm.RIGHT_ANKLE)]
    assert len(hidden) == 5  # More than half of the eight steps.
    for j, ankle in hidden:
        ctx.track.world[j - 1 : j + 2, ankle] = np.nan
    assert stack_departure_deg(ctx) is None


def test_windows_ignore_frames_out_of_view():
    ctx = ctx_for(synth_walk(knee_forward=0.06, knee_out_deg=5, ankle_collapse=0.05))
    # A frame inside every loading window, and one beside every passing moment.
    out = [c.frame + 1 for c in ctx.contacts]
    for ankle in (lm.LEFT_ANKLE, lm.RIGHT_ANKLE):
        out += list(passing_frames(ctx, ankle) + 1)
    ctx.frames[out] = False
    measures = (knee_vs_foot_deg, stack_departure_deg, ankle_collapse_ratio)
    expected = [measure(ctx) for measure in measures]
    assert None not in expected
    spoiled = np.ix_(out, [
        lm.LEFT_KNEE, lm.RIGHT_KNEE, lm.LEFT_ANKLE, lm.RIGHT_ANKLE, lm.LEFT_HEEL,
        lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX, lm.LEFT_SHOULDER,
        lm.RIGHT_SHOULDER,
    ])
    ctx.track.world[spoiled] += [0.3, 0.2, 0.3]
    assert [measure(ctx) for measure in measures] == expected


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("collapse", [0, 0.05, 0.10])
def test_ankle_collapse(collapse, fps):
    ctx = ctx_for(synth_walk(ankle_collapse=collapse, fps=fps))
    assert ankle_collapse_ratio(ctx) == pytest.approx(collapse, abs=1e-3)


def test_steady_ankle_offset_is_not_collapse():
    ctx = ctx_for(synth_walk(ankle_drop=0.1, toe_out_deg=20))
    assert ankle_collapse_ratio(ctx) == pytest.approx(0, abs=1e-3)
