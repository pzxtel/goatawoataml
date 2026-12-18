import numpy as np
import pytest

from goata import track as lm
from goata.measures import (
    ankle_drop_ratio, column_tilt_deg, contact_pitch_deg, head_wobble_ratio,
    knee_valgus_deg, limb_sync_corr, step_width_ratio, toe_out_deg, trunk_lean_deg,
)
from goata.views import classify_views
from tests.synth import ctx_for, synth_walk

STEP = (toe_out_deg, step_width_ratio, knee_valgus_deg, contact_pitch_deg, ankle_drop_ratio)
FRAME = (column_tilt_deg, trunk_lean_deg, limb_sync_corr, head_wobble_ratio)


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


@pytest.mark.parametrize("lean", [8, -4])
def test_lean(lean):
    ctx = ctx_for(synth_walk(yaw_deg=90, trunk_lean_deg=lean))
    assert trunk_lean_deg(ctx) == pytest.approx(lean, abs=1)


def test_pitch():
    assert contact_pitch_deg(ctx_for(synth_walk(contact_pitch_deg=20))) == pytest.approx(20, abs=3)


def test_sync():
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=True))) >= 0.8
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=False))) <= -0.5


def test_head():
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.0))) < 0.005
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.05))) > 0.02


def test_ankle_drop():
    assert ankle_drop_ratio(ctx_for(synth_walk(ankle_drop=0.15))) == pytest.approx(0.15, abs=0.03)


def test_missing_feet_gives_none():
    tr = synth_walk()
    tr.world[:, [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]] = np.nan
    assert toe_out_deg(ctx_for(tr)) is None


@pytest.mark.parametrize("measure", STEP + FRAME)
def test_no_supported_samples(measure):
    assert measure(ctx_for(synth_walk().slice(0, 0))) is None
    ctx = ctx_for(synth_walk())
    ctx.frames[:] = False
    assert measure(ctx) is None
    ctx.frames[:] = True
    ctx.track.world[:] = np.nan
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", STEP)
def test_only_selected_contacts_contribute(measure):
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:2]
    ctx.track.world[53:] = np.nan
    assert np.isfinite(measure(ctx))
    ctx.contacts.clear()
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


@pytest.mark.parametrize("measure", [toe_out_deg, ankle_drop_ratio])
def test_missing_toe_off_checks_visibility_inside_capped_stance(measure):
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:2]
    ctx.events.toe_offs.clear()
    # The middle thirds at 30 fps are [29, 35) and [44, 50).
    ctx.track.world[29:32, lm.LEFT_HEEL] = np.nan
    ctx.track.world[44:47, lm.RIGHT_HEEL] = np.nan
    assert np.isfinite(measure(ctx))
    ctx.track.world[32, lm.LEFT_HEEL] = np.nan
    ctx.track.world[47, lm.RIGHT_HEEL] = np.nan
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", [toe_out_deg, ankle_drop_ratio])
def test_midstance_needs_both_feet_even_with_unequal_counts(measure):
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:3]
    ctx.track.world[:, lm.RIGHT_FOOT_INDEX] = np.nan
    assert measure(ctx) is None


def test_midstance_weights_feet_equally_and_uses_medial_sign():
    ctx = ctx_for(synth_walk())
    ctx.contacts = ctx.contacts[:3]
    world = ctx.track.world
    world[:, lm.RIGHT_FOOT_INDEX] = world[:, lm.RIGHT_HEEL] + [-0.1, 0, -np.sqrt(0.03)]
    assert toe_out_deg(ctx) == pytest.approx(15)
    assert ankle_drop_ratio(ctx) == pytest.approx(0.125)


def test_turn_excludes_out_of_view_samples_inside_windows():
    ctx = ctx_for(synth_walk(turn_to_yaw=90))
    ctx.contacts = ctx.contacts[2:4]
    ctx.frames = classify_views(ctx.body) == "front"
    # The last contact at 68 is frontal, but its midstance is diagonal.
    assert ctx.frames[68] and not ctx.frames[72]
    assert toe_out_deg(ctx) is None
    assert ankle_drop_ratio(ctx) is None
    ctx.track.world[72, lm.RIGHT_KNEE, 0] += 1
    assert knee_valgus_deg(ctx) == pytest.approx(0, abs=1)


def test_loading_uses_elapsed_time_instead_of_nominal_fps():
    tr = synth_walk()
    tr.t[25:] += 0.1
    ctx = ctx_for(tr)
    ctx.contacts = ctx.contacts[:1]
    tr.world[25:, lm.LEFT_KNEE] = np.nan
    assert knee_valgus_deg(ctx) == pytest.approx(0, abs=1)
    tr.world[23:25, lm.LEFT_KNEE] = np.nan
    assert knee_valgus_deg(ctx) is None


@pytest.mark.parametrize("offset", [0.0, 0.607])
def test_loading_excludes_exact_150_ms_boundary_at_any_time_origin(offset):
    tr = synth_walk(n_steps=16, fps=60)
    tr.t += offset
    ctx = ctx_for(tr)
    for contact in ctx.contacts:
        # At 60 fps the ninth following frame is exactly at the cutoff.
        knee = lm.LEFT_KNEE if contact.foot == "left" else lm.RIGHT_KNEE
        tr.world[contact.frame + 9, knee, 0] = 0
    assert knee_valgus_deg(ctx) == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("measure", [contact_pitch_deg, step_width_ratio])
def test_visibility_at_contacts_only(measure):
    ctx = ctx_for(synth_walk())
    ctx.track.world[[23, 38, 53, 68]] = np.nan
    assert np.isfinite(measure(ctx))
    ctx.track.world[83] = np.nan
    assert measure(ctx) is None


@pytest.mark.parametrize("measure", STEP + FRAME)
def test_collapsed_geometry_has_no_measurement(measure):
    ctx = ctx_for(synth_walk())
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
