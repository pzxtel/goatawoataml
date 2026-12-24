"""Deterministic walking skeletons with known geometry."""

from dataclasses import replace

import numpy as np

from goata import track as lm
from goata.flat import step_events
from goata.gait import body_frame
from goata.measures import MeasureContext
from goata.track import Track


def ctx_for(track: Track) -> MeasureContext:
    """Allow all frames and detected contacts, independent of camera view."""
    body = body_frame(track)
    events = step_events(track)
    return MeasureContext(track, body, events, np.ones(len(track), bool), events.contacts.copy())


def hide(track: Track, frames, joints) -> None:
    """Lose joints from the 3D and the picture points together, as clean does."""
    rows = np.arange(len(track))[frames]
    for points in (track.world, track.image):
        points[np.ix_(rows, joints)] = np.nan


def project(world: np.ndarray, aspect=1.0, roll=0.0, size=1.0) -> np.ndarray:
    """Picture points of a camera 4 m away, rolled by `roll` radians and enlarged by `size`."""
    u = size * world[:, :, :2] / (4.0 + world[:, :, 2:])
    return 0.5 + np.stack((
        (u[..., 0] * np.cos(roll) + u[..., 1] * np.sin(roll)) / aspect,
        u[..., 1] * np.cos(roll) - u[..., 0] * np.sin(roll),
    ), axis=-1)


def synth_raw(case: str) -> Track:
    """Float32 skeletons as the pose model would emit them, each with one defect."""
    walk = {
        "noisy": {"knee_forward": 0.06, "knee_out_deg": 5},
        "short_gap": {"n_steps": 12},
        "long_gap": {"n_steps": 16, "yaw_deg": 90},
        "dup_vfr": {"fps": 40},
        "hidden_feet": {"n_steps": 12},
        # Turning, or the view gate would hide the frame-rate reason on some laws.
        "low_fps": {"n_steps": 16, "fps": 12, "turn_to_yaw": 90},
    }[case]
    if case == "short_gap":
        walk["roll_deg"] = 5  # and a tilt that wobbles, below
    track = synth_walk(**walk, aspect=16 / 9)
    rng = np.random.default_rng(0)
    t = track.t
    world, image, visibility = (
        a.astype(np.float32) for a in (track.world, track.image, track.visibility)
    )
    roll = None

    def lose_hips(frames):
        for points in (world, image, visibility):
            points[np.ix_(frames, [lm.LEFT_HIP, lm.RIGHT_HIP])] = np.nan

    def add_noise():
        # A clean walk has still hips and peaks no window size can move.
        nonlocal world, image
        world += rng.normal(0, 0.005, world.shape).astype(np.float32)
        image += rng.normal(0, 0.002, image.shape).astype(np.float32)

    feet = [lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX]
    if case == "noisy":
        add_noise()
        visibility[:] = 0.9
        visibility[30:45, [lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX]] = 0.3
        image[60:70, feet, 1] = 1.05
    elif case == "short_gap":
        add_noise()
        t = np.sort(t + rng.uniform(-0.2, 0.2, len(t)) / 30)
        lose_hips(np.arange(60, 67))  # about 0.233 s, just under the 0.25 s bridge limit
        roll = (track.roll + np.radians(rng.uniform(-0.5, 0.5, len(t)))).astype(np.float32)
        roll[60:67] = np.nan
    elif case == "long_gap":
        # A 1.9 s head (dropped), a 0.5 s gap, then 8 frames: just too long to bridge.
        lose_hips(np.r_[58:73, 150:158])
    elif case == "dup_vfr":
        add_noise()
        # Drop 3 frames in 8: the median rate (22.09) is then far from either mean.
        kept = np.flatnonzero(np.isin(np.arange(len(t)) % 8, (0, 2, 4, 6, 7)))
        t, world, image, visibility = (a[kept] for a in (t, world, image, visibility))
        t = np.sort(t + rng.uniform(-0.2, 0.2, len(t)) / 40)
        # One untracked twin before its frame and one after, so that neither
        # keeping the first nor the last of a pair passes.
        rows = np.insert(np.arange(len(t)), [40, 81], [40, 80])
        t, world, image, visibility = (a[rows] for a in (t, world, image, visibility))
        lose_hips([40, 82])
    elif case == "hidden_feet":
        visibility[:, feet + [lm.LEFT_KNEE, lm.RIGHT_KNEE]] = 0.3
        # A split leaves a first piece with too few steps.
        lose_hips(np.arange(66, 81))
    if roll is None:
        roll = np.zeros(len(t), np.float32)
    return replace(track, t=t, world=world, image=image, visibility=visibility, roll=roll)


def synth_walk(
    n_steps=8,
    fps=30.0,
    yaw_deg=0.0,
    toe_out_deg=0.0,
    step_width=0.10,
    valgus_deg=0.0,
    trunk_lean_deg=5.0,
    contact_pitch_deg=5.0,
    shoulder_tilt_deg=0.0,
    arm_sync=True,
    head_bob=0.0,
    ankle_drop=0.0,
    turn_to_yaw=None,
    knee_forward=0.0,
    knee_out_deg=0.0,
    ankle_collapse=0.0,
    aspect=1.0,
    roll_deg=0.0,
    growth=0.1,
) -> Track:
    """Alternate contacts at two steps per second, with half-second rests.

    The picture of the walker grows by about `growth` a second, as when nearing the camera;
    0 walks on the spot.
    """
    walk_time = n_steps * 0.5
    frames = np.arange(round((walk_time + 1.0) * fps))
    t = frames / fps
    walking = (t >= 0.5) & (t < 0.5 + walk_time)

    # Centre each contact in its half-second step. Snap peaks to frames so
    # a contact between samples never turns into two equally high points.
    contacts = 0.25 + 0.5 * np.arange(n_steps)
    knots = np.r_[0.0, contacts, walk_time]
    # Round half frames consistently, avoiding 16/14-frame steps at 30 fps.
    knot_frames = np.floor((knots + 0.5) * fps + 0.5)
    phase = np.interp(frames, knot_frames, knots)
    swing = np.where(walking, np.sin(2 * np.pi * phase), 0.0)

    body = np.zeros((len(t), lm.N_LANDMARKS, 3))

    def place(index, forward, left, up):
        body[:, index, 0] = forward
        body[:, index, 1] = left
        body[:, index, 2] = up

    lean = np.radians(trunk_lean_deg)
    tilt = np.radians(shoulder_tilt_deg)
    toe_out = np.radians(toe_out_deg)
    bob = np.where(walking, head_bob * np.sin(4 * np.pi * t), 0.0)

    def trunk(index, forward, left, up, lift=0.0):
        place(
            index,
            forward * np.cos(lean) + up * np.sin(lean),
            left,
            up * np.cos(lean) - forward * np.sin(lean) + lift,
        )

    trunk(lm.NOSE, 0.08, 0.0, 0.62, bob)
    for side, hip, knee, ankle, heel, toe, shoulder, ear, wrist in (
        (1, lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_HEEL,
         lm.LEFT_FOOT_INDEX, lm.LEFT_SHOULDER, lm.LEFT_EAR, lm.LEFT_WRIST),
        (-1, lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE, lm.RIGHT_HEEL,
         lm.RIGHT_FOOT_INDEX, lm.RIGHT_SHOULDER, lm.RIGHT_EAR, lm.RIGHT_WRIST),
    ):
        stride = side * swing
        foot_left = side * step_width / 2
        place(hip, 0.0, side * 0.10, 0.0)
        place(ankle, 0.30 * stride, foot_left - side * ankle_drop * 0.20, -0.85)

        # Stance lasts from this foot's peak to the opposite foot's peak.
        cycle = (phase - side * 0.25) % 1.0
        stance = walking & (cycle < 0.5)
        body[:, knee] = body[:, hip] + (0.45 / 0.85) * (body[:, ankle] - body[:, hip])
        body[stance, knee, 1] -= side * 0.45 * np.tan(np.radians(valgus_deg))
        body[:, knee, 0] += knee_forward
        body[:, knee, 1] += side * knee_forward * np.tan(np.radians(knee_out_deg))

        # Collapse ramps in under load; the knee doesn't follow it.
        last_contact = np.maximum.accumulate(np.where(cycle == 0.0, t, -np.inf))
        loaded = np.where(np.isfinite(last_contact), np.clip((t - last_contact - 0.05) / 0.10, 0, 1), 0)
        body[:, ankle, 1] -= side * ankle_collapse * 0.20 * loaded

        # Ankle drop is relative to the fixed heel-to-toe line.
        heel_forward = 0.30 * stride - 0.05
        place(heel, heel_forward, foot_left, -0.90)
        # Pitch decay follows elapsed seconds even when a step was rounded.
        pitch = np.radians(contact_pitch_deg) * np.maximum(0.0, 1.0 - (t - last_contact) / 0.1)
        reach = 0.20 * np.cos(pitch)
        place(
            toe,
            heel_forward + reach * np.cos(toe_out),
            foot_left + side * reach * np.sin(toe_out),
            -0.90 + 0.20 * np.sin(pitch),
        )

        trunk(shoulder, 0.0, side * 0.18 * np.cos(tilt), 0.50 + side * 0.18 * np.sin(tilt))
        trunk(ear, 0.0, side * 0.07, 0.65, bob)
        place(wrist, (-0.20 if arm_sync else 0.20) * stride, side * 0.20, 0.25)

    yaw = np.full(len(t), np.radians(yaw_deg))
    if turn_to_yaw is not None and walk_time:
        blend = np.clip(((t - 0.5) / walk_time - 0.4) / 0.2, 0.0, 1.0)
        yaw += blend * np.radians(turn_to_yaw - yaw_deg)
    forward = np.column_stack((np.sin(yaw), np.zeros_like(yaw), -np.cos(yaw)))
    left = np.column_stack((np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)))
    basis = np.stack((forward, left, np.broadcast_to(lm.UP, forward.shape)), axis=1)
    world = body @ basis
    r = np.radians(roll_deg)
    size = np.exp(growth * (t - t.mean()))[:, None, None]  # 1 halfway, so long walks stay in the picture
    image = project(world, aspect, r, size)
    return Track(t, world, image, np.ones((len(t), lm.N_LANDMARKS)), aspect, np.full(len(t), r))
