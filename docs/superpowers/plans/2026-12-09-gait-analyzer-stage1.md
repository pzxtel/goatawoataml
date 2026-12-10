# Gait Analyzer Stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python command-line tool (`goata`) that turns walking videos into skeleton-only walk records, scores each GOATA law (or says "can't tell"), lets the owner label walks in a stick-figure tool, and trains and evaluates a model against the rules.

**Architecture:** MediaPipe Pose gives per-frame 3D world landmarks. Everything after that is pure NumPy on a `Track`: a body frame (forward/left/up), foot contacts, per-frame view, nine law measurements, and threshold scoring in `laws.py`. Records are `.npz` + `.json` pairs in `dataset/`. The label tool, model and report read only those records.

**Tech Stack:** Python (pinned via uv), mediapipe (Pose Landmarker, full model), PyAV, NumPy, SciPy, scikit-learn, matplotlib, pytest. OpenCV (`cv2`) comes in with mediapipe.

**Spec:** `docs/superpowers/specs/2026-12-09-gait-analyzer-design.md`. Read it before any task.

## Global Constraints

- Windows 11 PC. Nothing may require the GPU. All tests except the opt-in video smoke test run on synthetic skeletons.
- Python pinned with `uv python pin 3.12`. Fall back to 3.13 only if a dependency fails to install on 3.12. Never use the system 3.15.
- Pose model: MediaPipe Pose Landmarker **full** (`pose_landmarker_full.task`), VIDEO running mode, `num_poses=1`.
- Don't add a separate `opencv-python` package. Use the `cv2` that mediapipe installs, because two OpenCV packages conflict.
- Records contain **no pixels, faces, source file names, video paths or capture dates**. Video links live only in `private/videos.json`.
- The tool never identifies, matches or re-identifies people.
- Every threshold, view list and experimental flag lives in `goata/laws.py`. Changing any of them means bumping `RULES_VERSION`.
- IABH is experimental and never counts toward the overall score.
- Overall score needs at least **3** visible non-experimental laws.
- Rule labels: law ≥ 50 → `goata`, otherwise `woata`. Overall ≥ 65 → `goata`, ≤ 35 → `woata`, otherwise `borderline`.
- A step-based score needs at least **4** foot contacts, with at least 2 per foot, in the law's views.
- `dataset/`, `models/`, `private/` and `.venv/` are git-ignored. The published dataset is `dataset/` as-is.
- MIT licence.
- Coordinates follow MediaPipe world landmarks: metres, origin at the mid-hip, **x right, y down, z away from the camera**. `UP = (0, -1, 0)`.

## Review Focus

1. **A video with no person, or a person seen only briefly:** `analyze` prints `No walk found in <file name>`, writes nothing and exits 0 (Task 9).
2. **Portrait iPhone video with rotation metadata:** frames are rotated upright before pose detection (Task 7).
3. **An L-shaped walk that turns mid-clip:** it stays one record, and front-only and side-only laws are both scored (Tasks 5, 7).
4. **Training with trusted walks from fewer than 2 people, or with only one overall class:** a clear message, no crash (Task 12).
5. **Feet cut off at the bottom of the frame:** foot laws say `can't tell (feet not visible)`, with no numbers made up from bad points (Task 5).

---

### Task 1: Project scaffold, `Track`, synthetic walker

**Files:**
- Create: `pyproject.toml`, `.python-version` (via uv), `.gitignore`, `LICENSE`, `goata/__init__.py`, `goata/track.py`, `tests/__init__.py`, `tests/synth.py`, `tests/test_synth.py`

**Interfaces:**
- Produces, in `goata/track.py`:
  - Landmark indices: `NOSE=0, LEFT_EAR=7, RIGHT_EAR=8, LEFT_SHOULDER=11, RIGHT_SHOULDER=12, LEFT_WRIST=15, RIGHT_WRIST=16, LEFT_HIP=23, RIGHT_HIP=24, LEFT_KNEE=25, RIGHT_KNEE=26, LEFT_ANKLE=27, RIGHT_ANKLE=28, LEFT_HEEL=29, RIGHT_HEEL=30, LEFT_FOOT_INDEX=31, RIGHT_FOOT_INDEX=32`, plus `N_LANDMARKS = 33` and `UP = np.array([0., -1., 0.])`.
  - `@dataclass class Track: t: np.ndarray  # (F,) s; world: np.ndarray  # (F,33,3); image: np.ndarray  # (F,33,2); visibility: np.ndarray  # (F,33)`, with `fps -> float` (median of 1/diff(t)), `duration -> float`, `__len__`, and `slice(start: int, stop: int) -> Track`.
- Produces, in `tests/synth.py`: `synth_walk(n_steps=8, fps=30.0, yaw_deg=0.0, toe_out_deg=0.0, step_width=0.10, valgus_deg=0.0, trunk_lean_deg=5.0, contact_pitch_deg=5.0, shoulder_tilt_deg=0.0, arm_sync=True, head_bob=0.0, ankle_drop=0.0, turn_to_yaw=None) -> Track`.

- [ ] **Step 1: Scaffold the project**

Run `uv init --package --name goata .` (keep the existing README), then `uv python pin 3.12`, `uv add mediapipe numpy scipy av scikit-learn matplotlib`, `uv add --dev pytest`. Add `[project.scripts] goata = "goata.cli:main"`. `.gitignore`: `.venv/ dataset/ models/ private/ __pycache__/ *.task`. `LICENSE`: MIT, current year, copyright holder "GoataWoataML contributors".
Expected: `uv run python -c "import mediapipe, av, cv2, sklearn"` prints nothing and exits 0. If it fails on 3.12, pin 3.13 and retry.

- [ ] **Step 2: Write the failing synth tests** in `tests/test_synth.py`

```python
import numpy as np
from goata.track import *
from tests.synth import synth_walk

def test_shapes_and_timing():
    tr = synth_walk(n_steps=8, fps=30)
    F = len(tr)
    assert tr.world.shape == (F, 33, 3) and tr.image.shape == (F, 33, 2)
    assert abs(tr.fps - 30) < 0.01
    assert np.allclose(np.nanmean(tr.world[:, [LEFT_HIP, RIGHT_HIP]].mean(1), 0), 0, atol=1e-6)

def test_facing_camera_left_hip_on_plus_x():
    tr = synth_walk(yaw_deg=0)
    assert np.all(tr.world[:, LEFT_HIP, 0] > tr.world[:, RIGHT_HIP, 0])

def test_toe_out_geometry_at_yaw_0():
    tr = synth_walk(yaw_deg=0, toe_out_deg=20)
    foot = tr.world[:, LEFT_FOOT_INDEX] - tr.world[:, LEFT_HEEL]
    # forward = -z, the walker's left = +x; left foot toes out toward +x
    ang = np.degrees(np.arctan2(foot[:, 0], -foot[:, 2]))
    assert np.allclose(np.median(ang), 20, atol=1)
```

- [ ] **Step 3: Run:** `uv run pytest tests/test_synth.py -v`. Expected: FAIL (import error).

- [ ] **Step 4: Implement `Track` and `synth_walk`**

Synth walker rules (the builder writes the kinematics, but each parameter must give exactly this geometry):
- Build every landmark in a **body frame** (forward, left, up), then rotate into camera coordinates with `forward = (sin yaw, 0, -cos yaw)`, `left = (cos yaw, 0, sin yaw)`, `up = UP`. `turn_to_yaw` blends yaw from `yaw_deg` to `turn_to_yaw` over the middle 20% of the walk.
- Cadence is 2 steps/s, and `n_steps` is the total number of contacts, alternating left then right. Add 0.5 s of standing before and after.
- Hips are at left ±0.10 and height 0. Knees are 0.45 below the hips, ankles 0.85, heel and foot-index 0.90 (ground). The heel is 0.05 behind the ankle, and foot-index is 0.20 ahead of the heel, rotated outward by `toe_out_deg`. Each foot sits at left ±`step_width`/2.
- Each foot's forward position relative to the pelvis is a sinusoid of amplitude 0.3 m, peaking at that foot's contact times. `contact_pitch_deg` pitches the foot toes-up about the heel at each contact, decaying to 0 within 0.1 s.
- `valgus_deg` moves the knee medially by `0.45*tan(valgus)` during stance. `ankle_drop` moves the ankle medially by `ankle_drop * 0.20`.
- Shoulders sit 0.5 above the hips at left ±0.18. The shoulder line is rolled by `shoulder_tilt_deg`, and the whole trunk above the hips is pitched forward by `trunk_lean_deg`. The ears are 0.65 above the hips at left ±0.07, and the nose is 0.62 above and 0.08 forward.
- Wrists sit 0.25 above the hips at left ±0.2 and swing ±0.2 m forward, in phase with the opposite ankle when `arm_sync` is true and with the same-side ankle when it's false.
- `head_bob` is the vertical amplitude in metres of a 2 Hz sinusoid added to the nose and ears.
- `image` is a pinhole projection of `world + (0, 0, 4)` with focal 1.0, mapped by `0.5 + xy/z`. `visibility` is all 1.0.

- [ ] **Step 5: Run:** `uv run pytest tests/test_synth.py -v`. Expected: 3 passed.

- [ ] **Step 6: Commit:** `git add -A && git commit -m "feat: project scaffold, Track, synthetic walker"`

---

### Task 2: Body frame and foot contacts (`goata/gait.py`)

**Files:** Create `goata/gait.py`, `tests/test_gait.py`

**Interfaces:**
- Consumes: `Track`, landmark indices, `UP`.
- Produces:
  - `@dataclass class BodyFrame: forward: np.ndarray  # (F,3) unit, horizontal; left: np.ndarray  # (F,3) unit, horizontal`
  - `body_frame(track: Track) -> BodyFrame`
  - `@dataclass(frozen=True) class Contact: frame: int; foot: str  # 'left'|'right'; t: float`
  - `@dataclass class GaitEvents: contacts: list[Contact]; toe_offs: list[Contact]`
  - `detect_events(track: Track, body: BodyFrame) -> GaitEvents`
  - `stance_slices(events: GaitEvents, foot: str, n_frames: int, fps: float) -> list[slice]`
  - `horizontal(v: np.ndarray) -> np.ndarray` (removes the UP component and normalises along the last axis)

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_faces_camera():
    b = body_frame(synth_walk(yaw_deg=0))
    assert np.allclose(np.nanmedian(b.forward, 0), [0, 0, -1], atol=0.05)
    assert np.allclose(np.nanmedian(b.left, 0), [1, 0, 0], atol=0.05)

def test_forward_walking_right():
    b = body_frame(synth_walk(yaw_deg=90))
    assert np.allclose(np.nanmedian(b.forward, 0), [1, 0, 0], atol=0.05)

def test_contacts_count_and_alternate():
    tr = synth_walk(n_steps=8)
    ev = detect_events(tr, body_frame(tr))
    assert 6 <= len(ev.contacts) <= 8
    feet = [c.foot for c in ev.contacts]
    assert all(a != b for a, b in zip(feet, feet[1:]))

def test_stance_slices_end_at_toe_off():
    tr = synth_walk(n_steps=8)
    ev = detect_events(tr, body_frame(tr))
    for s in stance_slices(ev, "left", len(tr), tr.fps):
        assert 0 < (s.stop - s.start) / tr.fps <= 0.8
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_gait.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement**
- `left = horizontal(world[LEFT_HIP] - world[RIGHT_HIP])`. `forward = horizontal(cross(world[LEFT_HIP] - world[RIGHT_HIP], UP))`, which points toward the camera (−z) for a walker facing it. Smooth both with a centred moving mean over 0.5 s, ignoring NaN, then re-normalise.
- Contacts use the Zeni method on the **ankle** (not the heel), so feet cut off at the frame edge still give contacts and the foot laws can say "feet not visible". Signal per foot: `dot(world[ANKLE] - mid_hip, forward)`. Contacts are its peaks (`scipy.signal.find_peaks`, `distance = 0.4*fps`, `prominence = 0.05`), and toe-offs are its troughs, with the same parameters. NaN stretches never produce peaks. Merge the feet and sort by frame.
- Stance runs from a contact to the next same-foot toe-off, capped at 0.6 s.

- [ ] **Step 4: Run:** `uv run pytest tests/test_gait.py -v`. Expected: 4 passed.

- [ ] **Step 5: Commit:** `git commit -am "feat: body frame and Zeni foot contacts"` (add new files first)

---

### Task 3: Views (`goata/views.py`)

**Files:** Create `goata/views.py`, `tests/test_views.py`

**Interfaces:**
- Consumes: `BodyFrame`.
- Produces: `VIEWS = ("front", "back", "side", "diagonal")`. `yaw_deg(body: BodyFrame) -> np.ndarray  # (F,) 0..180, NaN where unknown`. `classify_views(body: BodyFrame) -> np.ndarray  # (F,) dtype object, values from VIEWS or ""`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("yaw,view", [(0, "front"), (180, "back"), (90, "side"), (270, "side"), (45, "diagonal"), (135, "diagonal")])
def test_view_buckets(yaw, view):
    v = classify_views(body_frame(synth_walk(yaw_deg=yaw)))
    assert (v == view).mean() > 0.95

def test_turning_walk_has_both_views():
    v = classify_views(body_frame(synth_walk(n_steps=16, yaw_deg=0, turn_to_yaw=90)))
    assert v[: len(v) // 3].tolist().count("front") > 0.9 * (len(v) // 3)
    assert (v[-len(v) // 3:] == "side").mean() > 0.9
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_views.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Yaw is the unsigned angle between `forward` and `(0, 0, -1)`. Buckets: front ≤ 30°, back ≥ 150°, side 60–120°, diagonal otherwise, and `""` where yaw is NaN.
- [ ] **Step 4: Run:** `uv run pytest tests/test_views.py -v`. Expected: 7 passed.
- [ ] **Step 5: Commit:** `feat: per-frame view classification`

---

### Task 4: Law measurements (`goata/measures.py`)

**Files:** Create `goata/measures.py`, `tests/test_measures.py`

**Interfaces:**
- Consumes: `Track`, `BodyFrame`, `GaitEvents`, `Contact`, `stance_slices`.
- Produces:
  - `@dataclass class MeasureContext: track: Track; body: BodyFrame; events: GaitEvents; frames: np.ndarray  # bool (F,), frames in the law's views; contacts: list[Contact]  # contacts in the law's views`
  - Nine functions, each `(ctx: MeasureContext) -> float | None`, returning None when the landmarks they need are NaN on more than half the relevant frames:
    `toe_out_deg`, `step_width_ratio`, `knee_valgus_deg`, `column_tilt_deg`, `trunk_lean_deg`, `contact_pitch_deg`, `limb_sync_corr`, `head_wobble_ratio`, `ankle_drop_ratio`
  - Test helper `ctx_for(track) -> MeasureContext` (all frames and contacts allowed), in `tests/synth.py`.

Definitions. "Frontal plane" means the (left, up) axes; "sagittal plane" means the (forward, up) axes. Medial is toward the body midline.

| Function | Definition |
|---|---|
| `toe_out_deg` | Per foot, over the middle third of each stance: `atan2(dot(foot, out), dot(foot, forward))` with `foot = horizontal(FOOT_INDEX − HEEL)` and `out = left` (left foot) or `−left` (right foot). Mean of both feet; positive means toe-out. |
| `step_width_ratio` | At each contact: \|dot(ANKLE_contact − ANKLE_other, left)\|, averaged, divided by the mean \|LEFT_HIP − RIGHT_HIP\| |
| `knee_valgus_deg` | Over the first 0.15 s after each contact: in the frontal plane, the signed angle between hip→ankle and hip→knee. Positive when the knee is medial to the hip–ankle line. Mean. |
| `column_tilt_deg` | Over the allowed frames: `max(mean|shoulder roll|, mean|hip roll|)`, where roll is the line's angle from horizontal in the frontal plane |
| `trunk_lean_deg` | Over the allowed frames: mean angle of (mid-shoulder − mid-hip) from UP in the sagittal plane. Positive means leaning forward. |
| `contact_pitch_deg` | At each contact frame: the angle of the foot (HEEL→FOOT_INDEX) above horizontal in the sagittal plane. Positive means toes up. Mean. |
| `limb_sync_corr` | Mean of Pearson r(LEFT_WRIST forward position, RIGHT_ANKLE forward position) and r(RIGHT_WRIST, LEFT_ANKLE), over the allowed frames |
| `head_wobble_ratio` | `sqrt(var(dot(mid_ear, UP)) + var(dot(mid_ear, left)))` over the allowed frames, divided by mean \|mid_ear − mid_ankle\| |
| `ankle_drop_ratio` | Over the middle third of each stance: the medial offset of ANKLE from the midpoint of HEEL and FOOT_INDEX along `left`, divided by \|FOOT_INDEX − HEEL\|. Mean of both feet. |

- [ ] **Step 1: Write the failing tests** (each builds `ctx_for(synth_walk(...))`)

```python
@pytest.mark.parametrize("yaw", [0, 45])
def test_toe_out(yaw):
    assert toe_out_deg(ctx_for(synth_walk(yaw_deg=yaw, toe_out_deg=20))) == pytest.approx(20, abs=2)
    assert toe_out_deg(ctx_for(synth_walk(yaw_deg=yaw))) == pytest.approx(0, abs=2)

def test_step_width():  assert step_width_ratio(ctx_for(synth_walk(step_width=0.10))) == pytest.approx(0.5, abs=0.05)
def test_valgus():      assert knee_valgus_deg(ctx_for(synth_walk(valgus_deg=10))) == pytest.approx(10, abs=2)
def test_no_valgus():   assert knee_valgus_deg(ctx_for(synth_walk())) == pytest.approx(0, abs=2)
def test_tilt():        assert column_tilt_deg(ctx_for(synth_walk(shoulder_tilt_deg=6))) == pytest.approx(6, abs=1)
@pytest.mark.parametrize("lean", [8, -4])
def test_lean(lean):    assert trunk_lean_deg(ctx_for(synth_walk(yaw_deg=90, trunk_lean_deg=lean))) == pytest.approx(lean, abs=1)
def test_pitch():       assert contact_pitch_deg(ctx_for(synth_walk(contact_pitch_deg=20))) == pytest.approx(20, abs=3)
def test_sync():
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=True))) >= 0.8
    assert limb_sync_corr(ctx_for(synth_walk(arm_sync=False))) <= -0.5
def test_head():
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.0))) < 0.005
    assert head_wobble_ratio(ctx_for(synth_walk(head_bob=0.05))) > 0.02
def test_ankle_drop():  assert ankle_drop_ratio(ctx_for(synth_walk(ankle_drop=0.15))) == pytest.approx(0.15, abs=0.03)

def test_missing_feet_gives_none():
    tr = synth_walk()
    for i in (LEFT_HEEL, RIGHT_HEEL, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX):
        tr.world[:, i] = np.nan
    assert toe_out_deg(ctx_for(tr)) is None
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_measures.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the nine functions in `goata/measures.py` from the table.
- [ ] **Step 4: Run:** `uv run pytest tests/test_measures.py -v`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat: nine law measurements`

---

### Task 5: Laws, scoring, overall, rule labels (`goata/laws.py`)

**Files:** Create `goata/laws.py`, `tests/test_laws.py`

**Interfaces:**
- Consumes: Tasks 2–4.
- Produces:
  - `RULES_VERSION = "1"`
  - `@dataclass(frozen=True) class Law: name: str; label: str; measure: Callable[[MeasureContext], float | None]; goata_at: float; woata_at: float; views: tuple[str, ...]; step_based: bool; experimental: bool; unit: str; why: str`
  - `LAWS: tuple[Law, ...]` (the table below, in this order)
  - `law_score(law: Law, m: float) -> float`, linear from 100 at `goata_at` to 0 at `woata_at`, clamped (either direction)
  - `@dataclass class LawResult: name: str; measurement: float | None; score: float | None; reason: str | None`
  - `@dataclass class WalkScores: laws: dict[str, LawResult]; overall: float | None; overall_laws: list[str]; n_contacts: int; views_seen: list[str]`
  - `score_walk(track: Track) -> WalkScores`
  - `law_label(score: float | None) -> str` → `goata` / `woata` / `cant_tell`
  - `overall_label(score: float | None) -> str | None` → `goata` / `borderline` / `woata` / None
  - `rule_labels(s: WalkScores) -> dict  # {"laws": {name: law_label}, "overall": overall_label}`

| name | label | measure | goata_at | woata_at | views | step | exp |
|---|---|---|---|---|---|---|---|
| straight_feet | Straight feet | toe_out_deg | 7 | 20 | front, back, diagonal | yes | no |
| narrow_base | Narrow base | step_width_ratio | 0.5 | 1.2 | front, back | yes | no |
| knee_tracking | Knee tracking | knee_valgus_deg | 0 | 10 | front, back | yes | no |
| level_columns | Level columns | column_tilt_deg | 3 | 8 | front, back | no | no |
| tail_back | Tail back | trunk_lean_deg | 5 | -3 | side, diagonal | no | no |
| heel_away | Heel away | contact_pitch_deg | 5 | 20 | side, diagonal | yes | no |
| limb_cadence | Limb cadence | limb_sync_corr | 0.6 | 0.0 | side, diagonal | no | no |
| head_control | Head control | head_wobble_ratio | 0.01 | 0.03 | front, back, side, diagonal | no | no |
| iabh | IABH (experimental) | ankle_drop_ratio | 0.0 | 0.15 | front, back | yes | yes |

Each `why` is one line saying where its numbers come from (for example "starting guess; typical walking toe-out is 5–10°"). `tail_back` gets the comment `# shortcut: monotonic, so it doesn't penalise stooping; add an upper band once trusted labels show stooped walks`.

Gating order in `score_walk`, per law:
1. If no allowed frames: `reason = "no " + "/".join(views) + " view"`.
2. If total walk contacts < 4, or for a step law fewer than 2 contacts per foot in the allowed views: `"not enough steps"`.
3. For a frame law, fewer than 1.0 s of allowed frames: `"not enough steps"`.
4. If the measure returns None: `"feet not visible"` when the law uses foot landmarks (straight_feet, narrow_base, heel_away, iabh), otherwise `"body not visible"`.

Overall = mean of the scored non-experimental laws when there are ≥ 3 of them, else None. `views_seen` = views covering ≥ 0.5 s, in `VIEWS` order.

- [ ] **Step 1: Write the failing tests**

```python
def test_law_score_both_directions():
    feet = next(l for l in LAWS if l.name == "straight_feet")
    assert [law_score(feet, m) for m in (0, 7, 13.5, 20, 30)] == [100, 100, 50, 0, 0]
    tail = next(l for l in LAWS if l.name == "tail_back")
    assert law_score(tail, 1) == pytest.approx(50)

def test_front_walk_cant_see_side_laws():
    s = score_walk(synth_walk(yaw_deg=0))
    assert s.laws["tail_back"].score is None and "side" in s.laws["tail_back"].reason
    assert s.laws["straight_feet"].score is not None

def test_side_walk_cant_see_feet_angle():
    s = score_walk(synth_walk(yaw_deg=90))
    assert s.laws["straight_feet"].score is None and s.laws["tail_back"].score is not None

def test_turning_walk_scores_front_and_side_laws():
    s = score_walk(synth_walk(n_steps=16, yaw_deg=0, turn_to_yaw=90))
    assert s.laws["straight_feet"].score is not None and s.laws["tail_back"].score is not None
    assert s.views_seen[:1] == ["front"] and "side" in s.views_seen

def test_too_few_steps():
    assert score_walk(synth_walk(n_steps=3)).laws["straight_feet"].reason == "not enough steps"

def test_feet_cut_off():
    tr = synth_walk()
    tr.world[:, [29, 30, 31, 32]] = np.nan
    r = score_walk(tr).laws["straight_feet"]
    assert r.score is None and r.reason == "feet not visible"

def test_overall_excludes_experimental_and_goata_extremes():
    good = score_walk(synth_walk(yaw_deg=0))
    assert "iabh" not in good.overall_laws and len(good.overall_laws) >= 3 and good.overall >= 90
    bad = score_walk(synth_walk(yaw_deg=0, toe_out_deg=25, step_width=0.30, valgus_deg=12,
                                shoulder_tilt_deg=9, head_bob=0.06))
    assert bad.overall <= 10

def test_rule_label_cutoffs():
    assert law_label(50) == "goata" and law_label(49.9) == "woata" and law_label(None) == "cant_tell"
    assert [overall_label(x) for x in (65, 64.9, 35, 50, None)] == ["goata", "borderline", "woata", "borderline", None]
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_laws.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `goata/laws.py` from the table and gating rules above.
- [ ] **Step 4: Run:** `uv run pytest -v`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat: GOATA law table, scoring and rule labels`

---

### Task 6: Golden fixtures for the phone port

**Files:** Create `tests/make_golden.py`, `tests/fixtures/golden/` (generated), `tests/test_golden.py`

**Interfaces:**
- Consumes: `synth_walk`, `score_walk`, `RULES_VERSION`.
- Produces: one `<case>.npz` (Track arrays: `t`, `world`, `image`, `visibility`) and one `<case>.json` (`rules_version`, plus each law's `measurement`, `score` and `reason`, and `overall`) for each of the cases `goata_front`, `woata_front` (the `bad` parameters from Task 5), `goata_side` (yaw 90), and `turning` (16 steps, 0→90).

- [ ] **Step 1: Write `tests/test_golden.py`.** For each JSON file, load the npz into a `Track`, run `score_walk`, and assert every measurement and score matches within `abs=1e-6`, reasons match exactly, and `json["rules_version"] == RULES_VERSION`. On a version mismatch, fail with the message `"rules changed: run uv run python -m tests.make_golden"`.
- [ ] **Step 2: Run:** `uv run pytest tests/test_golden.py -v`. Expected: FAIL (no fixtures, or the test collects zero cases. Make it assert that at least 4 fixtures exist).
- [ ] **Step 3: Write `tests/make_golden.py`** and run `uv run python -m tests.make_golden`.
- [ ] **Step 4: Run:** `uv run pytest tests/test_golden.py -v`. Expected: 4 passed.
- [ ] **Step 5: Commit:** `test: golden fixtures for cross-platform parity`

---

### Task 7: Video → cleaned tracks (`goata/pose.py`)

**Files:** Create `goata/pose.py`, `tests/test_pose.py`

**Interfaces:**
- Consumes: `Track`.
- Produces:
  - `MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"`
  - `ensure_model(models_dir: Path) -> Path`, which downloads once to `models_dir/pose_landmarker_full.task`
  - `rotate_frame(img: np.ndarray, degrees: int) -> np.ndarray`, which turns the stored frame upright (accepts 0/90/180/270/−90; others raise ValueError)
  - `read_frames(video: Path) -> Iterator[tuple[float, np.ndarray]]`, yielding (seconds, RGB uint8 upright)
  - `extract_raw(video: Path, model_path: Path, on_frame: Callable[[float, np.ndarray, np.ndarray | None], None] | None = None) -> Track`, which leaves NaN rows where no pose is found. `on_frame` receives (t, rgb, image_landmarks or None).
  - `clean(track: Track, min_vis=0.5, max_gap_s=0.25, smooth_s=0.1, min_len_s=2.0) -> list[Track]`

- [ ] **Step 1: Write the failing tests**

```python
def test_rotate_frame():
    a = np.arange(6).reshape(2, 3)
    assert rotate_frame(a, 90).shape == (3, 2)
    assert np.array_equal(rotate_frame(rotate_frame(a, 90), -90), a)

def test_low_visibility_becomes_nan():
    tr = synth_walk(); tr.visibility[:, 31] = 0.2
    assert np.isnan(clean(tr)[0].world[:, 31]).all()

def test_short_gap_interpolated():
    tr = synth_walk(); tr.world[30:36] = np.nan   # 0.2 s at 30 fps
    out = clean(tr)
    assert len(out) == 1 and not np.isnan(out[0].world[:, 23]).any()

def test_long_gap_splits_and_short_pieces_drop():
    tr = synth_walk(n_steps=20)                    # about 11 s
    tr.world[90:120] = np.nan                     # 1 s gap at 3 s
    tr.world[-60:-30] = np.nan                    # leaves a 1 s tail, which gets dropped
    lens = [x.duration for x in clean(tr)]
    assert len(lens) == 2 and all(d >= 2.0 for d in lens)

@pytest.mark.skipif(not os.environ.get("GOATA_SAMPLE_VIDEO"), reason="set GOATA_SAMPLE_VIDEO to a local walking clip")
def test_real_video_smoke(tmp_path):
    raw = extract_raw(Path(os.environ["GOATA_SAMPLE_VIDEO"]), ensure_model(Path("models")))
    assert raw.world.shape[1:] == (33, 3) and len(clean(raw)) >= 1
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_pose.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement**
  - `read_frames` uses PyAV (`av.open`), so iPhone HEVC `.MOV` decodes. Read the rotation from the frame or stream display matrix (current PyAV exposes `frame.rotation`; check the installed version) and apply `rotate_frame`. If the file can't be decoded, raise `ValueError(f"Can't read {video.name}: re-export it as H.264 (iPhone: Settings → Camera → Formats → Most Compatible)")`.
  - `extract_raw` uses `mediapipe.tasks.python.vision.PoseLandmarker` in VIDEO mode with `num_poses=1` (`# shortcut: MediaPipe picks and tracks the most prominent person; real multi-person tracking comes with the live app`). Timestamps are strictly increasing integer milliseconds, and duplicates get bumped by 1 ms. It fills `world` from `pose_world_landmarks`, `image` from `pose_landmarks` x/y, and `visibility` from `pose_landmarks.visibility`.
  - `clean` sets landmarks with visibility below `min_vis` to NaN. A frame counts as missing when either hip is NaN. Missing runs ≤ `max_gap_s` are linearly interpolated per landmark; longer runs split the track. Pieces shorter than `min_len_s` are dropped. Each piece gets a centred NaN-ignoring moving mean over `smooth_s`.
- [ ] **Step 4: Run:** `uv run pytest tests/test_pose.py -v`. Expected: 4 passed, 1 skipped. Then record a 10 s walk, set `GOATA_SAMPLE_VIDEO`, and re-run. Expected: 5 passed.
- [ ] **Step 5: Commit:** `feat: video decoding and MediaPipe pose extraction`

---

### Task 8: Walk records and private video links (`goata/record.py`)

**Files:** Create `goata/record.py`, `tests/test_record.py`

**Interfaces:**
- Consumes: `Track`, `WalkScores`, `rule_labels`, `RULES_VERSION`.
- Produces:
  - `@dataclass class WalkRecord: id: str; track: Track; meta: dict`
  - `new_record(track: Track, scores: WalkScores, source: str, trust: str, group: str = "") -> WalkRecord`. The `id` is `uuid4().hex`. `labels` is `rule_labels(scores)` when `trust == "auto"`, else `{"laws": {}, "overall": None}`.
  - `META_KEYS = {"id", "fps", "duration_s", "n_contacts", "views_seen", "source", "trust", "group", "rules_version", "laws", "overall", "overall_laws", "labels"}`. `laws` maps name → `{"measurement", "score", "reason"}`.
  - `save_record(rec: WalkRecord, dataset: Path) -> None`, `save_meta(rec: WalkRecord, dataset: Path) -> None`, `load_record(dataset: Path, rec_id: str) -> WalkRecord`, `iter_metas(dataset: Path) -> Iterator[dict]`
  - `link_video(private: Path, rec_id: str, video: Path) -> None`, `video_for(private: Path, rec_id: str) -> Path | None` (stored in `private/videos.json` as absolute paths)

- [ ] **Step 1: Write the failing tests**

```python
def test_roundtrip(tmp_path):
    tr = synth_walk(); rec = new_record(tr, score_walk(tr), "recorded", "auto")
    save_record(rec, tmp_path); back = load_record(tmp_path, rec.id)
    assert np.allclose(back.track.world, tr.world, equal_nan=True) and back.meta == rec.meta

def test_meta_has_exactly_the_spec_keys():
    tr = synth_walk(); assert set(new_record(tr, score_walk(tr), "live", "auto").meta) == META_KEYS

def test_labels_by_trust():
    tr = synth_walk(); s = score_walk(tr)
    assert new_record(tr, s, "recorded", "auto").meta["labels"] == rule_labels(s)
    assert new_record(tr, s, "recorded", "trusted", "p01").meta["labels"] == {"laws": {}, "overall": None}

def test_video_link_stays_private(tmp_path):
    ds, priv = tmp_path / "dataset", tmp_path / "private"
    tr = synth_walk(); rec = new_record(tr, score_walk(tr), "recorded", "trusted", "p01")
    save_record(rec, ds); link_video(priv, rec.id, tmp_path / "walk.MOV")
    assert video_for(priv, rec.id) == (tmp_path / "walk.MOV").resolve()
    assert "walk.MOV" not in "".join(p.read_text() for p in ds.glob("*.json"))
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_record.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `new_record` stores None (never NaN) for missing values, so meta survives a JSON roundtrip unchanged. JSON is written with `indent=2`.
- [ ] **Step 4: Run:** `uv run pytest tests/test_record.py -v`. Expected: 4 passed.
- [ ] **Step 5: Commit:** `feat: skeleton-only walk records`

---

### Task 9: `goata analyze` and the readout (`goata/analyze.py`, `goata/cli.py`)

**Files:** Create `goata/analyze.py`, `goata/cli.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `ensure_model`, `extract_raw`, `clean`, `score_walk`, `new_record`, `save_record`, `link_video`.
- Produces:
  - `analyze_video(video: Path, dataset: Path, private: Path, models_dir: Path, source: str = "recorded", trusted: bool = False, group: str = "") -> list[WalkRecord]`. Trust is `"trusted"` when `trusted`, else `"auto"`. With `trusted` it calls `link_video` for each record, and `group` is required (raise `ValueError("--trusted needs --group")`).
  - `format_readout(rec: WalkRecord) -> str`
  - `main(argv: list[str] | None = None) -> int`, an argparse with subcommands `analyze VIDEO... [--show] [--source recorded|live] [--trusted] [--group G] [--dataset dataset] [--private private] [--models models]`. Later tasks add `label`, `train` and `report`.

Readout format (exact):

```
Walk 3f2a1b9c · 9 steps · views: front, diagonal
  Straight feet        34
  Tail back             —   can't tell (no side/diagonal view)
  Overall              68   (from 5 laws)
```

The ID is the first 8 hex characters. Law lines use `f"  {label:<20}{score:>3.0f}"`; can't-tell lines use `f"  {label:<20}  —   can't tell ({reason})"`. The overall line uses `f"  {'Overall':<20}{overall:>3.0f}   (from {n} laws)"`, or `"  Overall               —   can't tell"`.

- [ ] **Step 1: Write the failing tests** (monkeypatch `goata.analyze.extract_raw` and `goata.analyze.ensure_model` so no video or model is needed)

```python
def test_readout_lines():
    tr = synth_walk(); text = format_readout(new_record(tr, score_walk(tr), "recorded", "auto"))
    assert "Straight feet" in text and "can't tell (no side/diagonal view)" in text and "Overall" in text

def test_no_person_found(monkeypatch, tmp_path, capsys):
    empty = synth_walk(); empty.world[:] = np.nan
    monkeypatch.setattr("goata.analyze.extract_raw", lambda *a, **k: empty)
    monkeypatch.setattr("goata.analyze.ensure_model", lambda d: d / "m.task")
    assert main(["analyze", str(tmp_path / "clip.mp4"), "--dataset", str(tmp_path / "ds")]) == 0
    assert "No walk found in clip.mp4" in capsys.readouterr().out
    assert not (tmp_path / "ds").exists() or not any((tmp_path / "ds").iterdir())

def test_trusted_analyze_writes_record_and_link(monkeypatch, tmp_path):
    monkeypatch.setattr("goata.analyze.extract_raw", lambda *a, **k: synth_walk())
    monkeypatch.setattr("goata.analyze.ensure_model", lambda d: d / "m.task")
    recs = analyze_video(tmp_path / "w.mov", tmp_path / "ds", tmp_path / "priv", tmp_path, trusted=True, group="p01")
    assert len(recs) == 1 and recs[0].meta["trust"] == "trusted" and video_for(tmp_path / "priv", recs[0].id)
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both files. `main` prints one readout per record, and `No walk found in {video.name}` when there are none.
- [ ] **Step 4: Run:** `uv run pytest -v`. Expected: all pass. Then `uv run goata analyze <your clip>` on a real walk prints a readout.
- [ ] **Step 5: Commit:** `feat: goata analyze with readout`

---

### Task 10: `--show` live preview (`goata/preview.py`)

**Files:** Create `goata/preview.py`, `tests/test_preview.py`; modify `goata/cli.py`

**Interfaces:**
- Consumes: `read_frames`, `score_walk`, `Track.slice`, landmark indices.
- Produces: `partial_scores(track: Track, t_now: float) -> WalkScores | None` (scores of `track` up to `t_now`; None below 1.0 s). `show_preview(video: Path, track: Track) -> None`.

- [ ] **Step 1: Write the failing test**

```python
def test_partial_scores_grow_over_time():
    tr = synth_walk(n_steps=10)
    assert partial_scores(tr, 0.5) is None
    early, late = partial_scores(tr, 2.0), partial_scores(tr, tr.t[-1])
    assert late.n_contacts > early.n_contacts
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_preview.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `show_preview` replays the frames in a `cv2.imshow` window. It draws the skeleton from `track.image` at the nearest timestamp (lines between the hip, knee, ankle, heel, foot-index, shoulder, elbow and wrist pairs) and a text panel of law scores from `partial_scores`, recomputed every 0.5 s. `q` closes it, and nothing is written to disk. In `analyze`, `--show` keeps the raw track of the first walk and calls `show_preview` after scoring.
- [ ] **Step 4: Run:** `uv run pytest tests/test_preview.py -v`. Expected: PASS. Manual check: `uv run goata analyze <clip> --show` opens a window with the skeleton on the walker and scores filling in.
- [ ] **Step 5: Commit:** `feat: live readout preview`

---

### Task 11: Label tool (`goata/label.py`)

**Files:** Create `goata/label.py`, `tests/test_label.py`; modify `goata/cli.py` (`label [DATASET] [--private private]`)

**Interfaces:**
- Consumes: `iter_metas`, `load_record`, `save_meta`, `video_for`, `body_frame`, `LAWS`.
- Produces:
  - `label_queue(dataset: Path) -> list[str]`: record IDs with no overall label first (trusted before others), then the rest, each group sorted by ID
  - `project(points: np.ndarray, forward: np.ndarray, left: np.ndarray, view: str) -> np.ndarray`: (33,3) → (33,2). front: (−left·p, up·p); side: (forward·p, up·p); top: (forward·p, left·p).
  - `class LabelSession: __init__(self, rec: WalkRecord, blind: bool)`, with `rows: list[str]` (law names + `"overall"`), `selected: int`, `labels: dict`, `view: str`, `handle_key(key: str) -> str | None`, `info_lines() -> list[str]`, `finish() -> dict` (the updated meta)
  - `run_label_tool(dataset: Path, private: Path) -> None`

Keys: `up`/`down` select a row. `g` sets goata, `w` woata, `c` cant_tell (law rows only), and `b` borderline (overall row only); invalid key/row combinations do nothing. `v` cycles front→side→top, `space` plays or pauses, `n` returns `"next"`, `q` returns `"quit"`. `finish()` writes the labels into the meta and changes `trust` from `auto` to `corrected`; `trusted` stays `trusted`. Blind mode is on exactly when `meta["trust"] == "trusted"`. `info_lines()` gives one line per row, `f"{'>' if selected else ' '} {label:<20} {current label or ''}"`. When not blind, each law line also gets `f"  rule {score:.0f}"` (or `"  rule can't tell"`), and the overall line gets the overall score. The record ID isn't shown, so blind lines contain no digits.

- [ ] **Step 1: Write the failing tests**

```python
def _rec(trust="auto"):
    tr = synth_walk(); return new_record(tr, score_walk(tr), "recorded", trust, "p01" if trust == "trusted" else "")

def test_keys_set_labels_and_correct_trust():
    s = LabelSession(_rec("auto"), blind=False)
    s.selected = s.rows.index("straight_feet"); s.handle_key("w")
    s.selected = s.rows.index("overall"); s.handle_key("b"); s.handle_key("c")   # c is ignored on overall
    meta = s.finish()
    assert meta["labels"]["laws"]["straight_feet"] == "woata" and meta["labels"]["overall"] == "borderline"
    assert meta["trust"] == "corrected"

def test_trusted_stays_trusted_and_blind_hides_scores():
    s = LabelSession(_rec("trusted"), blind=True)
    assert not any(c.isdigit() for line in s.info_lines() for c in line)
    assert any(c.isdigit() for line in LabelSession(_rec("trusted"), blind=False).info_lines() for c in line)
    assert s.finish()["trust"] == "trusted"

def test_side_projection():
    pts = np.zeros((33, 3)); pts[0] = [0, 0, -1]          # 1 m toward the camera
    out = project(pts, forward=np.array([0, 0, -1.]), left=np.array([1., 0, 0]), view="side")
    assert out[0] == pytest.approx([1, 0])

def test_queue_unlabelled_trusted_first(tmp_path):
    a, b = _rec("auto"), _rec("trusted")
    a.meta["labels"]["overall"] = None
    for r in (a, b): save_record(r, tmp_path)
    assert label_queue(tmp_path)[0] == b.id
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_label.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** The matplotlib window has a stick-figure axis (`project` of each frame, with contact frames marked), a text axis with `info_lines()`, and, in blind mode when `video_for` finds the file, a video axis showing the frame nearest the current time (decoded with `read_frames`). A matplotlib timer drives playback, and `key_press_event` calls `handle_key`. `"next"` → `save_meta` and the next ID in `label_queue`; `"quit"` → save and close.
- [ ] **Step 4: Run:** `uv run pytest tests/test_label.py -v`. Expected: 4 passed. Manual check: `uv run goata label` opens the tool on a real record, labels save, and `v` switches views.
- [ ] **Step 5: Commit:** `feat: stick-figure label tool with blind mode`

---

### Task 12: Train and evaluate (`goata/model.py`)

**Files:** Create `goata/model.py`, `tests/test_model.py`; modify `goata/cli.py` (`train [DATASET] [--models models]`)

**Interfaces:**
- Consumes: `iter_metas`, `LAWS`, `overall_label`, `VIEWS`.
- Produces:
  - `FEATURE_NAMES: list[str] = [l.name for l in LAWS] + [f"seen_{v}" for v in VIEWS]`
  - `features(meta: dict) -> np.ndarray`, with NaN where a law's measurement is null
  - `@dataclass class TrainResult: model: object | None; n_train: int; evaluation: dict | None; top_features: list[tuple[str, float]]; message: str | None`
  - `train(metas: list[dict]) -> TrainResult`
  - `save_result(r: TrainResult, models_dir: Path) -> None`, which writes `model.joblib` and `model_report.json`

Rules:
- Training uses records with `trust` in {trusted, corrected} and a non-null overall label.
- Evaluation is `LeaveOneGroupOut` over the trusted records' `group`. Each fold trains on the other groups' trusted records plus all corrected records, using `HistGradientBoostingClassifier(random_state=0)`.
- `evaluation = {"n_heldout", "model_acc", "rules_acc", "rules_coverage"}`, where `rules_acc` uses `overall_label(meta["overall"])` and a None counts as wrong.
- The final model is fit on all training records. `top_features` comes from `permutation_importance` on that fit, top 5.
- Messages: fewer than 2 trusted groups → evaluation None with `"need trusted walks from at least 2 people to evaluate"`. Only one overall class in training → model None with `"need at least two different overall labels to train"`.

- [ ] **Step 1: Write the failing tests.** Test-file helpers: `_meta(straight_feet=8.0, label="goata", group="p01", trust="trusted")` builds a full meta dict (other laws' measurements null, `views_seen=["front"]`, `overall` = 80 for goata and 20 for woata). `_dataset(groups, per_group, only=None)` makes half goata (measurement uniform 0–10) and half woata (uniform 15–30) per group, seeded, or only the class given by `only`.

```python
def test_features_nan_for_null(): assert np.isnan(features(_meta(straight_feet=None))[0])
def test_train_and_evaluate():
    r = train(_dataset(groups=3, per_group=15))
    assert r.model is not None and r.evaluation["n_heldout"] == 45
    assert 0 <= r.evaluation["rules_acc"] <= 1 and r.evaluation["model_acc"] >= 0.8
    assert r.top_features[0][0] == "straight_feet"
def test_one_person_cannot_evaluate():
    r = train(_dataset(groups=1, per_group=15)); assert r.evaluation is None and "2 people" in r.message
def test_one_class_cannot_train():
    r = train(_dataset(groups=3, per_group=5, only="goata")); assert r.model is None and "two different" in r.message
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `goata/model.py` and wire `goata train` to print n_train, model vs rules accuracy, top features, and any message.
- [ ] **Step 4: Run:** `uv run pytest -v`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat: train and evaluate model against the rules`

---

### Task 13: `goata report` (`goata/report.py`)

**Files:** Create `goata/report.py`, `tests/test_report.py`; modify `goata/cli.py` (`report [DATASET] [--models models]`)

**Interfaces:**
- Consumes: `iter_metas`, `LAWS`, `law_label`, `models/model_report.json`.
- Produces: `build_report(metas: list[dict], models_dir: Path) -> str`

Sections, in order:
1. A count of records by source × trust.
2. Label coverage: how many have an overall label.
3. A warning line `Mixed rules versions: 1, 2. Re-analyze old videos before comparing` when there's more than one `rules_version`.
4. Per law: agreement between the rule label (`law_label(score)`) and the trusted law label, over trusted records where neither is `cant_tell`, as `agree/n (pct)`.
5. Per law: the median [25th–75th percentile] of the measurement for trusted `goata` vs `woata` law labels.
6. The last model report, if present.

- [ ] **Step 1: Write the failing tests.** Test-file helper: `_meta(trust="trusted", score=80, label="goata")` gives a meta with `rules_version="1"`, a `straight_feet` score and law label as given, and its measurement set to 5 if the score is ≥ 50, else 25.

```python
def test_counts_and_agreement(tmp_path):
    metas = [_meta(trust="trusted", score=80, label="goata"), _meta(trust="trusted", score=20, label="goata"),
             _meta(trust="auto", score=80, label="goata")]
    text = build_report(metas, tmp_path)
    assert "trusted" in text and "auto" in text
    assert "Straight feet" in text and "1/2 (50%)" in text

def test_mixed_rules_versions_warn(tmp_path):
    a, b = _meta(), _meta(); b["rules_version"] = "2"
    assert "Mixed rules versions: 1, 2" in build_report([a, b], tmp_path)
```

- [ ] **Step 2: Run:** `uv run pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `build_report` and the `report` subcommand.
- [ ] **Step 4: Run:** `uv run pytest -v`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat: dataset and calibration report`

---

### Task 14: README and end-to-end check

**Files:** Modify `README.md`

- [ ] **Step 1: Write the README.** It covers: what the project is (one paragraph, plus a "not medical advice" line); install (`uv sync`); recording a trusted walk (tripod at hip height, phone level, the L-shaped route of about 5 steps toward the camera then about 5 steps across, the whole body including the feet in frame, 30 or 60 fps); the commands `analyze`, `label`, `train` and `report`; what's in a record and that `dataset/` is published as-is; the privacy rules (no video in records, no identification); and the law table with views.
- [ ] **Step 2: End-to-end run.** Record 2 L-shaped walks each for yourself (`--group p01`) and one other consenting person (`--group p02`). Then run `uv run goata analyze <clips> --trusted --group pXX`, `uv run goata label`, `uv run goata train` and `uv run goata report`.
  Expected: each walk prints a readout with both front-only and side-only laws scored, labelling works in blind mode with the video showing, `train` prints the model and rules accuracy (or the 2-people message if you skipped p02), and `report` shows per-law agreement.
- [ ] **Step 3: Run:** `uv run pytest -v`. Expected: all pass (the video smoke test is skipped unless `GOATA_SAMPLE_VIDEO` is set).
- [ ] **Step 4: Commit:** `docs: README with recording guide and usage`
