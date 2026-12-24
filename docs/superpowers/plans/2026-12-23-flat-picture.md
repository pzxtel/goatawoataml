# GoataWoataML flat-picture measurements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure Narrow base, Knee bow, Back chain / stack, Heel away and step timing from the picture points, so a walk reads the same from the front and from behind.

**Architecture:** One new step, `flatten`, turns each frame's picture points into an upright, body-scaled skeleton with flat body axes, in the shapes the current formulas already take. Step timing and four laws use it; the rest keep the 3D points. Python stays the reference and is switched to rules version 4 first; Swift is then ported against the regenerated golden fixtures.

**Tech Stack:** Python 3.12 through uv (numpy, scipy, OpenCV, matplotlib, pytest); Swift 6 (Foundation and XCTest); SwiftUI; GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-23-flat-picture-design.md`. Read it first. It holds the reasons and the formulas; this plan holds the names, files and tests.

## Global Constraints

- Branch: `2026-12-23-flat-picture`. Commit after every task. **Don't push**: the repo is public, and Task 8 asks the owner first.
- Subagents run on Sonnet (owner's instruction for the previous plan).
- Python runs through uv only. `goata/laws.py` is the only source of thresholds, views, weights and flags. Swift reads them from `tests/fixtures/golden/laws.json`.
- `RULES_VERSION` becomes `"4"` once, in Task 5.
- Formulas in `goata/measures.py` and `Measures.swift`, thresholds, weights, step minimums and the 3-law minimum don't change.
- Swift matches Python within `1e-6` for measurements and scores, exactly for reasons, labels and events, and bit for bit for `clean`.
- GoataCore imports only `Foundation` (and `XCTest` in tests).
- "Can't tell" over guessing. The reason for a walk without a picture shape is exactly `picture shape not saved`.
- `dataset/` stays skeleton-only: `META_KEYS` doesn't change. The `.npz` gains only `aspect` and `roll`.
- `private/liverpool/` is Git-ignored and stays that way. Only the 12 skeletons of Task 7 are committed.
- Every commit message ends with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

**Full Python suite** (every task that says so). Run these four at the same time:

```bash
uv run pytest -q tests/test_label.py tests/test_preview.py tests/test_arrows.py
uv run pytest -q tests/test_pose.py tests/test_golden.py tests/test_swift_records.py tests/test_synth.py
uv run pytest -q tests/test_cli.py tests/test_gait.py tests/test_laws.py tests/test_measures.py tests/test_record.py tests/test_report.py tests/test_views.py tests/test_rescore.py
uv run pytest -q tests/test_model.py
```

Add `test_flat.py` (Task 4) and `test_real_walks.py` (Task 7) to the third. Baseline: Python 391 passed, 1 skipped; `swift test` 99 run, 1 skipped, 0 failures.

**Expected red between tasks:** after Task 5, `swift test` and `tests/test_swift_records.py` fail until Task 6 ports the rules. Everything else is green after every task.

## Review Focus

Likely to bite a real user, and easy to miss. Each has a test in the task named.

1. **A portrait phone clip** is stored sideways and turned on reading. Its shape is 9:16, not 16:9, or every angle is wrong. Task 2.
2. **The phone is bumped or tilts slowly during a walk**, also across a short tracking gap. Each frame uses its own tilt. Tasks 2 and 3.
3. **A walker hovers around the 30° or 60° view boundary.** Steps may be lost, but none is counted twice or given to the wrong foot. Task 5.
4. **One shoulder or hip is hidden.** That frame has no flat skeleton; nothing is scaled from one side. Task 4.
5. **A dataset mixes old walks, new walks and one with `aspect` but no `roll`.** Rescore updates the first two and names the damaged one. Task 5.

## Files

| File | Change |
|---|---|
| `goata/arrows.py`, `Arrows.swift`, `goata/preview.py`, `goata/label.py`, `ios/App/StickFigureView.swift` | Knee arrow always grey and solid |
| `goata/track.py`, `goata/pose.py`, `goata/record.py` | `aspect` and `roll`: made, cleaned, saved |
| `Track.swift`, `Clean.swift`, `Level.swift`, `WalkSession.swift`, `ios/App/{CameraPipeline,AppModel}.swift` | The same on the phone |
| `goata/flat.py` (new), `Flat.swift` (new) | The flat skeleton and its axes |
| `goata/gait.py`, `Gait.swift` | New step timing |
| `goata/laws.py`, `LawTable.swift`, `Scoring.swift`, `goata/label.py` | Rules version 4 |
| `tests/synth.py`, `tests/make_golden.py`, `tests/fixtures/` | Picture shape and tilt, regenerated fixtures |
| `tests/test_real_walks.py`, `tests/fixtures/liverpool/` (new) | 12 real skeletons, front against back |
| `README.md`, `AGENTS.md`, `.github/workflows/ios.yml` | Documentation, branch build |

Swift files without a folder are in `ios/GoataCore/Sources/GoataCore/`; their tests are in `ios/GoataCore/Tests/GoataCoreTests/`.

---

### Task 1: Grey knee arrow, in Python, Swift and the app

**Files:**
- Modify: `goata/arrows.py`, `goata/preview.py`, `goata/label.py`, `Arrows.swift`, `ios/App/StickFigureView.swift`
- Test: `tests/test_arrows.py`, `tests/test_preview.py`, `tests/test_label.py`, `ArrowsTests.swift`

**Interfaces:**
- Produces: `LegArrows(foot, toe, knee)` in both languages, with no `state` and no `State` type. Python's function becomes `leg_arrows(points: np.ndarray, forward: np.ndarray) -> list[LegArrows]`; `left` was only used for the state. Swift's `legArrows(world:visibility:gravity:)` keeps its signature.

- [ ] **Step 1: Change the tests first.** Drop every `state` assertion and the tests that check only the state. Keep all tests of `toe` and `knee`. Replace the colour tests with:

```python
# tests/test_preview.py, on the existing leg pose; GREY = (150, 150, 150)
@pytest.mark.parametrize("out", [20, 0, -20])
def test_knee_arrow_is_grey_and_solid_whichever_way_it_points(out): ...
# tests/test_label.py, in the front view
@pytest.mark.parametrize("out", [20, 0, -20])
def test_review_knee_arrow_is_grey_and_solid(out):
    assert to_hex(arrow.get_edgecolor()) == "#969696"
    assert arrow.get_linestyle() in ("solid", "-")
```

  Both also keep the existing check that the arrow points to the correct side. In the preview, "solid" means the pixel halfway along the shaft, and those at 0.3 and 0.7, are grey.

- [ ] **Step 2: Run them to see them fail.** `uv run pytest -q tests/test_arrows.py tests/test_preview.py tests/test_label.py`

- [ ] **Step 3: Implement.** Remove the state logic, `_KNEE_COLORS`, `kneeColor`, and the `dashed` parameters and branches, which nothing else uses. Grey is `(150, 150, 150)` in the preview, `"#969696"` in the label tool and `Color(white: 0.59)` in the app. `turn_deg` and `turnDeg` stay: Knee vs foot uses them.

- [ ] **Step 4: Run the full Python suite and `swift test`.** Expected: all pass. `git grep -n -i "dashed\|unloaded\|_KNEE_COLORS\|kneeColor" -- goata ios tests` finds nothing.

- [ ] **Step 5: Commit** `feat: draw the knee arrow in plain grey`

---

### Task 2: Picture shape and camera tilt in Python

Scoring doesn't use the new fields yet, so no score or fixture changes.

**Files:**
- Modify: `goata/track.py`, `goata/pose.py`, `goata/record.py`, `goata/laws.py` (only its `Track(...)` call), `tests/synth.py`, `tests/test_golden.py` (loading only), `tests/make_golden.py` (its `Track(...)` call only)
- Test: `tests/test_record.py`, `tests/test_pose.py`, `tests/test_synth.py`

**Interfaces:**
- Produces, in `goata/track.py`:
  - `Track(t, world, image, visibility, aspect, roll)`. Both new fields are required, so forgetting one fails at once. `aspect: float` is width / height, NaN if unknown. `roll: np.ndarray` is `(F,)` radians, 0 when level.
  - `Track.slice` keeps `aspect` and slices `roll`.
  - `Track.to_arrays() -> dict[str, np.ndarray]`: the four existing arrays unchanged, `aspect` as float64 shape `[1]`, `roll` as float32.
  - `Track.from_arrays(arrays) -> Track`, a classmethod. Without `aspect`: `aspect=nan` and `roll` all zeros float32. With `aspect` but no `roll`: `KeyError`.
- Produces, in `tests/synth.py`: `synth_walk(..., aspect=1.0, roll_deg=0.0)`, added last. With `u = image - 0.5` as today and `r = radians(roll_deg)`, the stored picture is `x = 0.5 + (u_x cos r + u_y sin r) / aspect`, `y = 0.5 + u_y cos r - u_x sin r`. `roll` is `r` on every frame; `world` is unchanged. This undoes the turn in the spec's step 2.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_record.py
def test_shape_and_tilt_survive_saving(tmp_path):
    track = synth_walk(aspect=9 / 16, roll_deg=10)
    rec = new_record(track, score_walk(track), "recorded", "auto")
    save_record(rec, tmp_path)
    back = load_record(tmp_path, rec.id).track
    assert back.aspect == 9 / 16
    assert back.roll.dtype == np.float32
    np.testing.assert_allclose(back.roll, np.radians(10), atol=1e-7)
    with np.load(tmp_path / f"{rec.id}.npz") as arrays:
        assert arrays["aspect"].shape == (1,) and arrays["aspect"].dtype == np.float64
    assert json.loads((tmp_path / f"{rec.id}.json").read_text()).keys() == META_KEYS

def test_older_record_has_no_picture_shape():   # from_arrays with the four old arrays
    assert np.isnan(track.aspect) and (track.roll == 0).all() and len(track.roll) == len(track)

def test_shape_without_tilt_is_damaged():       # from_arrays with aspect but no roll
    with pytest.raises(KeyError): ...

# tests/test_pose.py
def test_clean_fills_the_tilt_across_a_short_gap_only_where_it_is_missing():
    track = synth_walk(aspect=16 / 9)
    track.roll = np.linspace(0, 0.2, len(track), dtype=np.float32)
    expected = track.roll.copy()
    track.world[40:44] = track.image[40:44] = track.visibility[40:44] = np.nan
    track.roll[40:43] = np.nan
    expected[43] = track.roll[43] = 0.5      # known, so it stays
    cleaned, = pose.clean(track)
    np.testing.assert_allclose(cleaned.roll, expected, atol=1e-6)
    assert cleaned.roll.dtype == np.float32 and cleaned.aspect == 16 / 9
```

  Also:
  - `test_clean_keeps_the_tilt_with_its_rows`: extend `test_clean_restores_time_order_before_smoothing_and_scoring` with a `roll` that differs on every frame. It equals the ordered walk's.
  - `test_extract_raw_stores_the_upright_shape`: with the fakes of `test_extract_raw_preserves_timestamps_and_missing_rows`, frames of shape `(720, 1280, 3)` give `aspect == 1280 / 720` and frames of shape `(1280, 720, 3)` give `720 / 1280`. `roll` is all zeros, float32, one per frame. `read_frames` already turns portrait clips upright and has its own tests.
  - `tests/test_synth.py`: `test_shape_and_roll_only_move_the_picture`: `world` is identical with and without them, and undoing the formula above gives back the plain image within `1e-12`.

- [ ] **Step 2: Run them to see them fail**, then implement.
  - `extract_raw` takes `aspect` from the first upright frame's `rgb.shape`. Comment: `# shortcut: assumes square pixels and one size per clip; read the stream's pixel shape if odd footage turns up`.
  - `clean` carries `roll` through the row reordering, the gap filling (only where NaN, same weights as the points) and the slicing. It doesn't smooth it. It must not change the caller's array.
  - `save_record` and `load_record` use `to_arrays` and `from_arrays`. Update every `Track(` call that `git grep -n "Track(" -- goata tests` finds; use `dataclasses.replace` where only the dtype changes.
  - `make_golden.write_track` keeps writing the four old arrays until Task 5, so the fixtures don't change.

- [ ] **Step 3: Run the full Python suite.** Expected: all pass, and `git status` shows no change under `tests/fixtures`.

- [ ] **Step 4: Commit** `feat: save the picture shape and camera tilt`

---

### Task 3: Picture shape and camera tilt on the phone

**Files:**
- Modify: `Track.swift`, `Clean.swift`, `Level.swift`, `WalkSession.swift`, `Arrows.swift` (its `Track(...)` call), `ios/App/CameraPipeline.swift`, `ios/App/AppModel.swift`, `tests/fixtures/swift/*`
- Test: `NPZTests.swift`, `CleanTests.swift`, `LevelTests.swift`, `WalkSessionTests.swift`, `Fixtures.swift`

**Interfaces:**
- Consumes: the array names and dtypes of Task 2.
- Produces:

```swift
Track(t:world:image:visibility:aspect:roll:)        // aspect: Double, roll: [Double]; both required
/// Camera roll in radians from gravity in the camera frame: atan2(g.x, g.y). 0 = level.
public func rollAngle(_ gravity: SIMD3<Double>) -> Double          // Level.swift
PoseFrame(t:world:image:visibility:gravity:aspect:)  // aspect: Double, width / height
```

  `Track.init` traps unless `roll.count == t.count`. `init(npz:)` follows `from_arrays`: without `aspect`, NaN and zeros; with `aspect` but no `roll`, or a wrong shape, it throws. `npzArrays()` appends `aspect` (`.f8`, `[1]`) then `roll` (`.f4`, `[count]`).

- [ ] **Step 1: Write the failing tests**
  - `NPZTests`: a track with aspect `9.0 / 16` and a varying roll survives writing and reading. The old fixture `goata_front.npz` without the two arrays gives a NaN aspect and zeros. Aspect without roll throws.
  - `CleanTests`: the two clean tests of Task 2, same numbers.
  - `LevelTests`, `testRollAngleTurnsThePictureUpright`: for gravity `[sin r, cos r, 0]` with r = -20°, 0° and 20°, `rollAngle` is r within `1e-12`. Turning the picture direction `(g.x, g.y)` by the spec's step 2 with that angle gives `(0, 1)`.
  - `WalkSessionTests`: a walk filmed with aspect `720.0 / 1280` and a gravity that turns from 0° to 10° is saved with that aspect and each frame's own roll as float32. Four frames without a pose or gravity in the middle get the straight-line roll.
  - `Fixtures.firstDifference` also compares `aspect` and `roll`.

- [ ] **Step 2: Run them to see them fail** (`swift test` in `ios/GoataCore`), then implement. In `clean`, interpolate in `Double` and round to `Float`, as the points do. `WalkSession` stores `Double(Float(rollAngle(gravity)))`, or NaN for an unusable frame, and takes `aspect` from the frame. Picture points stay as MediaPipe gave them.

- [ ] **Step 3: Wire the app.** In `captureOutput`, read the pixel buffer given to MediaPipe with `CVPixelBufferGetWidth` and `CVPixelBufferGetHeight` (`sampleBuffer.imageBuffer`; skip the frame if nil). Carry width / height through `pending` and `PoseResult.aspect` into `PoseFrame`. Don't use `imageSize`: it follows the interface, which can turn before the camera does.

- [ ] **Step 4: Regenerate the Swift sample**, because records now hold two more arrays. Set `GOATA_WRITE_SWIFT_SAMPLE` to the full path of `tests/fixtures/swift`, run `swift test --filter testWriteSample`, then unset it.

- [ ] **Step 5: Run `swift test` and `uv run pytest -q tests/test_swift_records.py`.** Expected: all pass. The app itself can't be built on Windows.

- [ ] **Step 6: Commit** `feat: record the picture shape and camera tilt on the phone`

---

### Task 4: The flat skeleton in Python

Nothing uses it yet.

**Files:**
- Create: `goata/flat.py`
- Test: `tests/test_flat.py`

**Interfaces:**
- Consumes: `Track.aspect`, `Track.roll` (Task 2); `BodyFrame`, `body_frame`, `classify_views`.
- Produces: `flatten(track: Track, body: BodyFrame, views: np.ndarray) -> tuple[Track, BodyFrame]`. The spec's five steps and axis table. The returned track is `track` with a new float64 `world` (z = 0); computing in float64 makes the caller's dtype irrelevant. Module constant `TRUNK_M = 0.5`.

- [ ] **Step 1: Write the failing tests** in `tests/test_flat.py`

```python
def flat(track):
    body = body_frame(track)
    return flatten(track, body, classify_views(body))

@pytest.mark.parametrize(("yaw", "left", "forward"), [
    (0, 1, 0), (180, -1, 0), (90, 0, 1), (270, 0, -1), (45, 0, 1), (225, 0, -1),
])
def test_axes(yaw, left, forward):
    _, body = flat(synth_walk(yaw_deg=yaw))
    np.testing.assert_array_equal(body.left, np.tile([left, 0, 0], (len(body.left), 1)))
    np.testing.assert_array_equal(body.forward, np.tile([forward, 0, 0], (len(body.left), 1)))

@pytest.mark.parametrize("yaw", [0, 180, 90])
@pytest.mark.parametrize("aspect", [16 / 9, 9 / 16, 1])
@pytest.mark.parametrize("roll", [0, 10, -10])
def test_shape_and_roll_do_not_matter(yaw, aspect, roll):
    plain, _ = flat(synth_walk(yaw_deg=yaw, step_width=0.12, valgus_deg=3))
    turned, _ = flat(synth_walk(yaw_deg=yaw, step_width=0.12, valgus_deg=3, aspect=aspect, roll_deg=roll))
    np.testing.assert_allclose(turned.world, plain.world, atol=1e-9)
```

  Also, each asserting what its name says:
  - `test_centre_and_scale`: mid-hip is `(0, 0, 0)`, mid-shoulder is 0.5 from it, z is 0 everywhere, also when the person is half as large in the picture.
  - `test_each_frame_uses_its_own_tilt`: join the first half of a level walk to the second half of the same walk with `roll_deg=10`. The result equals the level walk's.
  - `test_frame_with_a_hidden_shoulder_or_hip_is_missing`: for each of the four joints, hiding one in frames 10 to 20 makes exactly those frames NaN.
  - `test_other_hidden_joints_stay_hidden_alone`: a NaN ankle leaves the rest of its frame.
  - `test_unknown_view_has_no_axes`: hips missing in 3D for 2 s gives NaN axes in the middle of that stretch.
  - `test_unknown_shape_gives_no_skeleton`: an aspect of NaN, 0 or infinity makes every point NaN, x and y alike, so no step is found.

- [ ] **Step 2: Run them to see them fail, implement, run them again.** Expected: all pass, with no numpy warnings.

- [ ] **Step 3: Commit** `feat: build a flat skeleton from the picture points`

---

### Task 5: Rules version 4 in Python

**Files:**
- Modify: `goata/gait.py`, `goata/flat.py`, `goata/laws.py`, `goata/label.py`, `tests/synth.py`, `tests/make_golden.py`, `tests/fixtures/golden/*`
- Test: `tests/test_gait.py`, `tests/test_laws.py`, `tests/test_golden.py`, `tests/test_rescore.py`, `tests/test_cli.py`, `tests/test_label.py`, `tests/test_pose.py`

**Interfaces:**
- Consumes: `flatten` (Task 4).
- Produces:
  - `detect_events(track, body) -> GaitEvents` keeps its signature but now takes the **flat** track and axes; say so in its docstring. The view needs no extra argument. Where `forward.x` isn't 0, the signal is the ankle's x times `forward.x`, prominence `0.15`. Where `left.x` isn't 0, it is (this ankle's y minus the other's) times `left.x`, prominence `0.03`. Elsewhere each is NaN. Same-foot spacing is `0.6` s within each signal. `_event_frames` gains a `prominence` argument.
  - `step_events(track) -> GaitEvents` in `goata/flat.py`: axes, views, flatten, detect. `label.py` and the tests use it.
  - `Law.flat: bool = False`, the last field. True for `narrow_base`, `knee_bow`, `back_chain`, `heel_away`. Exported in `make_golden.law_table()`.
  - `RULES_VERSION = "4"`, and the views, `experimental` flags and labels of the spec's law table.

- [ ] **Step 1: Write the failing tests.** `walk_measures(track)` returns the measurements of the four flat laws.

```python
# tests/test_gait.py
@pytest.mark.parametrize("fps", [15, 24, 30, 60])
@pytest.mark.parametrize("yaw", [0, 20, 40, 90, 140, 160, 180, 270])
def test_known_contacts_are_found(fps, yaw):
    contacts = step_events(synth_walk(yaw_deg=yaw, fps=fps)).contacts
    assert [c.foot for c in contacts] == ["left", "right"] * 4
    np.testing.assert_allclose([c.t for c in contacts], 0.75 + 0.5 * np.arange(8), atol=1 / fps + 1e-6)

@pytest.mark.parametrize(("start", "end"), [(0, 90), (0, -90), (180, 90), (90, 180), (90, 0), (0, 180)])
@pytest.mark.parametrize("n_steps", range(12, 20))
def test_a_turn_never_counts_a_step_twice(start, end, n_steps):
    contacts = step_events(synth_walk(n_steps=n_steps, yaw_deg=start, turn_to_yaw=end)).contacts
    steps = [round((c.t - 0.75) / 0.5) for c in contacts]
    assert len(steps) == len(set(steps)) >= n_steps - 2
    assert all(c.foot == ("left", "right")[step % 2] for c, step in zip(contacts, steps))

# tests/test_laws.py
def test_broken_depth_changes_nothing():         # yaw 180, knee_forward 0.06, valgus 4
    # hips x 0.6 and heel-to-toe x 0.25 in track.world, as seen from behind
    assert walk_measures(broken) == walk_measures(track)
    assert step_events(broken) == step_events(track)

@pytest.mark.parametrize("walk", [{}, {"step_width": 0.05, "valgus_deg": 5}, {"step_width": 0.2, "valgus_deg": -4}])
def test_front_equals_back(walk):
    front, back = (walk_measures(synth_walk(yaw_deg=yaw, knee_forward=0.06, **walk)) for yaw in (0, 180))
    assert front["narrow_base"] == pytest.approx(back["narrow_base"], abs=1e-3)
    assert front["knee_bow"] == pytest.approx(back["knee_bow"], abs=0.5)     # perspective

@pytest.mark.parametrize(("yaw", "law", "reason"), [
    (0, "back_chain", "no side view"), (0, "head_control", "no side view"),
    (90, "straight_feet", "no front view"), (90, "knee_bow", "no front/back view"),
    (180, "straight_feet", "no front view"), (180, "knee_vs_foot", "no front view"),
    (180, "ankle_collapse", "no front view"), (45, "back_chain", "no side view"),
    (45, "heel_away", "no side view"),
])
def test_view_gates_laws(yaw, law, reason): ...

def test_what_one_sided_walks_get():
    # overall_laws, with knee_forward=0.06
    # yaw 0:   straight_feet, narrow_base, knee_bow, level_columns
    # yaw 180: narrow_base, knee_bow, level_columns, and an overall
    # yaw 90:  back_chain, heel_away, limb_cadence; without wrists only two, and no overall
@pytest.mark.parametrize("aspect", [np.nan, 0.0, np.inf])
def test_no_picture_shape_is_cant_tell(aspect):
    # every law's reason is "picture shape not saved", overall None, n_contacts 0
```

  Also:
  - `test_hovering_at_a_view_boundary_never_doubles_a_step` in `test_gait.py`: take alternate blocks of 10, 20 and 45 frames from two 16-step walks at yaw 20 and 40, then at 50 and 70, then at 140 and 160. No step appears twice and every foot is right. Finding few steps, or none, is fine: fast switching leaves no stretch long enough to read.
  - `test_experimental_labels` in `test_laws.py`: `knee_vs_foot`, `head_control` and `ankle_collapse` are the only experimental laws, with the labels "Knee vs foot (exp)", "Head control (exp)" and "Ankle collapse (exp)".
  - `test_older_walk_keeps_its_hand_labels_without_scores` in `test_rescore.py`: a trusted walk under version 3 without `aspect` rescores to version 4 with every reason `picture shape not saved`, no overall, and its labels unchanged. In the same folder a version-3 walk with a shape gets scores, and one with `aspect` but no `roll` is named in `failures`.

- [ ] **Step 2: Run them to see them fail**, then implement `gait`, `flat.step_events`, `laws` and `label`. In `score_walk`, an aspect that isn't finite and above 0 gives the new reason before any other check. Each law's `MeasureContext` gets the flat track and axes if `law.flat`, else the 3D ones. Events are always the flat ones.

- [ ] **Step 3: Bring the existing tests in line.** A scratch run of this design left all of `test_measures.py` and `test_views.py` passing, with `ctx_for` in `tests/synth.py` changed only to take its events from `step_events`. Expect to change these, and keep what each test's name says:
  - **Hidden or moved joints:** a test that hides a joint in `track.world` hides it in `track.image` too, as `clean` does. Add `hide(track, frames, joints)` to `tests/synth.py` for it. A moved ankle, trunk or side view needs its picture changed too.
  - **`test_gait.py`, hand-made peaks:** build a zero-filled track with `forward = (1, 0, 0)` and `left = 0`, set ankle x, and call `detect_events` directly. Scale heights to the 0.15 prominence. The exact-spacing test becomes 0.6 s (frames 10 and 28 at 30 fps); the too-close and gap tests use 0.5 s.
  - **`test_time_gates_use_actual_variable_frame_intervals`:** with 0.6 s spacing, the 0.499 s and 0.5 s cases can't hold 4 contacts. Assert `n_contacts == 4` only for 0.999 and 1.0.
  - **Hidden shoulders now remove the step timing too.** So `test_body_visibility_…` uses knees and ears; `test_overall_is_weighted` uses `synth_walk(valgus_deg=5)` and weights 2, 1, 1, 1; the two-laws test uses yaw 180 with the knees hidden.
  - **`test_roundoff_stays_float32_for_float32_tracks`:** call `contact_pitch_deg(ctx_for(track))` and expect None, because the picture never sees that foot as a point.
  - **`test_cropped_feet_…`:** a turn may lose up to two steps, so assert 14 to 16 contacts.
  - **Version numbers:** tests that use "4" as a newer version use "5".

- [ ] **Step 4: Regenerate the fixtures.** In `make_golden.py`:
  - `write_track` writes `track.to_arrays()`, still uncompressed; `expected_events` uses `step_events`.
  - New case `"rolled_back"`: `synth_walk(yaw_deg=180, knee_forward=0.06, valgus_deg=3, aspect=9 / 16, roll_deg=8)`. Add it to `REQUIRED_CASES`.
  - In `synth_raw`, every case has `aspect=16 / 9`. `short_gap` also has `roll_deg=5` plus uniform noise of ±0.5° per frame in `roll`, and NaN `roll` in its lost frames.

  Run `uv run python -m tests.make_golden`. `test_golden.py` now requires all six arrays and compares `aspect` and `roll` of the pieces too. Expected contacts: 15 in `turning`, 12 in `raw_short_gap`, 5 and 6 in `raw_long_gap`, 8 in `rolled_back`.

- [ ] **Step 5: Run the full Python suite.** Expected: all pass except `test_swift_records.py`, which Task 6 fixes.

- [ ] **Step 6: Run the acceptance check early.** `uv run python private/liverpool/accept.py` (a few seconds). Expected: seven lines starting with `PASS`. If one fails, stop: the code differs from the approved design. Find out where; don't tune numbers.

- [ ] **Step 7: Commit** `feat: score from the flat picture (rules version 4)`

---

### Task 6: Rules version 4 in Swift

**Files:**
- Create: `Flat.swift`
- Modify: `Gait.swift`, `LawTable.swift`, `Scoring.swift`, `tests/fixtures/swift/*`
- Test: `FlatTests.swift` (new), `GaitTests.swift`, `ScoringTests.swift`, `LawTableTests.swift`

**Interfaces:**
- Consumes: Task 3's `Track`, Task 5's fixtures.
- Produces: `public func flatten(_ track: Track, _ body: BodyFrame, _ views: [String]) -> (track: Track, body: BodyFrame)`; `LawSpec.flat: Bool`; `detectEvents(_:_:)` with Task 5's meaning. A test helper `stepEvents(_ track: Track) -> GaitEvents` in `Fixtures.swift`.

- [ ] **Step 1: Write the failing tests.** `FlatTests`: the axis table, per-frame tilt, centre and scale, hidden shoulder and unknown shape from Task 4, on `goata_front`, `goata_side` and `rolled_back`. Add `rolled_back` to the golden lists in `GaitTests` and `ScoringTests`. `ScoringTests`: `testNoPictureShapeIsCantTell` for NaN, 0 and infinity.

- [ ] **Step 2: Run them to see them fail**, then implement. Keep Python's order of operations: centre x and y, apply the shape, turn, subtract mid-hip, scale.

- [ ] **Step 3: Bring the existing tests in line** by the rules of Task 5 Step 3.

- [ ] **Step 4: Regenerate the Swift sample** as in Task 3 Step 4.

- [ ] **Step 5: Run `swift test`, then the full Python suite.** Expected: all pass, and `git status` is clean apart from this task's files.

- [ ] **Step 6: Compare the two copies on random walks.** In the scratch folder, not the repo: write 300 random `synth_walk` tracks (yaw 0 to 360, half with a turn, 15 to 60 fps, roll ±15°, the three aspects, 2 mm of noise in `world` and 0.002 in `image`) with Python's scores and events. Compare them with Swift through a temporary test. Expected: 0 differences beyond the Global Constraints. Remove the temporary test and report the count.

- [ ] **Step 7: Commit** `feat: port rules version 4 to Swift`

---

### Task 7: Real walks as a permanent test

**Files:**
- Create: `tests/fixtures/liverpool/*.npz` (12 files), `tests/fixtures/liverpool/CREDIT.md`, `tests/test_real_walks.py`

**Interfaces:**
- Consumes: `private/liverpool/raw/*.npz` on the owner's PC: 200 raw skeletons, made with this tool's `extract_raw`, holding the four old arrays. Every clip is 1280×720 on a level tripod.

- [ ] **Step 1: Make the fixtures.** People P20, P30, P40 and P50; from each, `_E3T2_front`, `_E3T2_rear` and `_E1T2_90`. Add `aspect = 1280 / 720` and a zero `roll`, and save `to_arrays()` with `np.savez_compressed` under the same name. Expected: about 1.7 MB in all.

- [ ] **Step 2: Write `CREDIT.md`:** "360 Degree Gait capture: A diverse and multi-modal gait dataset of indoor and outdoor walks acquired using multiple video cameras and sensors", Luke Topham and Wasiq Khan, Liverpool John Moores University, 2022, doi 10.24377/LJMU.d.00000133, https://opendata.ljmu.ac.uk/id/eprint/133, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: 12 clips turned into MediaPipe skeletons; no video is included.

- [ ] **Step 3: Write the tests.** `walk(name)` loads a fixture and returns its longest cleaned piece.

```python
def test_knee_bow_agrees_from_front_and_back():
    gaps = [abs(bow(f"{p}_E3T2_front") - bow(f"{p}_E3T2_rear")) for p in ("P20", "P30", "P40", "P50")]
    assert max(gaps) <= 2.5 and np.mean(gaps) <= 1.2     # 0.98, 0.51, 0.22, 0.62 when written

@pytest.mark.parametrize("person", ["P20", "P30", "P40", "P50"])
def test_side_walks_score_both_side_laws(person):
    laws = score_walk(walk(f"{person}_E1T2_90")).laws
    assert laws["back_chain"].score is not None
    assert laws["heel_away"].measurement > 5             # 3D reads these heel strikes toe-down
    steps = np.diff([c.t for c in step_events(track).contacts])
    assert 90 <= 60 / np.median(steps) <= 135
```

- [ ] **Step 4: Show that the test catches the old fault.** Temporarily set `flat=False` on `knee_bow` and run it. Expected: the first test fails, with gaps of about 6° to 7°. Undo it, run again, and expect a pass.

- [ ] **Step 5: Commit** `test: check front against back on real walks`

---

### Task 8: Documentation, acceptance and build

**Files:**
- Modify: `README.md`, `AGENTS.md`, `.github/workflows/ios.yml`

- [ ] **Step 1: Update the README.** Read each edit against the code, not this plan.
  - **Record a trusted walk:** why the tripod must be level and at about hip height.
  - **Knee and foot arrows:** the knee arrow is grey. Remove green, red, dashed and "loaded".
  - **Train and report:** walks saved before rules version 4 have no picture shape, so after `rescore` every law says "can't tell". Hand labels stay. Walks from the phone must be recorded again; analyse PC clips again.
  - **Walk records and privacy:** the picture's shape and the camera's tilt per frame.
  - **Scoring laws:** the new views, weights and experimental laws; which laws use the picture and which the 3D points; what a front-only, back-only, side-only and L-shaped walk can score, and that overalls of one-sided walks from different sides shouldn't be compared. Head control no longer counts.
  - **iPhone app:** the builds link points to `master`, as the coaching branch is merged; add this branch to the workflow's list of branches. The checklist passed for rules version 3 and hasn't been run for version 4.
  - **On-device checklist:** the 10° roll line covers Level columns, Back chain / stack and Heel away. Remove the red-arrow line.

- [ ] **Step 2: Update AGENTS.md:** the four picture laws and step timing use `goata/flat.py`; MediaPipe's 3D points change with the camera's side, so a new law must be checked front against back; add this design to "Before any work"; the coordinates line also names the flat skeleton; `private/liverpool/accept.py` repeats the check on the owner's PC.

- [ ] **Step 3: Add `2026-12-23-flat-picture`** to `branches` in `.github/workflows/ios.yml`.

- [ ] **Step 4: Check for leftovers.** `git grep -n -i "dashed\|red and\|side/diagonal\|front/back/diagonal" -- README.md AGENTS.md goata ios tests` finds only Limb cadence's views.

- [ ] **Step 5: Run acceptance.**
  1. `uv run python private/liverpool/accept.py`: seven `PASS` lines. Put the numbers in the task report.
  2. Check the whole path from video on fresh downloads. From the repo root, with `S` set to the full path of `private/liverpool`, `UNZ` to `cygpath -m /usr/bin/unzip.exe` and `PYTHONPATH=.`, run `uv run python private/liverpool/fetch.py models/pose_landmarker_full.task fresh 3 2 4`. It fetches 20 clips, checks each and deletes the video. Expected: 0 failed. Every `fresh/*.npz` has the same `world` and `image` as its namesake in `raw/` and `aspect == 1280 / 720`. Then delete `fresh` and `tmp`.

- [ ] **Step 6: Run the full Python suite and `swift test`.** Expected: all pass, and `git status` is clean apart from this task's files.

- [ ] **Step 7: Commit** `docs: describe the flat-picture rules`

- [ ] **Step 8: Stop and ask the owner before pushing.** The push makes the branch public and starts the only build that checks the app code. After a yes: push, wait for all three CI jobs, and fix what fails. Without a yes, report the app code as not compiled.

## Left for the owner

1. Allow the push in Task 8, then install the build and go through the on-device checklist.
2. Record a few L-shaped walks. Turns have only been tested on the synthetic walker.
3. Delete `private/liverpool` when it's no longer wanted.
