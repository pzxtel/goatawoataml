# GoataWoataML coaching rules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score walks the way the owner's friends coach them (knee against foot, bow, stack, ankle collapse, weighted overall), show knee and foot arrows, and bring older saved walks up to date.

**Architecture:** Python stays the reference. New measures land first without being used, then the law table switches to them as rules version 3 and regenerates the golden fixtures. Swift is then ported against those fixtures. Rescoring and the arrows are separate small modules on top.

**Tech Stack:** Python 3.12 through uv (numpy, scipy, OpenCV, matplotlib, pytest); Swift 6 (Foundation and XCTest); SwiftUI; GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-23-coaching-rules-design.md`. Read it first. It holds the reasons; this plan holds the names, files and tests.

## Global Constraints

- Branch: `2026-12-23-coaching-rules`. Commit after every task. **Don't push**: the repo is public, and Task 6 asks the owner first.
- Subagents run on Sonnet (owner's instruction).
- Python runs through uv only. `goata/laws.py` is the only source of thresholds, views, weights and flags. Swift reads them from `tests/fixtures/golden/laws.json`.
- `RULES_VERSION` becomes `"3"` once, in Task 2.
- Swift matches Python within `1e-6` for measurements and scores, and exactly for reasons, labels and events.
- GoataCore imports only `Foundation` (and `XCTest` in tests).
- "Can't tell" over guessing: no measure returns a number when its rule for readable steps isn't met.
- `dataset/` stays skeleton-only: `META_KEYS` doesn't change, and nothing new is written there.
- Blind review shows no scores and no arrows.
- Coordinates: MediaPipe world landmarks, metres, x right, y down, z away from the camera.
- Call the tracked toe "toe", never "second toe".
- Every commit message ends with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

**Full Python suite** (every task that says so). Run these four at the same time, about 15 s instead of 160 s:

```bash
uv run pytest -q tests/test_label.py tests/test_preview.py
uv run pytest -q tests/test_pose.py tests/test_golden.py tests/test_swift_records.py tests/test_synth.py
uv run pytest -q tests/test_cli.py tests/test_gait.py tests/test_laws.py tests/test_measures.py tests/test_record.py tests/test_report.py tests/test_views.py
uv run pytest -q tests/test_model.py
```

Add each new test file to a group: `test_rescore.py` to the third, `test_arrows.py` to the first. Baseline on 2026-12-23: 243 passed, 1 skipped. `swift test` in `ios/GoataCore`: 84 tests, 1 skipped, 0 failures, about 25 s.

## Review Focus

Likely to bite a real user, and easy to miss. Each has a test in the task named.

1. **The knee reads on one foot only** (long trousers, the far leg hidden). Knee vs foot says "can't tell" and doesn't score the good leg alone. Task 1.
2. **The body passes over the foot during a tracking gap.** That step is left out; the frame after the gap isn't used in its place. Task 1.
3. **A turn or a slow camera leaves few frames in a window.** Out-of-view frames never count, and a 15 fps walk still scores. Task 1.
4. **A dataset with a damaged walk, or one scored by a newer tool.** Rescore updates the good walks and names the damaged one. It changes nothing at all if any walk is newer. Task 4.
5. **A person half in the picture.** Arrows appear only for joints that are seen, and disappear when tracking stops. Tasks 5 and 6.

## Files

| File | Change |
|---|---|
| `tests/synth.py` | Knee bend, knee direction and ankle collapse parameters |
| `goata/measures.py` | Three new measures, a shared window helper, the longer loading window |
| `goata/laws.py` | Rules version 3: ten laws, weights, `two_sided`, `missing_reason` |
| `goata/rescore.py` (new) | Version check and `goata rescore` |
| `goata/arrows.py` (new) | Knee and foot arrows for one frame |
| `goata/preview.py`, `goata/label.py`, `goata/analyze.py`, `goata/cli.py`, `goata/report.py` | Use the above |
| `ios/GoataCore/Sources/GoataCore/{Measures,LawTable,Scoring}.swift` | Port of the laws |
| `ios/GoataCore/Sources/GoataCore/Arrows.swift` (new) | Port of the arrows |
| `ios/App/{AppModel,ContentView,StickFigureView}.swift`, `.github/workflows/ios.yml` | Live arrows, branch build |
| `README.md` | Laws, weights, arrows, rescore, close-up clip, checklist |

---

### Task 1: New measures in Python

Adds measures that no law uses yet, so every existing test and fixture stays unchanged.

**Files:**
- Modify: `tests/synth.py`, `goata/measures.py`
- Test: `tests/test_measures.py`, `tests/test_synth.py`

**Interfaces:**
- Produces, in `tests/synth.py`, `synth_walk(..., knee_forward=0.0, knee_out_deg=0.0, ankle_collapse=0.0)`. The new parameters go last.
  - `knee_forward` (metres) moves both knees forward on every frame, and outward by `knee_forward * tan(knee_out_deg)`. This adds to `valgus_deg`.
  - `ankle_collapse` moves the ankle inward by `ankle_collapse * 0.20` m, times `clip((seconds since that foot's last contact - 0.05) / 0.10, 0, 1)`. The knee doesn't follow it.
- Produces, in `goata/measures.py`:
  - `knee_offset(hip, knee, ankle, forward) -> np.ndarray`: all `(F, 3)`. The knee's level offset from the hip-ankle line, taken at the knee's height. NaN rows where a point is missing or the forward bend is under `MIN_KNEE_BEND_DEG = 10.0`.
  - `turn_deg(offset, foot, forward, left, outward) -> np.ndarray`: degrees `offset` points further out than `foot`, on the ground.
  - `knee_vs_foot_deg(ctx)`, `stack_departure_deg(ctx)`, `ankle_collapse_ratio(ctx)`, each `-> float | None`.
  - `_window(ctx, contact, start_s, stop_s) -> np.ndarray`: frame indices.

- [ ] **Step 1: Write the failing tests** in `tests/test_measures.py`

```python
def bent(out, **kwargs):
    return ctx_for(synth_walk(knee_forward=0.06, knee_out_deg=out, **kwargs))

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

@pytest.mark.parametrize(("lean", "knee", "expected"), [
    (0, 0.06, 0), (5, 0.06, 0), (8, 0.06, 0), (-3, 0.06, -3), (11, 0.06, 3),
    (5, 0.12, 3.35), (5, -0.05, -5.92),
])
def test_stack(lean, knee, expected):
    ctx = ctx_for(synth_walk(yaw_deg=90, trunk_lean_deg=lean, knee_forward=knee))
    assert stack_departure_deg(ctx) == pytest.approx(expected, abs=0.02)

@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("collapse", [0, 0.05, 0.10])
def test_ankle_collapse(collapse, fps):
    ctx = ctx_for(synth_walk(ankle_collapse=collapse, fps=fps))
    assert ankle_collapse_ratio(ctx) == pytest.approx(collapse, abs=1e-3)

def test_steady_ankle_offset_is_not_collapse():
    ctx = ctx_for(synth_walk(ankle_drop=0.1, toe_out_deg=20))
    assert ankle_collapse_ratio(ctx) == pytest.approx(0, abs=1e-3)
```

Also add these, each asserting exactly what its name says:
- `test_knee_that_turns_in_after_loading_changes_nothing`: move each knee 0.08 m inward from 0.30 s to 0.50 s after its contacts. The result equals the unchanged walk within `1e-9`.
- `test_knee_vs_foot_needs_both_feet`: all left knees NaN gives None. So does leaving the left foot only one step with 2 or more readable frames.
- `test_knee_step_needs_two_readable_frames`: with all but one loading frame of every left step hidden, the result is None.
- `test_stack_keeps_opposite_faults`: join the first half of a `trunk_lean_deg=-3` walk to the second half of an `11` walk, both with `knee_forward=0.06`. `abs(result)` is about 3, not 0.
- `test_stack_ignores_a_step_whose_passing_is_hidden`: hide the ankle in the three frames around the passing moment of one step, and give that step alone a 20° lean. The result is still 0. Hiding it in more than half the steps gives None.
- `test_windows_ignore_frames_out_of_view`: spoil the knee, foot, ankle and shoulders in frames where `ctx.frames` is False. All three results are unchanged.

Add the three measures to `STEP`, so the existing shared tests for missing samples, chosen contacts and collapsed geometry cover them. In `STEP`'s shared tests use a walk with `knee_forward=0.06`. `test_only_selected_contacts_contribute` keeps one step per foot, which is too few for `knee_vs_foot_deg` and `ankle_collapse_ratio`: give those two their own copy with four contacts, everything later than the fourth step's window set to NaN, and None once a contact is removed.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_measures.py`
Expected: ImportError for `knee_vs_foot_deg`.

- [ ] **Step 3: Add the synth parameters.** Test in `tests/test_synth.py` that hips, heels, toes and contacts don't move when they're set. Then run `uv run python -m tests.make_golden`: `git status --short tests/fixtures` must be empty, which proves the defaults change nothing.

- [ ] **Step 4: Implement the measures**

- `_window`: frames with `contact.t + start_s <= t < contact.t + stop_s`, using the tolerance already in `knee_valgus_deg` on both edges. Cut at the same foot's next toe-off, then keep only `ctx.frames`.
- Forward bend: the signed angle from the thigh to the shank in the (forward, down) plane, `atan2(tf*sd - td*sf, td*sd + tf*sf)`, where `t` is hip to knee, `s` is knee to ankle, `f` is forward and `d` is down. Positive is a normal knee bend.
- `turn_deg`: `_angle(ko*ff - kf*fo, kf*ff + ko*fo)`, where `k` is the offset, `f` the foot, and the second letters are forward and outward.
- `knee_vs_foot_deg`: window 0 to 0.30 s. At least 2 finite frames per step and 2 such steps per foot. Mean of the two feet's means.
- `ankle_collapse_ratio`: per step, mean over 0.15 to 0.30 s minus mean over 0 to 0.05 s of the value `ankle_drop_ratio` uses. At least 1 finite frame in each window and 2 such steps per foot. Mean of the two feet's means.
- `stack_departure_deg`: for each stance from `stance_slices`, the passing frame is the first `i` where the ankle is ahead of mid-hip by more than `_roundoff` at `i - 1`, and isn't at `i`. No such `i`, or one outside `ctx.frames`, makes the step unreadable. Trunk and thigh are `_mean`s over the allowed frames within 0.05 s of it, inclusive. Allowed ranges are `TRUNK_RANGE_DEG = (0.0, 8.0)` and `THIGH_RANGE_DEG = (-2.0, 10.0)`. Combine steps as the design says; `_enough` decides whether enough steps are readable.

- [ ] **Step 5: Run the full Python suite.** Expected: all pass, nothing under `tests/fixtures` changed.

- [ ] **Step 6: Commit** `feat: measure knee direction, stack and ankle collapse`

---

### Task 2: Rules version 3 in Python

**Files:**
- Modify: `goata/laws.py`, `goata/measures.py`, `goata/analyze.py`, `goata/preview.py`, `tests/make_golden.py`, `tests/fixtures/golden/*`
- Test: `tests/test_laws.py`, `tests/test_measures.py`, `tests/test_golden.py`, `tests/test_cli.py`, `tests/test_label.py`, `tests/test_preview.py`

**Interfaces:**
- Consumes: the three measures from Task 1.
- Produces: `Law` with three new fields after `why`: `missing_reason: str = "body not visible"`, `weight: float = 1.0`, `two_sided: bool = False`. `_FOOT_LAWS` is gone. `laws.json` gains `weight` and `two_sided` per law.

The table, in this order. Rows marked "same" keep their current values.

| name | label | measure | goata_at | woata_at | views | step | weight | missing_reason |
|---|---|---|---|---|---|---|---|---|
| `straight_feet` | same | same | same | same | same | same | 2 | feet not visible |
| `narrow_base` | same | same | same | same | same | same | 1 | feet not visible |
| `knee_vs_foot` | Knee vs foot | `knee_vs_foot_deg` | 10 | -10 | front, back | yes | 0.5 | knee direction unclear |
| `knee_bow` | Knee bow | `knee_valgus_deg` | -5 | 5 | front, back | yes | 1 | body not visible |
| `level_columns` | same | same | same | same | same | same | 1 | body not visible |
| `back_chain` | Back chain / stack | `stack_departure_deg` | 0 | 5, `two_sided` | side, diagonal | yes | 2 | body not visible |
| `heel_away` | same | same | same | same | same | same | 1 | feet not visible |
| `limb_cadence` | same | same | same | same | same | same | 0.5 | body not visible |
| `head_control` | same | same | same | same | same | same | 1 | body not visible |
| `ankle_collapse` | Ankle collapse (exp) | `ankle_collapse_ratio` | 0.0 | 0.10 | front, back | yes | experimental | feet not visible |

- [ ] **Step 1: Write the failing tests** in `tests/test_laws.py`

```python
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
```

Update the existing tests to the new names and values. In `test_overall_excludes_experimental_and_covers_goata_extremes`, the good walk is `synth_walk(knee_forward=0.06, knee_out_deg=10, valgus_deg=-5, ankle_collapse=0.1)`; its overall equals the weighted mean of its counted scores. The boundary test at 150 ms becomes 300 ms and covers `knee_valgus_deg` and `knee_vs_foot_deg`.

- [ ] **Step 2: Run them to see them fail.** `uv run pytest -q tests/test_laws.py`. Expected: KeyError `knee_vs_foot`.

- [ ] **Step 3: Implement.**
  - Fill the table. Each `why` says in one sentence that it's a starting guess and where the numbers come from (see the design). `law_score` uses `abs(m)` when `two_sided`. The overall is `sum(weight * score) / sum(weight)`, still behind `MIN_OVERALL_LAWS`.
  - `knee_valgus_deg` uses `_window(ctx, contact, 0, 0.30)`, counting a frame shared by two windows once.
  - Delete `trunk_lean_deg` and `ankle_drop_ratio` with their tests; keep the per-frame ankle offset that `ankle_collapse_ratio` uses.
  - `format_readout`: name column 22 wide instead of 20, for all rows and the overall. "Ankle collapse (exp)" would otherwise touch a score of 100.
  - `_PANEL_HEIGHT = 523`. Test that the last law's reason and the footer don't overlap: `126 + 33 * (len(LAWS) - 1) + 13 < _PANEL_HEIGHT - 43`.
  - `RULES_VERSION = "3"`.

- [ ] **Step 4: Change the golden walks** in `tests/make_golden.py` and `tests/synth.py`, so all four changed laws have real scores between 0 and 100 somewhere:
  - `goata_front` and `goata_side`: add `knee_forward=0.06, knee_out_deg=5`.
  - `woata_front`: add `knee_forward=0.06, ankle_collapse=0.08`.
  - `turning`: `n_steps=16, turn_to_yaw=90, trunk_lean_deg=-2, knee_forward=0.06, knee_out_deg=5, ankle_collapse=0.03`.
  - `synth_raw("noisy")`: `knee_forward=0.06, knee_out_deg=5`.

  Add to `tests/test_golden.py`: in `turning`, each of `knee_vs_foot`, `knee_bow`, `back_chain` and `ankle_collapse` has `0 < score < 100`. In `raw_hidden_feet`, the second piece gives `knee direction unclear`, and `ankle_collapse` gives `feet not visible`.

- [ ] **Step 5: Regenerate and run**

Run: `uv run python -m tests.make_golden`, then the full Python suite.
Expected: everything passes except `tests/test_swift_records.py`, whose sample is still version 2 until Task 3. **Say so in the report.** No other failure is acceptable.

- [ ] **Step 6: Commit** `feat: score coaching rules as rules version 3`

---

### Task 3: Rules version 3 in Swift

**Files:**
- Modify: `ios/GoataCore/Sources/GoataCore/Measures.swift`, `LawTable.swift`, `Scoring.swift`; `tests/fixtures/swift/*` (regenerated)
- Test: `ios/GoataCore/Tests/GoataCoreTests/ScoringTests.swift`, `LawTableTests.swift`

**Interfaces:**
- Consumes: `tests/fixtures/golden/*` from Task 2; the Python measures as the reference.
- Produces: `LawSpec` gains `weight: Double` and `twoSided: Bool`. In `Measures.swift`, for Task 6:
  - `func kneeOffset(hip: SIMD3<Double>, knee: SIMD3<Double>, ankle: SIMD3<Double>, forward: SIMD3<Double>) -> SIMD3<Double>`: all NaN when not readable.
  - `func turnDeg(_ offset: SIMD3<Double>, from foot: SIMD3<Double>, forward: SIMD3<Double>, left: SIMD3<Double>, outward: Double) -> Double`

- [ ] **Step 1: See the golden tests fail.** Run `swift test` in `ios/GoataCore`. Expected: `unknownLaw("knee_vs_foot")`.

- [ ] **Step 2: Port.** `measureByLaw` keys: `knee_vs_foot`, `knee_bow`, `back_chain`, `ankle_collapse` replace `knee_tracking`, `tail_back`, `iabh`. Port the window helper, the measures, `twoSided` and the weighted overall, in the same order of operations as Python. Compare the passing moment against `roundoff`, as Python does, so both pick the same frame. Delete `trunkLeanDeg` and `ankleDropRatio`.

- [ ] **Step 3: Update the hand-written tests** to the new names. `testLoadingStopsBefore150Milliseconds` becomes `testLoadingStopsBefore300Milliseconds`: at 20 fps from contact frame 10, a knee moved in at frame 16 changes nothing and at frame 15 does. Add:
  - `testOverallUsesWeights`: scored laws of weight 2, 1 and 1 with scores 100, 100 and 50 give 87.5. Build it from `goata_front` with shoulders and ears hidden and both knees put on the hip-ankle line.
  - `testBackChainLosesPointsBothWays`: from `goata_side`, with the shoulders put 0.50 m from mid-hip at -3° and then 11° from vertical. The measurements differ in sign, and both score 40 within 0.5.
  - `testHiddenPassingMomentIsNotUsed`: the Swift twin of the Python test in Task 1.

- [ ] **Step 4: Regenerate the Swift sample and run everything**, in this order (bash):

```bash
cd ios/GoataCore
GOATA_WRITE_SWIFT_SAMPLE="$(cygpath -m "$PWD/../../tests/fixtures/swift")" swift test --filter testWriteSample
swift test
```

Then the full Python suite. The sample keeps its fixed ID, so both files in `tests/fixtures/swift` are overwritten.
Expected: Swift and Python both pass completely, including `test_swift_records.py`.

- [ ] **Step 5: Commit** `feat: port rules version 3 to the phone core`

---

### Task 4: Bring older walks up to date

**Files:**
- Create: `goata/rescore.py`, `tests/test_rescore.py`
- Modify: `goata/cli.py`, `goata/label.py`, `goata/report.py`
- Test: `tests/test_cli.py`, `tests/test_label.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `new_record`, `load_record`, `save_meta`, `iter_metas` from `goata/record.py`; `score_walk`, `LAWS`, `RULES_VERSION`.
- Produces:

```python
@dataclass
class Rescored:
    updated: int
    current: int
    relabel: int          # hand-labelled walks that lost a label for a law that no longer exists
    failures: list[str]   # "<id>: <reason>"

def rules_problem(metas: Iterable[dict], dataset: Path) -> str | None
def rescore(dataset: Path) -> Rescored
```

Exact text from `rules_problem`, with the real numbers (use "1 walk was" for one):
- Older: `2 walks were scored with older rules. Run: uv run goata rescore` and, when `dataset` isn't `Path("dataset")`, ` "<dataset>"` after it.
- Newer, which is checked first: `1 walk was scored with newer rules than this tool (3). Update the tool.`

A missing or empty version counts as older. Compare versions as integers.

- [ ] **Step 1: Write the failing tests** in `tests/test_rescore.py`. Make old records by saving a current one, then setting `rules_version = "2"`, deleting `knee_vs_foot` from `laws`, and adding `iabh`, `tail_back` and `knee_tracking` to both `laws` and `labels["laws"]`.
  - `test_auto_walk_gets_fresh_scores_and_labels`: the saved JSON equals `new_record(...)`'s meta for the same track, apart from `id`. The `.npz` bytes are unchanged.
  - `test_hand_labels_survive` for `trusted` and `corrected`: `labels["overall"]` and `labels["laws"]["straight_feet"]` are kept even where they disagree with the rules. The three old names are gone and no rule label is added for the new laws. `trust`, `group` and `source` are kept, and `relabel == 1`.
  - `test_current_walks_are_left_alone`: the file bytes are unchanged, and a second run gives `updated == 0`.
  - `test_newer_walk_stops_everything`: one version `"4"` walk beside a version `"2"` walk raises `ValueError` with the newer text, and no file changes.
  - `test_damaged_walk_is_named_and_the_rest_updated`: once with the `.npz` missing and once with it truncated. The good walk is updated and `failures` has the damaged ID.
  - `test_problem_text`: both messages, one and many walks, default and custom paths; None when all are current or there are none.

- [ ] **Step 2: Run them to see them fail.** Expected: `ModuleNotFoundError: goata.rescore`.

- [ ] **Step 3: Implement.** For each outdated walk, build a fresh meta with `new_record(track, score_walk(track), source, trust, group)`, put the old `id` back, restore the kept labels, and `save_meta`. Catch `OSError`, `ValueError`, `KeyError` and `zipfile.BadZipFile` per walk.

- [ ] **Step 4: Wire it in**, with a CLI test for each:
  - `goata rescore [DATASET]` prints `Rescored 2 walks. 1 was already current.`, then, if `relabel`, `1 hand-labelled walk lost labels for renamed laws. Add them again with: uv run goata label`, then failures on stderr. It exits 1 if anything failed, otherwise 0.
  - `goata label` and `goata train` print the problem on stderr and exit 1 before opening a window, training or writing anything. The check for `label` lives in `run_label_tool`, raising `ValueError`.
  - `goata report` prints the problem as its first line and then the full report. Remove "Re-analyze old videos before comparing" from `build_report`, keeping `Mixed rules versions: 1, 2`.

- [ ] **Step 5: Run the full Python suite.** Expected: all pass.

- [ ] **Step 6: Commit** `feat: rescore walks saved under older rules`

---

### Task 5: Arrows on the PC

**Files:**
- Create: `goata/arrows.py`, `tests/test_arrows.py`
- Modify: `goata/preview.py`, `goata/label.py`
- Test: `tests/test_preview.py`, `tests/test_label.py`

**Interfaces:**
- Consumes: `knee_offset`, `turn_deg` from Task 1.
- Produces:

```python
@dataclass(frozen=True)
class LegArrows:
    foot: str               # "left" or "right"
    toe: np.ndarray | None   # level unit vector from heel to toe
    knee: np.ndarray | None  # level unit vector of the knee's direction; None unless readable
    state: str              # "outside", "inside" or "unloaded"

def leg_arrows(points: np.ndarray, forward: np.ndarray, left: np.ndarray) -> list[LegArrows]
def image_step(direction: np.ndarray) -> np.ndarray   # (x right, y down) in the picture
```

`points` is one frame `(33, 3)`. The list is always left, then right. `image_step(d)` is `(d.x, -0.5 * d.z)`.

State: "unloaded" unless the ankle is lower than the other ankle and ahead of mid-hip, both by more than the measures' roundoff, and both directions are known. Otherwise "outside" when `turn_deg >= -1e-6`, else "inside".

- [ ] **Step 1: Write the failing tests** in `tests/test_arrows.py`, with this helper. Task 6 repeats the same numbers in Swift, so keep them exact.

```python
FORWARD, LEFT = np.array([0.0, 0, -1]), np.array([1.0, 0, 0])

def pose(out_deg=20.0, knee_forward=0.06, ahead=0.10, other_ankle_y=0.80):
    """Facing the camera, left leg loaded. The left foot points straight ahead."""
    p = np.full((33, 3), np.nan)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = (0.10, 0, 0), (-0.10, 0, 0)
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = (0.10, 0.85, -ahead), (-0.10, other_ankle_y, 0.20)
    share = 0.45 / 0.85
    p[lm.LEFT_KNEE] = (0.10 + knee_forward * np.tan(np.radians(out_deg)), 0.45,
                       -ahead * share - knee_forward)
    p[lm.RIGHT_KNEE] = (-0.10, 0.40, 0.02)
    p[lm.LEFT_HEEL], p[lm.LEFT_FOOT_INDEX] = (0.10, 0.90, -0.05), (0.10, 0.90, -0.25)
    p[lm.RIGHT_HEEL], p[lm.RIGHT_FOOT_INDEX] = (-0.10, 0.80, 0.25), (-0.10, 0.90, 0.10)
    return p
```

  Assertions on the left leg:
  - `out_deg` 20, 0 and -20 give "outside", "outside" and "inside". `toe` is `(0, 0, -1)` and `knee` is `(sin 20°, 0, -cos 20°)`, within `1e-9`.
  - `knee_forward=0.02` gives `knee is None` and "unloaded", with `toe` still set.
  - `ahead=-0.05` gives "unloaded", and so does `other_ankle_y=0.95`. `knee` is still set in the second.
  - A missing left heel gives `toe is None` and "unloaded", with `knee` still set. Missing hips give no knee.
  - `image_step` of `(0, 0, -1)`, `(1, 0, 0)` and `(0, 0, 1)` is `(0, 0.5)`, `(1, 0)` and `(0, -0.5)`.

- [ ] **Step 2: Run them to see them fail**, then implement `goata/arrows.py`, reusing the measures' functions.

- [ ] **Step 3: Draw them in the preview.** `_render` takes `arrows: list[LegArrows]`; `show_preview` gets them from `track.world[nearest]` and the walk's `body_frame`. The knee arrow starts at the knee and the foot arrow at the toe, in the image. The length is 0.6 times the image distance from mid-shoulder to mid-hip, before `image_step` shortens it. Skip an arrow whose start or length is NaN. Draw a dark outline like the bones. The foot arrow keeps its leg's colour; the knee arrow is green outside, red and dashed inside, grey when unloaded.

  Tests: with `pose(20)`, `pose(-20)` and `pose(20, ahead=-0.05)`, the picture has green, red or grey pixels to the outside of or below the knee, and none of the other two colours. Along the red arrow there's at least one gap. With no shoulders in the image, nothing is drawn and nothing raises.

- [ ] **Step 4: Draw them in the label tool.** `_skeleton(fig, track, x, width, arrows: bool)`; `_review` passes `not session.blind`. Each arrow is 0.25 m long. The front view uses `(-left · d, -0.5 * forward · d)`; the side and top views use `project`. The same colours and dash as the preview.

  Tests: `test_blind_review_has_no_arrows` runs `_review`'s drawing path for a trusted walk with `knee_forward=0.06` and finds no visible arrow in any view on any frame. A non-blind walk shows a visible knee arrow and foot arrow. On a frame where the knee can't be read, the knee arrow from the previous frame is hidden.

- [ ] **Step 5: Run the full Python suite.** Expected: all pass. Then save one `_render` picture of a synthetic walk as a PNG in the temporary folder and look at it: arrows start on the right joints, and ten laws fit the panel. Put its path in the report.

- [ ] **Step 6: Commit** `feat: show knee and foot arrows on the PC`

---

### Task 6: Arrows on the phone

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/Arrows.swift`, `ios/GoataCore/Tests/GoataCoreTests/ArrowsTests.swift`
- Modify: `ios/App/AppModel.swift`, `ios/App/ContentView.swift`, `ios/App/StickFigureView.swift`, `.github/workflows/ios.yml`

**Interfaces:**
- Consumes: `kneeOffset`, `turnDeg` (Task 3); `level`, `horizontal`, `bodyFrame`.
- Produces:

```swift
public struct LegArrows: Equatable, Sendable {
    public enum State: Sendable { case outside, inside, unloaded }
    public let foot: Foot
    public let toe, knee: SIMD3<Double>?
    public let state: State
}
/// One live frame. Points under 0.5 visibility count as missing. Empty without a pose or gravity.
public func legArrows(
    world: [SIMD3<Double>]?, visibility: [Double]?, gravity: SIMD3<Double>?
) -> [LegArrows]
public func imageStep(_ direction: SIMD3<Double>) -> SIMD2<Double>
```

- [ ] **Step 1: Write the failing tests** in `ArrowsTests.swift`: the pose and every assertion from Task 5 Step 1, with gravity `[0, 1, 0]` and visibility 1. Then:
  - The same pose rolled 10° about z, with gravity rolled the same way, gives the same arrows within `1e-9`.
  - The left knee at visibility 0.4 gives no knee arrow. A NaN visibility does the same.
  - Nil world, nil gravity, or arrays that don't have 33 entries give `[]`.

- [ ] **Step 2: Run them to see them fail** (`swift test --filter ArrowsTests`), then implement. Forward and left come from this one frame's hips. No smoothing: both arrows come straight from joints MediaPipe already smooths in live mode. If they jitter on the phone, that's the follow-up.

- [ ] **Step 3: Wire the app.** `AppModel` publishes `arrows: [LegArrows]`, worked out in `camera.onResult` from the same gravity reading it gives the session, and `[]` in `camera.onStop`. `ContentView` passes it to `StickFigureView(landmarks:imageSize:arrows:)`. The view draws with the preview's rules: start points, 0.6 of the torso length, colours, and `StrokeStyle(dash:)` when red.

- [ ] **Step 4: Add `2026-12-23-coaching-rules`** to `branches` in `.github/workflows/ios.yml`.

- [ ] **Step 5: Run `swift test`.** Expected: all pass. The app itself can't be built on Windows.

- [ ] **Step 6: Commit** `feat: show knee and foot arrows live on the phone`

- [ ] **Step 7: Stop and ask the owner before pushing.** The push makes the branch public and starts the only build that checks the app code. After a yes: push, wait for all three CI jobs, and fix what fails. Without a yes, report the app code as not compiled.

---

### Task 7: README and final check

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the README.** Read each edit against the code, not this plan.
  - **Record a trusted walk:** an optional close-up clip after the main one, only from people who agreed to it. Barefoot, phone near ankle height, feet and lower legs in view, about five steps towards the phone and five away. Name it like `p01-feet.mov`. Keep it with the original videos, outside `dataset/`. Don't run `analyze` on it. It's for a later foot detector.
  - **Analyze and Label:** what the two arrows and three colours mean, that dashed means inside, and that blind review shows none.
  - **Train and report:** replace the "re-analyze the original clips" paragraph with `uv run goata rescore`. Say that it also works for phone walks, that it keeps hand labels except for renamed laws, and to copy `dataset/` first to keep the old scores.
  - **Scoring laws:** the ten laws with their weights, "weighted average" in place of "averages", and "ankle collapse" in place of IABH. Say plainly that the tracker has one ankle point and can't see the inner ankle bone.
  - **iPhone app:** the arrows, and `knee direction unclear` in the list of reasons.
  - **On-device checklist:** "Level columns and Back chain / stack within a few points". Two new lines: the arrows start on the knee and toe and follow the leg; turning a knee inward on purpose while stepping makes its arrow red and dashed.

- [ ] **Step 2: Check for leftovers.** `git grep -n -i "tail.back\|knee.tracking\|iabh\|re-analyz" -- README.md AGENTS.md goata ios tests` finds only the old names in `tests/test_rescore.py`.

- [ ] **Step 3: Run the full Python suite and `swift test`.** Expected: all pass, and `git status` is clean after both.

- [ ] **Step 4: Commit** `docs: describe the coaching rules`

## Left for the owner

1. Allow the push in Task 6, then install the build and go through the on-device checklist.
2. Record two or three trusted clips **before** collecting more, and check how often Knee vs foot says "can't tell". The design's Risks section says what to do if it's often.
