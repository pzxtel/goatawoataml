# GoataWoataML Stage 2 (iPhone app) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A free-to-install iPhone app that scores a walk live, law by law, with the same numbers as the Python `goata` tool, and saves skeleton-only walk records the PC tools read unchanged.

**Architecture:** Python stays the reference: rules version 2 makes its scoring precision-independent, adds a frame-rate gate, and exports the law table and new raw-skeleton fixtures. `ios/GoataCore` is a dependency-free Swift package (scoring port, `.npz` records, levelling, live walk session) built and tested on Windows against those fixtures. `ios/App` is a thin SwiftUI app (camera, MediaPipe, Core Motion, readout) built unsigned on GitHub Actions macOS runners and sideloaded with a free Apple ID.

**Tech Stack:** Python 3.12 via uv (numpy, scipy, pytest); Swift 6 toolchain on Windows and Linux (Foundation and XCTest only); SwiftUI, AVFoundation, Core Motion; MediaPipe Tasks Vision for iOS via CocoaPods; XcodeGen; GitHub Actions; AltStore or Sideloadly.

**Spec:** `docs/superpowers/specs/2026-12-18-gait-analyzer-stage2-design.md` (read it first), building on `docs/superpowers/specs/2026-12-09-gait-analyzer-design.md`.

## Global Constraints

- Branch: `2026-12-18-gait-analyzer-stage2` (already contains Stage 1). Commit after every task; push only where a task says so.
- Python runs through uv only: `uv run pytest`, `uv run python -m tests.make_golden`.
- `goata/laws.py` is the single source of truth for thresholds, view lists, the experimental flag and gate constants. Swift reads them from `tests/fixtures/golden/laws.json`, never from hand-copied numbers.
- Any change that alters golden-fixture output bumps `RULES_VERSION` and regenerates fixtures. This plan sets `RULES_VERSION = "2"` once, in Task 1.
- Swift parity: measurements and scores within `1e-6` absolute of Python; reasons, labels, `views_seen`, `n_contacts`, contact and toe-off frames exactly equal.
- GoataCore imports only `Foundation` (and `XCTest` in tests). No Accelerate, UIKit, AVFoundation, CoreMotion or zlib in GoataCore.
- Records: `<id>.npz` holds `t` float64 (F), `world` float32 (F×33×3), `image` float32 (F×33×2), `visibility` float32 (F×33); zip entry timestamps 1980-01-01 00:00. `<id>.json` holds exactly the Stage 1 `META_KEYS`; live records use `source "live"`, `trust "auto"`, `group ""`. Missing numbers are JSON `null`, never omitted.
- Privacy: the app never saves, uploads or streams frames, photos, faces, location, capture time or device name. Nothing but records is written to disk.
- No identification of anyone, ever.
- Coordinates: MediaPipe world landmarks, metres, origin mid-hip, x right, y down, z away from the camera; on the phone, levelled so y is true down.
- Pose model: Pose Landmarker **full**, `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`, downloaded at build time, never committed.
- Devices: one arm64 build for every iPhone MediaPipe Tasks Vision supports; deployment target = that MediaPipe release's minimum iOS.
- CI pins its macOS runner image label and Xcode version explicitly (no `macos-latest`) and runs monthly.

## Review Focus

1. **A walk with tracking dropouts** (person half out of frame, occluded, walks behind something): live records must equal what `clean()` would make of the same raw skeleton, with short gaps bridged and long gaps splitting the walk, never a crash. Pinned by `testSessionMatchesCleanOnRawFixtures` (Task 8) and the raw fixtures (Task 2).
2. **Phone held tilted or in landscape**: levelling must use the orientation the image was given in, or tilt-sensitive laws silently go wrong. Pinned by `testGravityInCameraFrameAllOrientations` and `testLevelUndoesRoll` (Task 7), and the on-device tilt check (Task 11).
3. **Slow or older iPhone** (pose rate under 15 fps): every law must say `can't tell` (`"frame rate too low"`), not score coarse contacts. Pinned by `test_low_frame_rate_is_cant_tell` (Task 1) and the `raw_low_fps` fixture (Task 2).
4. **Records with missing numbers**: a law that can't tell must be written as JSON `null` (Swift's encoder omits nils by default), or Python's `load_record`/`save_meta` key check fails. Pinned by `test_swift_written_record_loads_and_rescores` (Task 7).
5. **App killed or backgrounded mid-walk**: the walk so far is finished and saved, not lost; a record file is never half written. Pinned by `testFinishFlushesOpenWalk` (Task 8) and atomic writes in `saveRecord` (Task 7).

---

### Task 1: Rules version 2 (precision-independent scoring, frame-rate gate)

**Files:**
- Modify: `goata/laws.py`, `goata/measures.py`, `AGENTS.md`
- Modify (regenerated): `tests/fixtures/golden/*`
- Test: `tests/test_laws.py`, `tests/test_measures.py`

**Interfaces:**
- Produces: `laws.MIN_FPS = 15`; `laws.RULES_VERSION = "2"`; `score_walk(track)` scores a float64 copy of `track.world`/`track.image` whatever their dtype; `measures._roundoff(ctx)` returns the constant `8 * np.finfo(np.float32).eps`; reason string `"frame rate too low"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_laws.py`:

```python
def test_low_frame_rate_is_cant_tell():
    s = score_walk(synth_walk(fps=14))
    assert all(r.score is None and r.reason == "frame rate too low" for r in s.laws.values())
    assert s.overall is None

def test_fifteen_fps_passes_the_gate():
    s = score_walk(synth_walk(fps=15))
    assert all(r.reason != "frame rate too low" for r in s.laws.values())

def test_view_gate_precedes_frame_rate_gate():
    s = score_walk(synth_walk(fps=14, yaw_deg=90))
    assert s.laws["narrow_base"].reason == "no front/back view"

def test_float32_and_float64_tracks_score_identically():
    t64 = synth_walk()
    t32 = Track(t64.t, t64.world.astype(np.float32), t64.image.astype(np.float32), t64.visibility.astype(np.float32))
    t32_as_64 = Track(t64.t, t32.world.astype(float), t32.image.astype(float), t32.visibility.astype(float))
    a, b = score_walk(t32), score_walk(t32_as_64)
    for name in a.laws:
        assert a.laws[name].measurement == b.laws[name].measurement
        assert a.laws[name].score == b.laws[name].score
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_laws.py -k "frame_rate or fifteen or float32" -v`
Expected: FAIL (no frame-rate gate; float32 path differs or `_roundoff` differs).

- [ ] **Step 3: Implement**
  - `laws.py`: `RULES_VERSION = "2"`, `MIN_FPS = 15`. In `score_walk`, first replace the track with `Track(track.t, track.world.astype(np.float64), track.image.astype(np.float64), track.visibility.astype(np.float64))`. In the per-law chain, after the `no … view` branch add `elif track.fps < MIN_FPS: reason = "frame rate too low"` (a NaN fps does not trip it, so 0- and 1-frame tracks keep their current reasons).
  - `measures.py`: `_roundoff` returns `8 * float(np.finfo(np.float32).eps)` with the comment `# Landmarks carry float32 precision whatever the array dtype.`
  - `AGENTS.md`, guardrail on `laws.py`: append "Any other change that alters golden-fixture output (cleaning, gait, views, measures) also bumps `RULES_VERSION`."

- [ ] **Step 4: Regenerate fixtures and run the whole suite**

Run: `uv run python -m tests.make_golden; uv run pytest`
Expected: all pass (opt-in video test skipped). `git diff --stat tests/fixtures` shows the JSON files changed (version 2); if any measurement moved by more than 1e-9, say so in the commit message.

- [ ] **Step 5: Commit**

```bash
git add goata/laws.py goata/measures.py AGENTS.md tests/test_laws.py tests/fixtures/golden
git commit -m "feat: rules v2 with precision-independent scoring and frame-rate gate"
```

---

### Task 2: Fixtures for the port (law table, events, raw skeletons)

**Files:**
- Modify: `tests/make_golden.py`, `tests/test_golden.py`, `tests/synth.py`
- Create (generated): `tests/fixtures/golden/laws.json`, `tests/fixtures/golden/raw_*.npz|json`, `tests/fixtures/golden/raw_*_piece*.npz`

**Interfaces:**
- Produces `laws.json`:

```json
{
  "rules_version": "2",
  "views": ["front", "back", "side", "diagonal"],
  "min_contacts": 4, "min_contacts_per_foot": 2,
  "min_frame_law_seconds": 1.0, "min_view_seconds": 0.5,
  "min_overall_laws": 3, "min_fps": 15,
  "law_goata_score": 50, "overall_goata_score": 65, "overall_woata_score": 35,
  "laws": [
    {"name": "straight_feet", "label": "Straight feet", "goata_at": 7, "woata_at": 20,
     "views": ["front", "back", "diagonal"], "step_based": true, "experimental": false,
     "unit": "deg", "missing_reason": "feet not visible"}
  ]
}
```
  (every law in `LAWS` order; `missing_reason` is `"feet not visible"` for `_FOOT_LAWS`, else `"body not visible"`).
- Each cleaned-case JSON (`goata_front.json` etc.) gains `"contacts": [[frame, "left"|"right"], …]` and `"toe_offs": [...]`, from `detect_events(track, body_frame(track))` in frame order.
- Each raw case `raw_<case>.npz` holds the raw float32 `world`, `image`, `visibility` and float64 `t`; `raw_<case>.json` holds `{"rules_version", "pieces": [{"start", "stop", "contacts", "toe_offs", "laws": {...}, "overall"}]}` where `start/stop` index the de-duplicated, sorted raw frames; `raw_<case>_piece<k>.npz` holds `clean()`'s k-th output arrays.
- All fixture `.npz` files are written with `np.savez` (uncompressed).
- `tests/synth.py` gains `synth_raw(case: str) -> Track` producing float32 raw tracks with a fixed `np.random.default_rng(0)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_golden.py`:
  - `test_laws_json_is_current`: regenerating the table from `LAWS` and the constants equals the file's parsed contents.
  - `test_golden_events`: for each cleaned case, contacts and toe-offs equal the JSON lists.
  - `test_raw_cases_clean_and_score`: for each `raw_*.json`, `clean(raw)` gives the listed number of pieces, each piece's arrays equal `raw_<case>_piece<k>.npz` exactly (`np.array_equal(..., equal_nan=True)`), and its scores match like `test_golden_scores`.
  - `test_fixtures_are_uncompressed`: every `zipfile.ZipFile(p).infolist()` entry in the golden folder has `compress_type == zipfile.ZIP_STORED`.
  - `REQUIRED_RAW = {"raw_noisy", "raw_short_gap", "raw_long_gap", "raw_dup_vfr", "raw_low_fps"}` all exist.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_golden.py -v`
Expected: FAIL (missing `laws.json`, raw fixtures, event keys; compressed fixtures).

- [ ] **Step 3: Implement `synth_raw` and extend `make_golden.main()`**
  Raw cases, all `synth_walk` output cast to float32, then:
  - `raw_noisy`: Gaussian noise σ 0.005 m on world, σ 0.002 on image; visibility 0.9; left heel and toe visibility 0.3 on frames 30–44; both feet' image y set to 1.05 on frames 60–69.
  - `raw_short_gap`: `n_steps=12`; both hips NaN (world, image, visibility) for 0.2 s starting at t = 2.0 (bridged).
  - `raw_long_gap`: `n_steps=16`; hips NaN for 0.5 s at t = 1.2 (the 1.2 s head is dropped as under 2 s) and for 0.5 s at t = 5.0 (splits the rest into two pieces).
  - `raw_dup_vfr`: timestamps jittered ±20 % of the frame interval (sorted), and frames 40 and 80 duplicated with the duplicate's hips NaN.
  - `raw_low_fps`: `synth_walk(fps=12)`.

- [ ] **Step 4: Regenerate and run**

Run: `uv run python -m tests.make_golden; uv run pytest`
Expected: all pass. `raw_long_gap.json` has 2 pieces; `raw_low_fps.json` reasons are all `"frame rate too low"`.

- [ ] **Step 5: Commit**

```bash
git add tests/make_golden.py tests/test_golden.py tests/synth.py tests/fixtures/golden
git commit -m "test: law table, event and raw-skeleton fixtures for the phone port"
```

---

### Task 3: GoataCore package, `.npz` I/O and the law table

**Files:**
- Create: `ios/GoataCore/Package.swift`, `ios/GoataCore/Sources/GoataCore/{Track.swift, NPZ.swift, LawTable.swift}`, `ios/GoataCore/Tests/GoataCoreTests/{Fixtures.swift, NPZTests.swift, LawTableTests.swift}`
- Modify: `.gitignore` (add `ios/GoataCore/.build/`)

**Interfaces:**
- Produces:

```swift
public enum Landmark { public static let count = 33, nose = 0, leftEar = 7, rightEar = 8,
  leftShoulder = 11, rightShoulder = 12, leftWrist = 15, rightWrist = 16, leftHip = 23,
  rightHip = 24, leftKnee = 25, rightKnee = 26, leftAnkle = 27, rightAnkle = 28,
  leftHeel = 29, rightHeel = 30, leftFootIndex = 31, rightFootIndex = 32 }
public let up = SIMD3<Double>(0, -1, 0)

public struct Track: Equatable {            // NaN marks missing values
  public var t: [Double]                    // F seconds
  public var world: [[SIMD3<Double>]]       // F × 33 metres
  public var image: [[SIMD2<Double>]]       // F × 33 normalized
  public var visibility: [[Double]]         // F × 33
  public init(t:world:image:visibility:)
  public var count: Int { get }
  public var fps: Double { get }            // median of 1/diff(t) (mean of the two middles if even), NaN if count < 2
  public var duration: Double { get }
  public func slice(_ r: Range<Int>) -> Track
}

public struct NDArray { public var shape: [Int]; public var values: [Double]; public var dtype: DType }
public enum DType: String { case f4 = "<f4", f8 = "<f8" }
public enum NPZ {
  public static func read(_ url: URL) throws -> [String: NDArray]      // stored entries, zip64 extras
  public static func write(_ arrays: [(String, NDArray)], to url: URL) throws  // stored, 1980 timestamps
}
public extension Track { init(npz: [String: NDArray]) throws; func npzArrays() -> [(String, NDArray)] }

public struct LawSpec: Decodable { public let name, label, unit, missingReason: String
  public let goataAt, woataAt: Double; public let views: [String]; public let stepBased, experimental: Bool }
public struct LawTable: Decodable { public let rulesVersion: String; public let views: [String]
  public let minContacts, minContactsPerFoot, minOverallLaws: Int
  public let minFrameLawSeconds, minViewSeconds, minFps, lawGoataScore, overallGoataScore, overallWoataScore: Double
  public let laws: [LawSpec]
  public static func load(_ url: URL) throws -> LawTable }   // snake_case keys
```
- Test helper `Fixtures.golden: URL` resolves `tests/fixtures/golden` from `#filePath`.

- [ ] **Step 1: Install and check the Swift toolchain**

Run (PowerShell): `winget install --id Swift.Toolchain -e` (add the Visual Studio "Desktop development with C++" workload if the installer asks), then a new shell: `swift --version`
Expected: Swift 6.x for `x86_64-unknown-windows-msvc`.

- [ ] **Step 2: Write the failing tests**
  - `testReadsGoldenNpz`: `goata_front.npz` has keys `t, world, image, visibility`; `world.shape == [F, 33, 3]`; `t.dtype == .f8`.
  - `testRoundTripKeepsDtypeShapeAndNaN`: write a `[2,33,3]` f4 array containing NaN and a `[2]` f8 array, read back equal (NaN-aware).
  - `testWrittenZipHas1980Timestamps`: bytes 10–13 of every local header are `00 00 21 00` (DOS time 0, date 1980-01-01).
  - `testLoadsLawTable`: 9 laws, first `straight_feet` with `goataAt == 7`, `rulesVersion == "2"`, `minFps == 15`.
  - `testTrackFpsUsesMedian`: t `[0, 0.1, 0.2, 0.25, 1.25]` gives fps `7.5` (median of `[10, 10, 20, 1]`).

- [ ] **Step 3: Run to see them fail**

Run: `cd ios/GoataCore; swift test`
Expected: compile failure (types missing).

- [ ] **Step 4: Implement.** `Package.swift`: tools version 6.0, one library `GoataCore`, one test target, platforms `.iOS(.v15), .macOS(.v13)`. NPZ reading walks the central directory (handle the zip64 end record and zip64 extra field, which `np.savez` writes), then skips each local header (`30 + nameLen + extraLen`). `.npy`: magic `\x93NUMPY`, versions 1.0–3.0, parse `descr`, `fortran_order` (must be False) and `shape` from the header dict; write version 1.0 with the header padded with spaces and `\n` to a 64-byte multiple. CRC-32 is a 256-entry table (polynomial `0xEDB88320`).

- [ ] **Step 5: Run tests**

Run: `swift test`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add ios/GoataCore .gitignore
git commit -m "feat: GoataCore package with npz I/O and the law table"
```

---

### Task 4: Port `clean`

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/Clean.swift`, `ios/GoataCore/Tests/GoataCoreTests/CleanTests.swift`

**Interfaces:**
- Consumes: `Track`, `NPZ`, `Fixtures.golden`.
- Produces: `public func clean(_ raw: Track, minVis: Double = 0.5, maxGapS: Double = 0.25, smoothS: Double = 0.1, minLenS: Double = 2.0) -> [Track]` and `public func hipsTracked(_ raw: Track, frame: Int, minVis: Double = 0.5) -> Bool` (both hips pass the same visibility, on-image and finite-world test `clean` uses).

- [ ] **Step 1: Write the failing test** `testCleanMatchesRawFixtures`: for every `raw_*.json`, `clean(raw)` returns `pieces.count` tracks whose `t`, `world`, `image`, `visibility` equal `raw_<case>_piece<k>.npz` **exactly** (NaN equals NaN). Plus `testEmptyTrackGivesNoPieces`.

- [ ] **Step 2: Run to see it fail.** `swift test --filter CleanTests` → compile failure.

- [ ] **Step 3: Implement**, line by line from `goata/pose.py:clean` and `_smooth`: masking (visibility ≥ `minVis`, image within [0, 1] on both axes, finite world), duplicate-timestamp de-duplication preferring a tracked row (stable order by `(t, missing)`), the `4 × spacing(max(1, |t0|, |tN|))` tolerance (`Double.ulpOfOne`-based `spacing` = `x.ulp`), gap bridging by linear interpolation only where values are NaN, splitting, dropping pieces under `minLenS - tolerance`, and the windowed mean with `searchsorted` `left`/`right` semantics. Store every output world/image value as `Double(Float(x))` and keep visibility unchanged: numpy keeps these arrays float32.

- [ ] **Step 4: Run tests.** `swift test` → all pass.

- [ ] **Step 5: Commit** `git add ios/GoataCore; git commit -m "feat: port skeleton cleaning to Swift"`

---

### Task 5: Port gait events

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/{Gait.swift, FindPeaks.swift}`, `ios/GoataCore/Tests/GoataCoreTests/GaitTests.swift`

**Interfaces:**
- Produces:

```swift
public struct BodyFrame { public var forward: [SIMD3<Double>]; public var left: [SIMD3<Double>] }
public enum Foot: String { case left, right }
public struct Contact: Equatable { public let frame: Int; public let foot: Foot; public let t: Double }
public struct GaitEvents { public var contacts: [Contact]; public var toeOffs: [Contact] }
public func horizontal(_ v: SIMD3<Double>) -> SIMD3<Double>      // NaN when undefined
public func bodyFrame(_ track: Track) -> BodyFrame
public func detectEvents(_ track: Track, _ body: BodyFrame) -> GaitEvents
public func stanceSlices(_ events: GaitEvents, foot: Foot, nFrames: Int, fps: Double) -> [Range<Int>]
func findPeaks(_ x: [Double], prominence: Double? = nil, distance: Double? = nil) -> [Int]
func framesFor(seconds: Double, fps: Double) -> Double            // round(seconds*fps, 9)
```

- [ ] **Step 1: Write the failing tests.** `findPeaks` against scipy 1.18 outputs:

```swift
XCTAssertEqual(findPeaks([0,1,0,2,0,3,0]), [1,3,5])
XCTAssertEqual(findPeaks([0,1,1,0]), [1])                 // even plateau: lower middle
XCTAssertEqual(findPeaks([0,2,2,2,0]), [2])
XCTAssertEqual(findPeaks([3,1,2,1,3]), [2])               // edges are never peaks
XCTAssertEqual(findPeaks([0,1,0.98,1.2,0,0.04,0], prominence: 0.05), [3])
XCTAssertEqual(findPeaks([0,5,0,4,0,6,0,1,0], distance: 3), [1,5])
XCTAssertEqual(findPeaks([0,5,0,4,0,6,0], distance: 2.0000000001), [1,5])  // distance is ceiled
XCTAssertEqual(findPeaks([-.infinity,1,-.infinity,-.infinity,2,-.infinity], distance: 2), [1,4])
```
  and `testEventsMatchFixtures`: contacts and toe-offs (frame and foot) equal the JSON lists for the four cleaned cases and every raw piece.

- [ ] **Step 2: Run to see them fail.** `swift test --filter GaitTests` → compile failure.

- [ ] **Step 3: Implement**, from `goata/gait.py`. `bodyFrame`: the half-second window is a zero-padded centred sum (`convolve1d` with `mode="constant"`: `[1,2,3,4,5]` with a 3-wide window gives `[3,6,9,12,9]`) of `nan_to_num(horizontal(v))`. `findPeaks` follows scipy: local maxima with plateaus at `(left + right) / 2` rounded down; prominence with no window (walk outward until a strictly higher sample or the edge, base = the higher of the two side minima); distance as `ceil(distance)`, keeping peaks in descending height order and, between equal heights, the later index first. `_event_frames` and `detect_events` as in Python, with contacts and toe-offs sorted by frame (stable).

- [ ] **Step 4: Run tests.** `swift test` → all pass.

- [ ] **Step 5: Commit** `git add ios/GoataCore; git commit -m "feat: port gait events and peak finding to Swift"`

---

### Task 6: Port views, measurements and scoring

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/{Views.swift, Measures.swift, Scoring.swift}`, `ios/GoataCore/Tests/GoataCoreTests/ScoringTests.swift`

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces:

```swift
public func yawDeg(_ body: BodyFrame) -> [Double]
public func classifyViews(_ body: BodyFrame) -> [String]       // "" when unknown
struct MeasureContext { let track: Track; let body: BodyFrame; let events: GaitEvents
  let frames: [Bool]; let contacts: [Contact] }
let measureByLaw: [String: (MeasureContext) -> Double?]        // the nine Python measures, keyed by law name
public struct LawResult: Equatable { public let name: String; public let measurement: Double?
  public let score: Double?; public let reason: String? }
public struct WalkScores { public let laws: [LawResult]       // in law-table order
  public let overall: Double?; public let overallLaws: [String]
  public let nContacts: Int; public let viewsSeen: [String] }
public func scoreWalk(_ track: Track, table: LawTable) -> WalkScores
public func lawLabel(_ score: Double?, table: LawTable) -> String          // "goata"/"woata"/"cant_tell"
public func overallLabel(_ score: Double?, table: LawTable) -> String?     // "goata"/"woata"/"borderline"/nil
public enum ScoringError: Error { case unknownLaw(String) }
public func validate(_ table: LawTable) throws                  // every law name has a measure
```

- [ ] **Step 1: Write the failing tests**
  - `testGoldenScores`: for the four cleaned cases, every law's measurement and score within `1e-6`, reasons equal, overall within `1e-6`.
  - `testRawPieceScores`: the same for every raw piece (pieces from the fixture `.npz`, not from Swift `clean`, so failures point here).
  - `testRawLowFpsReasons`: every reason is `"frame rate too low"`.
  - `testUnknownLawIsAnError`: a table with a law named `"made_up"` makes `validate` throw `ScoringError.unknownLaw("made_up")`.
  - `testLabels`: `lawLabel(50) == "goata"`, `lawLabel(49.9) == "woata"`, `lawLabel(nil) == "cant_tell"`, `overallLabel(65) == "goata"`, `overallLabel(35) == "woata"`, `overallLabel(50) == "borderline"`.

- [ ] **Step 2: Run to see them fail.** `swift test --filter ScoringTests` → compile failure.

- [ ] **Step 3: Implement** from `goata/views.py`, `goata/measures.py` and `goata/laws.py:score_walk`, with the gate order: view, frame rate, contact count, per-law enough-steps or enough-time, measurement. Numpy helpers needed: `mean`, population `var`, `ptp`, `corrcoef`, `hypot`, `atan2` in degrees, and `searchsorted` (left) for the 0.15 s knee window. `_roundoff` is the constant `8 * Double(Float.ulpOfOne)`. Per-law values (thresholds, views, flags, `missingReason`) come only from `LawTable`.

- [ ] **Step 4: Run tests.** `swift test` → all pass.

- [ ] **Step 5: Commit** `git add ios/GoataCore; git commit -m "feat: port views, measurements and law scoring to Swift"`

---

### Task 7: Records, levelling and orientation

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/{Record.swift, Level.swift}`, `ios/GoataCore/Tests/GoataCoreTests/{RecordTests.swift, LevelTests.swift}`, `tests/test_swift_records.py`
- Create (generated by a Swift test, committed): `tests/fixtures/swift/<id>.npz`, `tests/fixtures/swift/<id>.json`

**Interfaces:**
- Produces:

```swift
public struct RecordMeta: Encodable { /* exactly META_KEYS: id, fps, duration_s, n_contacts,
  views_seen, source, trust, group, rules_version, laws{name:{measurement,score,reason}},
  overall, overall_laws, labels{laws{name:label}, overall} — encode(to:) writes nil as null */ }
public func newRecordMeta(track: Track, scores: WalkScores, table: LawTable,
                          id: String = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()) -> RecordMeta
public func saveRecord(_ track: Track, _ meta: RecordMeta, dataset: URL) throws   // npz then json, each via temp file + rename

public enum ImageUp { case deviceTop, deviceBottom, deviceLeft, deviceRight }   // device edge at the top of the image given to MediaPipe
public func gravityInCameraFrame(_ deviceGravity: SIMD3<Double>, imageUp: ImageUp) -> SIMD3<Double>
public func level(_ points: [SIMD3<Double>], gravity: SIMD3<Double>) -> [SIMD3<Double>]?   // nil if gravity is zero or non-finite
```
  `gravityInCameraFrame` (back camera; Core Motion device axes x right, y top, z out of the screen): with image-up `u` and image-right `r` in device axes (`deviceTop`: u=(0,1,0), r=(1,0,0); `deviceBottom`: u=(0,−1,0), r=(−1,0,0); `deviceLeft`: u=(−1,0,0), r=(0,1,0); `deviceRight`: u=(1,0,0), r=(0,−1,0)), return `(g·r, −g·u, −g.z)`. `level` applies the smallest rotation taking normalized gravity to (0, 1, 0) (Rodrigues; 180° about x when antiparallel).

- [ ] **Step 1: Write the failing tests**
  - `testGravityInCameraFrameAllOrientations`: a phone held still with each edge up (device gravity `(0,−1,0)`, `(0,1,0)`, `(1,0,0)`, `(−1,0,0)` for `deviceTop`, `deviceBottom`, `deviceLeft`, `deviceRight`) maps to `(0, 1, 0)` within 1e-12.
  - `testLevelUndoesRoll`: points rotated 10° about z with gravity rotated the same way come back to the originals within 1e-12; `level(p, gravity: (0,1,0)) == p` exactly; `level(p, gravity: .zero) == nil`.
  - `testLevelAddsNoTurn`: with the phone pitched 10° about x, a room-horizontal vector pointing straight away from the camera levels to `(0, 0, 1)` within 1e-12 (no x component: levelling never turns the walker about the vertical).
  - `testRecordMetaKeysAndNulls`: encoded JSON has exactly the 13 `META_KEYS`; a can't-tell law encodes `"measurement": null, "score": null`; `labels.laws` has every law.
  - `testWriteSample` (runs only when env `GOATA_WRITE_SWIFT_SAMPLE` is a directory): score the `raw_noisy` piece 0 fixture and save it as a record there.
- [ ] **Step 2: Write the failing Python test** `tests/test_swift_records.py::test_swift_written_record_loads_and_rescores`: `load_record(tests/fixtures/swift, id)` works, `meta.keys() == META_KEYS`, `world.dtype == float32`, `t.dtype == float64`, `source == "live"`, `trust == "auto"`, and `score_walk(track)` matches the stored laws and overall within 1e-6.
- [ ] **Step 3: Run to see them fail.** `swift test --filter "RecordTests|LevelTests"` → compile failure; `uv run pytest tests/test_swift_records.py` → FAIL (no sample).
- [ ] **Step 4: Implement**, then generate the sample: `$env:GOATA_WRITE_SWIFT_SAMPLE="$PWD\..\..\tests\fixtures\swift"; swift test --filter testWriteSample` (from `ios/GoataCore`).
- [ ] **Step 5: Run both suites.** `swift test` and `uv run pytest` → all pass.
- [ ] **Step 6: Commit** `git add ios/GoataCore tests/test_swift_records.py tests/fixtures/swift; git commit -m "feat: Swift walk records, levelling and orientation mapping"`

---

### Task 8: Live walk session

**Files:**
- Create: `ios/GoataCore/Sources/GoataCore/WalkSession.swift`, `ios/GoataCore/Tests/GoataCoreTests/WalkSessionTests.swift`

**Interfaces:**
- Consumes: `clean`, `hipsTracked`, `scoreWalk`, `level`.
- Produces:

```swift
public struct PoseFrame { public let t: Double
  public let world: [SIMD3<Double>]?; public let image: [SIMD2<Double>]?; public let visibility: [Double]?  // nil = no person
  public let gravity: SIMD3<Double>? }                                   // camera frame; nil = unknown
public struct FinishedWalk { public let track: Track; public let scores: WalkScores }
public enum SessionEvent { case readout(WalkScores?)                      // nil = tracking, not enough walk yet
                          case finished([FinishedWalk]) }
public final class WalkSession {
  public init(table: LawTable, readoutInterval: Double = 1.0, maxGapS: Double = 0.25)
  public func add(_ frame: PoseFrame) -> [SessionEvent]
  public func finish() -> [FinishedWalk]                                  // flush the open walk (backgrounding)
}
```
  Behaviour: a frame without a person or without gravity is buffered as missing (NaN). World points are `level`led, then rounded through `Float` (as float32 storage would). A walk opens on the first frame where `hipsTracked`; while open, every frame is buffered; once `t − (t of the first frame of the current missing run) > maxGapS` (with `clean`'s tolerance), the walk closes: `clean(buffer)` pieces are scored and returned in `.finished`, and the buffer resets. While open, at most one `.readout` per `readoutInterval`, scoring the last piece of `clean(buffer)` (nil if none).

- [ ] **Step 1: Write the failing tests**
  - `testSessionMatchesCleanOnRawFixtures`: feed each raw fixture frame by frame (gravity `(0,1,0)`), then 0.3 s of empty frames at the fixture's frame interval; the concatenated finished walks equal `clean(raw)` exactly, and their scores equal `scoreWalk` of each piece.
  - `testReadoutsAtMostOncePerInterval`: over a 6 s walk at 30 fps, readouts arrive 5 or 6 times, 1 s apart at least, and the first readouts before 2 s of walk are `nil`.
  - `testMissingGravityMeansMissingFrame`: frames with `gravity: nil` behave like frames with no person.
  - `testFinishFlushesOpenWalk`: `finish()` mid-walk returns the walk so far (one piece for a 3 s walk); a second `finish()` returns `[]`.

- [ ] **Step 2: Run to see them fail.** `swift test --filter WalkSessionTests` → compile failure.
- [ ] **Step 3: Implement** `WalkSession`. shortcut comment on readout: `// shortcut: rescoring is O(walk length) each second; cap to a trailing window if long walks lag`.
- [ ] **Step 4: Run tests.** `swift test` → all pass.
- [ ] **Step 5: Commit** `git add ios/GoataCore; git commit -m "feat: live walk session for the phone"`

---

### Task 9: CI and an app shell that builds

**Files:**
- Create: `.github/workflows/ios.yml`, `ios/project.yml`, `ios/Podfile`, `ios/Podfile.lock` (from the first CI run's artifact), `ios/App/{GoataApp.swift, ContentView.swift, CameraPipeline.swift, StickFigureView.swift, Info.plist}`
- Modify: `.gitignore` (add `ios/Pods/`, `ios/*.xcodeproj`, `ios/*.xcworkspace`, `ios/App/Resources/*.task`)

**Interfaces:**
- Consumes: GoataCore (local package in `project.yml`).
- Produces: `CameraPipeline` (`ObservableObject`) with `@Published var landmarks: [SIMD2<Double>]?` (raw image landmarks of the latest frame, hidden points as NaN) and `@Published var poseRate: Double` (results per second over the last 2 s), and a callback `onResult: (PoseFrame-without-gravity inputs: t, world, image, visibility) -> Void` that Task 10 wires up. Workflow artifact `GoataWoataML-unsigned.ipa`.

- [ ] **Step 1: Write the workflow.** Triggers: `push` on `2026-12-18-gait-analyzer-stage2`, `workflow_dispatch`, `schedule: cron "0 6 1 * *"`. Jobs:
  - `core` (ubuntu, `swift-actions/setup-swift` pinned to the toolchain major you installed): `swift test` in `ios/GoataCore`.
  - `python` (ubuntu, `astral-sh/setup-uv`): `uv run pytest`.
  - `app` (needs `core`; an explicit macOS runner label, e.g. the newest GA `macos-<n>`; `sudo xcode-select -s` an explicit Xcode version): `brew install xcodegen`, `xcodegen` in `ios/`, `pod install`, `curl` the full model to `ios/App/Resources/pose_landmarker_full.task`, `xcodebuild archive -workspace … -scheme GoataWoataML -sdk iphoneos CODE_SIGNING_ALLOWED=NO`, zip `Payload/GoataWoataML.app` into `GoataWoataML-unsigned.ipa`, upload it and `ios/Podfile.lock` as artifacts.
- [ ] **Step 2: Write the shell app.** `project.yml`: app target `GoataWoataML`, iOS deployment target = the pinned MediaPipe pod's minimum, `TARGETED_DEVICE_FAMILY: 1`, resources `App/Resources` and `../tests/fixtures/golden/laws.json`, local package `GoataCore`. `Podfile`: `pod 'MediaPipeTasksVision', '<latest release at implementation time>'`. `Info.plist`: `NSCameraUsageDescription` "GoataWoataML reads your walking pose from the camera. No video or photos are saved.", `UIFileSharingEnabled` true, `LSSupportsOpeningDocumentsInPlace` true, all four interface orientations. `CameraPipeline`: back wide camera at 30 fps, `PoseLandmarker` in `.liveStream` with `numPoses = 1`, the full model, GPU delegate falling back to CPU if creation throws; timestamps in ms strictly increasing (`max(round(t·1000), last + 1)`) like `goata/pose.py`. `ContentView`: full-screen preview plus `StickFigureView` over it.
- [ ] **Step 3: Push and watch CI.** `git push -u origin 2026-12-18-gait-analyzer-stage2`
  Expected: all three jobs green; the `.ipa` artifact exists. Commit the `Podfile.lock` from the artifact.
- [ ] **Step 4: Commit**

```bash
git add .github ios .gitignore
git commit -m "build: CI and an iPhone app shell with camera and pose"
```

---

### Task 10: The working app (levelling, readout, saving)

**Files:**
- Create: `ios/App/{Motion.swift, AppModel.swift, ReadoutView.swift, RecordStore.swift}`
- Modify: `ios/App/{ContentView.swift, CameraPipeline.swift}`

**Interfaces:**
- Consumes: `CameraPipeline` (Task 9); `WalkSession`, `PoseFrame`, `gravityInCameraFrame`, `ImageUp`, `newRecordMeta`, `saveRecord`, `LawTable.load`, `validate` (GoataCore).
- Produces: `Motion` (`CMMotionManager` device motion at 60 Hz or faster; `func gravity(at t: Double, imageUp: ImageUp) -> SIMD3<Double>?` from the sample nearest `t`, nil if none within 0.05 s); `RecordStore.save(_ walk: FinishedWalk)` into `Documents/dataset/`; `AppModel` publishing `readout: WalkScores?`, `poseRate`, `savedCount`, `tracking: Bool`.

- [ ] **Step 1: Wire it up.** Each pose result plus the image orientation given to MediaPipe (mapped to `ImageUp`) and `Motion.gravity` becomes a `PoseFrame` for `WalkSession.add`; `.readout` updates the panel, `.finished` walks are saved off the main thread. `scenePhase` going to `.background` calls `finish()` and saves. The law table loads from the bundle at launch and is `validate`d; a failure shows an error screen instead of scoring.
- [ ] **Step 2: Build the readout** to the spec's sketch: overall score and label (or "can't tell overall"), one row per law in table order with score and label or "can't tell" plus its reason, the experimental law marked "(exp.)", a footer with "Walks saved: N", a tracking dot, and the pose rate. Below 15 results/s the footer reads "Too slow for heel timing". Dynamic Type and VoiceOver labels on every row; layout works in portrait and landscape on the smallest supported iPhone.
- [ ] **Step 3: Push and check CI.** Expected: green, new `.ipa` artifact.
- [ ] **Step 4: Commit** `git add ios; git commit -m "feat: live levelled readout and record saving on the iPhone"`

---

### Task 11: Docs and on-device acceptance

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Write the README "iPhone app" section**: download the `.ipa` artifact from the latest green run; install with AltStore (AltServer on the PC) or Sideloadly using a free Apple ID; turn on Developer Mode; the 7-day refresh; after iOS updates, update the signer and re-run the checklist below; copying `Documents/dataset` from Files or the Apple Devices app into the PC `dataset/`; records are `source: live`.
- [ ] **Step 2: Owner runs the acceptance checklist on the iPhone 17 Pro** and reports each result:
  1. Installs and opens the camera after the permission prompt.
  2. Walking past shows a stick figure; the readout goes from "not enough steps" to scores.
  3. Walking out of frame saves a record; the counter goes up.
  4. Copied records pass `uv run goata report` and open in `uv run goata label`.
  5. Tilt check: the same walk with the phone level and then rolled about 10° gives level-columns and tail-back scores within a few points.
  6. Pose rate stays at 15/s or more.
- [ ] **Step 3: Commit** `git add README.md; git commit -m "docs: installing and using the iPhone app"`
