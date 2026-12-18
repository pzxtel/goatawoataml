# GoataWoataML: Gait Analyzer, Stage 2 (iPhone app)

Date: 2026-12-18
Status: draft for approval
Builds on: `docs/superpowers/specs/2026-12-09-gait-analyzer-design.md` (Stage 1) and the Stage 1
code on branch `2026-12-09-gait-analyzer-stage1`.

## Intent

Stage 1 scores recorded videos on the PC. Stage 2 puts the same scoring on the owner's
**iPhone**, live: point the back camera at someone walking and see how GOATA or WOATA the walk
is, law by law, while they walk. Every walk the phone tracks is saved as a skeleton-only walk
record in the Stage 1 format, so the PC tools (`goata label`, `train`, `report`) use it
unchanged.

Why now and why this shape: Stage 3 (Meta Ray-Ban Display glasses) streams the glasses' camera
into a phone app and draws the readout on the lens. Stage 2 is that phone app without the
glasses. The scoring has to agree with Python number for number, so that live data and PC data
mean the same thing and the model trained on one applies to the other.

## Goals

1. **Live readout.** On the iPhone's camera view: a stick figure over the tracked walker and a
   law-by-law readout (score and goata/woata, or "can't tell" with its reason) plus the overall
   score, refreshed about once a second while the person walks.
2. **Same numbers as Python.** A Swift port of the scoring (cleaning, gait events, views,
   measurements, laws, labels) that matches Python on the golden fixtures to 1e-6, including
   new fixtures that start from raw, uncleaned skeletons.
3. **Same records.** Each finished walk is saved as `<id>.npz` + `<id>.json`, readable by the
   Stage 1 tools unchanged, with `source: live`, `trust: auto`, empty `group`.
4. **Records reach the PC.** The owner can copy the phone's records onto the PC and run
   `goata label/train/report` on them.
5. **Free to build and install.** No Mac and no paid Apple account: built on GitHub Actions
   macOS runners (the repo is public, so minutes are free) and installed with a free Apple ID
   through AltStore or Sideloadly on Windows.

## Non-goals

- Android, the App Store, TestFlight (all need the paid account or another platform).
- The glasses (Stage 3).
- Settings screens, in-app labelling, in-app history browsing.
- Analyzing videos from the photo library on the phone (the PC does recorded videos).
- Tuning thresholds; the phone uses whatever `laws.py` says (rules version 1 today).
- Multi-person tracking. Like Stage 1, MediaPipe tracks one person (`num_poses = 1`).

## Anti-goals (a failure even if it works)

- **Pixels leave the camera pipeline.** The app never saves, uploads or streams video frames,
  photos or faces. No location, no capture time, no device name in a record.
- **Silent disagreement with the PC.** A phone readout that differs from what `goata` would say
  about the same skeleton is a bug, and the fixtures must be able to catch it.
- **Two sources of truth.** Thresholds copied by hand into Swift that can drift from
  `laws.py`.
- **Identifying anyone.** The app scores walks; it never recognises, matches or re-identifies a
  person (also required by Meta's Wearables acceptable use policy for Stage 3).
- **Guessing.** A law the view or visible landmarks can't support shows "can't tell" and its
  reason, never a number.

## Constraints

- **No Mac.** Xcode, the iOS simulator and on-device debugging are unavailable. iOS builds run
  only on GitHub Actions macOS runners (public repo: free; about 10 minutes per build).
- **Free Apple ID signing** (AltStore or Sideloadly on Windows): the app expires after 7 days
  unless re-signed (AltStore re-signs automatically over Wi-Fi while AltServer runs on the PC),
  at most 3 sideloaded apps, and some entitlements are unavailable. Stage 2 needs only the
  camera, which free signing allows. The iPhone needs Developer Mode turned on.
- **Swift on Windows** (official swift.org toolchain, with Visual Studio's C++ tools; Visual
  Studio Community 2026 is installed) builds and tests the scoring package locally. That
  package uses only the Swift standard library and Foundation: no Accelerate, no UIKit, so the
  same code compiles on Windows, macOS and iOS.
- **Pose model:** MediaPipe Tasks Vision for iOS, Pose Landmarker **full** model (same model
  as the PC; Apache-2.0), in live-stream mode. The `.task` file is fetched at build time, not
  committed (`*.task` is git-ignored).
- **Devices** *(owner's decision)*: any iPhone and iOS version that MediaPipe Tasks Vision
  supports, not only the owner's iPhone 17 Pro on iOS 27.2.1. See "Devices and iOS updates".
- **Frame rate:** heel timing needs about 15 fps or more of pose results. Target 30.
- **Repo guardrails (AGENTS.md) still hold:** `goata/laws.py` is the single source of truth for
  thresholds, view lists and the experimental flag; any change bumps `RULES_VERSION` and
  regenerates the golden fixtures.
- **Rules version covers every scoring constant** *(designer's call)*: thresholds live in
  `laws.py`, but some constants that change scores live elsewhere (`pose.clean` defaults,
  view-angle cut-offs in `views.py`, event windows and prominence in `gait.py`, the
  knee-loading window in `measures.py`). They stay where they are and are copied into Swift
  as they are; the new raw fixtures catch drift. Stage 2 adds one line to AGENTS.md: **any
  change that alters golden-fixture output bumps `RULES_VERSION`**, not only changes to
  `laws.py`.

## Approaches considered

- **Platform** *(owner's decision)*: native iPhone app, not Android or a web app. A web app in
  Safari would be free and easy to debug, but the Meta glasses toolkit is native-only
  (`meta-wearables-dat-ios`), so Stage 3 would need the scoring ported twice. Android was
  easier to develop for but needs a second phone.
- **Phone tilt** *(owner's decision)*: MediaPipe world landmarks follow the camera's axes, not
  gravity, so a tilted phone tilts the skeleton, and narrow-band laws (tail back, level
  columns) shift by tens of points. Options were: straighten each skeleton with the phone's
  motion sensor (**chosen**); refuse to score tilt-sensitive laws when the phone isn't level;
  or require a tripod. See "Levelling" below.
- **Where the port is tested** *(owner's decision)*:
  - **A. Scoring as a standalone Swift package, tested on the Windows PC against the golden
    fixtures; only the camera app is built in the cloud.** Chosen. Most bugs will be in the
    math, and they get caught in seconds instead of 10-minute cloud round trips.
  - B. Build and test everything in the cloud. Less setup, slow loop. Rejected.
  - Rejected outright: the phone only records skeletons and the PC scores them later (no live
    readout); running the Python on the iPhone (numpy and scipy aren't practical on iOS).

## Design

### Repository layout

```
ios/
  GoataCore/        Swift package: the scoring port and the record writer. No UI, no camera.
    Package.swift
    Sources/GoataCore/
    Tests/GoataCoreTests/   golden-fixture parity tests
  App/              the iPhone app: camera, MediaPipe, readout, saving
  project.yml       XcodeGen spec for the app (no hand-edited .xcodeproj in git)
.github/workflows/ios.yml   swift test + unsigned .ipa build
```

*(Designer's call)* XcodeGen generates the Xcode project in CI, because no one can open
Xcode here to repair a merge-conflicted `.pbxproj`.

### The scoring port (GoataCore)

A line-by-line port of the Python path from raw skeleton to scores:

| Python | Ported |
|---|---|
| `pose.clean` (masking, offscreen points, duplicate timestamps, gap bridging, splitting, `_smooth`) | yes |
| `gait.body_frame`, `horizontal`, `detect_events`, `stance_slices` | yes |
| `views.yaw_deg`, `classify_views` | yes |
| `measures.*` (all nine) | yes |
| `laws.score_walk`, `law_score`, `law_label`, `overall_label`, `rule_labels` | yes |
| `record.new_record` metadata | yes |

Parity rules:

- **One precision** *(designer's call)*: today numpy scores a float32 skeleton (real MediaPipe
  data) partly in float32 (body axes, event signals) and a float64 skeleton (the synthetic
  fixtures) in float64, and `measures._roundoff` depends on the array's type. Copying that in
  Swift would mean two code paths. Instead, Stage 2 changes Python so `score_walk` always
  computes in float64 and `_roundoff` is a fixed `8 × float32 epsilon` (landmarks carry
  float32 precision). `clean` still returns float32-rounded skeletons, as today, so what is
  saved is exactly what was scored. Swift then uses `Double` throughout and rounds through
  `Float` only where `clean` stores its output. This changes real-data scores in the last
  digits, so it is part of rules version 2.
- scipy's `find_peaks` (with `prominence` and with `distance`) and `convolve1d`
  (`mode="constant"`) are ported with their exact semantics, including flat peaks and the
  height-priority order in which `distance` removes peaks.
- Every tolerance constant in Python (the `np.spacing` and `eps` roundoff allowances, the
  `round(…, 9)` in `_frames`) is ported as is.

### Laws stay in `laws.py`: a generated law table

`laws.py` remains the only place thresholds live. `tests/make_golden.py` additionally writes
`tests/fixtures/golden/laws.json`: `RULES_VERSION`, each law's name, label, goata/woata
thresholds, views, step-based and experimental flags, unit, whether its missing-data reason
is "feet not visible" or "body not visible" (`_FOOT_LAWS`), and the module constants
(`MIN_CONTACTS`, `MIN_CONTACTS_PER_FOOT`, `MIN_FRAME_LAW_SECONDS`, `MIN_VIEW_SECONDS`,
`MIN_OVERALL_LAWS`, the label cut-offs). The app bundles that file and GoataCore reads it.
`tests/test_golden.py` fails if `laws.json` is stale. A threshold change therefore needs no
Swift edit, only the usual regenerate. Which Swift measurement function a law uses is matched
by law name; an unknown name in `laws.json` is an error, not a skip.

### Rules version 2

Two scoring changes ship together as `RULES_VERSION = "2"`, with the fixtures regenerated:

- The precision change above.
- **Frame-rate gate** *(designer's call, needed for older phones)*: a new `MIN_FPS = 15` in
  `laws.py`. When a walk's frame rate (`Track.fps`) is below it, every law reports
  `can't tell` with reason `"frame rate too low"`, checked right after the view gate. Heel
  timing is meaningless below that rate, and guessing is an anti-goal. PC videos at 30 or
  60 fps are unaffected.

### Golden fixtures

- **Existing four** (`goata_front`, `woata_front`, `goata_side`, `turning`): cleaned track in,
  expected per-law measurement, score and reason, and overall. GoataCore must match them to
  1e-6 (reasons exactly).
- **New raw fixtures** (*designer's call*): synthetic **raw** tracks stored as float32 like real
  MediaPipe output, each with the expected result of `clean()` (number of pieces, each piece's
  frame range and smoothed arrays) and of `score_walk` on each piece. Cases at least: noise and
  smoothing only; low-visibility points; offscreen points; a short hip gap that is bridged; a
  long gap that splits the walk; a piece shorter than 2 s that is dropped; duplicate
  timestamps; variable frame rate.
- **Event fixtures:** expected contact and toe-off frames for each case, so a `find_peaks`
  mismatch is reported as such rather than as a downstream score difference.
- **Fixture file format** *(designer's call)*: fixtures are written with `np.savez`
  (uncompressed), so GoataCore's own `.npy`/zip reader can load them without a zlib
  dependency on Windows. Numbers don't change; this is not a rules change.

### Live pipeline in the app

1. Back camera at 30 fps (`AVCaptureSession`), any orientation. Each frame goes to MediaPipe
   Pose Landmarker in live-stream mode with `num_poses = 1`; timestamps come from the camera
   frame's presentation time, in seconds from the session start.
2. Each result's world landmarks are **levelled** (below), then appended to a **raw buffer** (t, 33 world points, 33 image points, 33
   visibilities). A frame with no person is appended as missing (NaN), as on the PC.
3. **A walk** starts at the first frame with both hips tracked. It **ends** when the hips have
   been missing for longer than `clean`'s gap limit (0.25 s), or the app goes to the
   background.
4. **Readout:** about once a second during a walk, GoataCore runs `clean` then `score_walk` on
   the walk's raw buffer so far and updates the panel. Until there's enough walk, laws show
   their "can't tell" reason ("not enough steps"), which is the truth.
5. **Saving:** when a walk ends, `clean` runs on its whole raw buffer; each resulting piece
   (2 s or longer) is scored and saved as one record, exactly as `goata analyze` does for a
   video. So a live record is what the PC would produce from the same raw skeleton.
6. The stick figure is drawn from the **raw** image landmarks of the current frame (no
   smoothing delay); hidden or low-visibility points are not drawn.

*(Designer's call)* The readout rescoring covers the whole walk so far.
shortcut: rescoring is O(walk length) every second; cap it to a trailing window if long walks
lag.

### Levelling

MediaPipe's world landmarks use the camera's axes: "up" in the skeleton is "up" on the
screen, not up in the room. The app corrects this before anything else sees the skeleton:

- Core Motion gives the gravity direction at each camera frame (device motion, sampled at
  least as fast as the camera; use the sample nearest the frame time).
- The app expresses gravity in the world-landmark frame for the image orientation it passed to
  MediaPipe (x right, y down, z away from the camera).
- Each frame's 33 world points are rotated by the **smallest rotation that takes that gravity
  vector to +y** (straight down). That removes roll and pitch only; it adds no turn about the
  vertical, so "facing the camera" keeps its meaning for the view classification.
- Image landmarks, visibility and timestamps are not changed.
- The rotation is a pure function in GoataCore (gravity vector and points in, points out), unit
  tested on Windows. Mapping device axes to the camera frame for each interface orientation is
  app code, checked on the phone.
- Records store the levelled world points. Their `y` is then true down, which is what the PC
  assumes of tripod footage, and re-scoring a live record on the PC gives the live scores. No
  new record field, no change to Python scoring, no rules-version bump.
- A frame with no gravity sample yet (sensor still starting) is recorded as missing rather
  than scored unlevelled.

### The screen

```
┌──────────────────────────────────┐
│                                  │
│      camera view                 │
│          o                       │
│         /|\   stick figure       │
│         / \                      │
│                                  │
├──────────────────────────────────┤
│ Overall          72   GOATA      │
│ Straight feet    88   goata      │
│ Narrow base      41   woata      │
│ Knee tracking    can't tell      │
│                  no front/back view │
│ …                                │
│ IABH (exp.)      63              │
├──────────────────────────────────┤
│ Walks saved: 3     ● tracking    │
└──────────────────────────────────┘
```

One screen; no navigation. Law names and order come from `laws.json`. The experimental law is
shown, marked, and never counted in the overall (as on the PC). Layout details are the
builder's.

### Records on the phone

- Saved in the app's Documents folder under `dataset/`, as `<id>.npz` + `<id>.json`, with a
  random UUID hex id, the same as `record.new_record`/`save_record`.
- `.npz`: a zip of `.npy` files `t` (float64), `world` (float32, F×33×3), `image` (float32,
  F×33×2), `visibility` (float32, F×33). Entry timestamps fixed at 1980-01-01 00:00, as numpy
  writes them, so the file carries no capture time. Stored or deflated entries are both fine
  for `np.load`; the builder picks.
- `.json`: exactly the Stage 1 `META_KEYS`, with `source: "live"`, `trust: "auto"`,
  `group: ""`, `rules_version` from `laws.json`, and rule labels filled. Written atomically
  (temp file then rename).
- Nothing else is written: no frames, no logs containing landmarks, no analytics.

### Getting records to the PC

The app sets `UIFileSharingEnabled` and `LSSupportsOpeningDocumentsInPlace`, so its `dataset/`
folder appears in the iPhone Files app ("On My iPhone › GoataWoataML") and in the Windows
**Apple Devices** app's file sharing. The owner copies the records into the PC's `dataset/`.
The README gets a short "phone records" section. `goata label` already works without a video
("Video unavailable"); `report` already counts records by source.

### Build and install

- `.github/workflows/ios.yml`, on push to the Stage 2 branch, on manual dispatch and monthly:
  1. `swift test` for GoataCore (Linux runner; cheap).
  2. On a macOS runner: generate the project with XcodeGen, add MediaPipe, download the full
     pose model into the app bundle, `xcodebuild archive` with code signing off, package
     `Payload/…app` into an unsigned `.ipa`, upload it as a workflow artifact.
- Golden parity also runs in the Python suite (`uv run pytest`) and locally with
  `swift test` in `ios/GoataCore` on Windows.
- Install: download the `.ipa` artifact and sideload it with AltStore (or Sideloadly) using
  the owner's Apple ID. README documents the steps, Developer Mode, and the 7-day refresh.

### Devices and iOS updates

- **One build for every iPhone.** The CI produces one arm64 `.ipa`. Its deployment target is
  the minimum iOS version of the pinned MediaPipe Tasks Vision release (recorded in
  `project.yml`). Everything the app uses exists on every such iPhone: the back camera at
  30 fps, Core Motion gravity, and MediaPipe's GPU delegate, with the CPU delegate as fallback
  if the GPU delegate fails to start.
- **Slower phones.** The screen shows the measured pose rate. Below 15 fps it says the phone
  is too slow for heel timing, and the frame-rate gate makes every law `can't tell` rather
  than guess. Those walks are still saved (their `fps` is in the record).
- **Screen sizes and orientation.** The layout adapts to any iPhone size, portrait or
  landscape, and the levelling uses the current interface orientation.
- **Only the owner's iPhone 17 Pro is checked by hand.** Other models are supported by
  design, not by testing.
- **When iOS updates:**
  - The installed app keeps working. It uses only long-stable APIs (camera, Core Motion,
    files), and an app built against an older SDK runs on newer iOS.
  - The 7-day signature is unaffected by updates. The real risk is AltStore or Sideloadly
    lagging a major iOS release by days or weeks. The app keeps running until its signature
    expires; keep the signer updated, and if it is broken, wait for its fix.
  - After a major iOS update, re-run the short manual acceptance list below.
- **When the build tools change:** the workflow pins the macOS runner image and the Xcode
  version, and the Podfile lock pins MediaPipe. GitHub retires old runner images over time, so
  a **monthly scheduled build** catches breakage before a fix is urgent; the fix is bumping the
  pins. Upgrading MediaPipe is a deliberate change, because a new model release can move the
  landmarks.

### Tests

- **GoataCore (Windows, Linux CI):** golden parity on all fixtures; unit tests for the npz
  reader/writer (round-trip, and a file written by Swift loads in numpy: checked by a small
  Python test over a Swift-written sample committed as a fixture, or by CI); law-table loading,
  including the stale/unknown-law errors.
- **Python:** `test_golden.py` checks `laws.json` and the new raw fixtures.
- **App:** no automated UI tests (no simulator here). Manual acceptance on the iPhone:
  1. The app installs from the CI artifact and opens the camera.
  2. Walking past the phone shows a stick figure and a readout that changes from "not enough
     steps" to scores.
  3. Walking out of frame saves a record; the counter goes up.
  4. The records copied to the PC pass `goata report`, and `goata label` opens them.
  5. **Tilt check:** the same walk filmed with the phone held level and then rolled about 10°
     gives level-columns and tail-back scores within a few points of each other. Without
     levelling they would differ by tens of points; if they still do, the levelling or the
     axis mapping is wrong.
  6. The app keeps 15 fps or more of pose results (shown in a debug line or measured from the
     saved `fps`).

## Left to the builder

- MediaPipe iOS packaging (CocoaPods `MediaPipeTasksVision` or Swift Package Manager, whichever
  works headless in CI) and the minimum iOS version it requires.
- CPU or GPU delegate, as long as the model is the full model and the frame rate holds.
- The `.npy`/zip implementation details, and whether `.npz` entries are deflated.
- Readout layout, colours and fonts within the sketch above; portrait and landscape.
- Bundle id and app name (the free Apple ID may add a suffix).
- How the readout handles a phone rotation mid-walk (orientation changes image coordinates).

## Risks

- **Exact parity with numpy/scipy** may need care in float32 rounding and peak-finding edge
  cases. Mitigation: fixtures in float32, event fixtures, and local tests on Windows.
- **Phone landmarks differ from PC landmarks** even with the same model (different
  delegate/hardware). Parity is checked from skeleton to scores, not from pixels to skeleton.
  A rough check: the same walk filmed on the phone and scored on the PC should land near the
  live readout.
- **Frame rate** on an older iPhone may fall below 15 fps with the full model. Then contacts
  get coarse; the app shows the measured rate so it's visible.
- **Free signing:** the app stops opening after 7 days if AltStore hasn't refreshed it. AltStore
  depends on Apple's sideloading rules, which can change.
- **No debugger:** crashes on the phone are seen only through iOS crash logs (Settings ›
  Privacy › Analytics), which the owner may have to copy out. Keep the app small.
- **Handheld camera:** the views come from the walker's orientation relative to the camera, so
  following the walker by turning the phone changes the view, correctly. Levelling removes
  tilt, but shaking still degrades tracking, and fast motion between the gravity sample and
  the frame leaves a small residual tilt.
- **Levelling rests on an assumption:** that MediaPipe's world landmarks follow the camera's
  axes. The tilt check in acceptance confirms it on the phone before live data is trusted.
- **Sideloading on iOS 27.2.1** with AltStore or Sideloadly isn't verified yet. If one fails,
  try the other's current release, still with a free Apple ID.
