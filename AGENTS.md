# GoataWoataML

Open-source gait analyzer: scores how GOATA or WOATA a walk is, law by law, from MediaPipe Pose skeletons. Two stages are built: a Python CLI (`goata/`) on Windows, and an iPhone app (`ios/`) that scores live and saves the same records. A later stage adds Meta Ray-Ban Display glasses.

## Before any work

- Read the design for the part you touch: [Stage 1](docs/superpowers/specs/2026-12-09-gait-analyzer-design.md) (PC) or [Stage 2](docs/superpowers/specs/2026-12-18-gait-analyzer-stage2-design.md) (iPhone). Their plans, [Stage 1](docs/superpowers/plans/2026-12-09-gait-analyzer-stage1.md) and [Stage 2](docs/superpowers/plans/2026-12-18-gait-analyzer-stage2.md), are history. The measurements also follow the [flat-picture design](docs/superpowers/specs/2026-12-23-flat-picture-design.md).
- Execute a new plan with **superpowers:subagent-driven-development**, one task at a time, in order. A task is done when its listed tests pass and it is committed.

## Layout

- `ios/GoataCore` is a Swift port of the scoring and records, with no Apple frameworks, so it builds and tests on Windows. `ios/App` is the app around it: camera, MediaPipe, screen.
- **Two copies of the scoring.** Make every change to cleaning, the flat skeleton, gait, views, measures or laws in both `goata/` and `ios/GoataCore`. The golden fixtures check that they agree.
- Step timing and the laws marked `flat` (Narrow base, Knee bow, Back chain / stack, Heel away) read the picture points through `goata/flat.py` (`Flat.swift`); the other laws read MediaPipe's 3D points. Those change with the side the camera is on, so check a new law front against back.
- `.github/workflows/ios.yml` is the only build of the app. It runs both test suites and makes the unsigned `.ipa`.

## Environment

- Run everything through uv: `uv run pytest`, `uv run goata ...`. The project pins its own Python; the system Python (3.15) is too new for MediaPipe's dependencies.
- Use the `cv2` that mediapipe installs; a second OpenCV package conflicts with it.
- `swift test` in `ios/GoataCore` runs the Swift tests. On Windows it needs the [Swift toolchain](https://www.swift.org/install/windows/), version 6 or later, with the Visual Studio C++ tools and Windows SDK its page lists.
- Python tests run on the synthetic walker in `tests/synth.py`, and `tests/test_real_walks.py` on 12 real skeletons in `tests/fixtures/liverpool`. On the owner's PC, `uv run python private/liverpool/accept.py` repeats the front/back check on 200 clips. The one real-video test runs only when `GOATA_SAMPLE_VIDEO` points at a local clip.

## Guardrails

- **Skeleton-only records.** `dataset/` holds landmarks and metadata, and is published as-is. Pixels, faces, video paths, file names and capture dates stay out of it; video links live only in `private/videos.json`.
- **No identification.** The tool scores walks and never recognises, matches or re-identifies a person (also required by Meta's Wearables acceptable use policy).
- **`goata/laws.py` is the single source of truth** for thresholds, weights, view lists and the experimental and flat flags. The app reads them from the golden `laws.json`. Any change there bumps `RULES_VERSION`, and so does any other change that alters golden-fixture output (cleaning, flat skeleton, gait, views, measures).
- **After a bump**, in this order:
  1. `uv run python -m tests.make_golden`
  2. In `ios/GoataCore`, set `GOATA_WRITE_SWIFT_SAMPLE` to the full path of `tests/fixtures/swift` and run `swift test --filter testWriteSample`; then unset it.
  3. `swift test` in `ios/GoataCore`
  4. `uv run pytest`
- **No usage statistics.** MediaPipe reports usage to Google; `NSPinnedDomains` in `ios/App/Info.plist` blocks it and `ios/ats-check.swift` proves that in every build. On the PC, `_block_statistics` in `goata/pose.py` blocks it on Windows; its test needs Windows and the model, so CI skips it: run `uv run pytest` on Windows after a MediaPipe update. Keep all of them.
- **"Can't tell" over guessing.** A law the walker's view or visible landmarks can't support reports `can't tell` with a reason, never a number.
- Coordinates are MediaPipe world landmarks: metres, origin mid-hip, x right, y down, z away from the camera. The flat skeleton has the same x and y from the picture, upright, scaled so mid-hip to mid-shoulder is 0.5, with z = 0.
