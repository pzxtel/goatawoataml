# GoataWoataML

Open-source gait analyzer: scores how GOATA or WOATA a walk is, law by law, from MediaPipe Pose skeletons. Stage 1 is a Python CLI (`goata`) on Windows; later stages add a phone app and Meta Ray-Ban Display glasses.

## Before any work

- Read the design: `docs/superpowers/specs/2026-12-09-gait-analyzer-design.md`.
- Building Stage 1 means executing `docs/superpowers/plans/2026-12-09-gait-analyzer-stage1.md` with **superpowers:subagent-driven-development**, one task at a time, in order. A task is done when its listed tests pass and it is committed.

## Environment

- Run everything through uv: `uv run pytest`, `uv run goata ...`. The project pins its own Python; the system Python (3.15) is too new for MediaPipe's dependencies.
- Use the `cv2` that mediapipe installs; a second OpenCV package conflicts with it.
- Tests run on the synthetic walker in `tests/synth.py`. The one real-video test runs only when `GOATA_SAMPLE_VIDEO` points at a local clip.

## Guardrails

- **Skeleton-only records.** `dataset/` holds landmarks and metadata, and is published as-is. Pixels, faces, video paths, file names and capture dates stay out of it; video links live only in `private/videos.json`.
- **No identification.** The tool scores walks and never recognises, matches or re-identifies a person (also required by Meta's Wearables acceptable use policy).
- **`goata/laws.py` is the single source of truth** for thresholds, view lists and the experimental flag. Any change there bumps `RULES_VERSION` and regenerates the golden fixtures (`uv run python -m tests.make_golden`), which the phone port is checked against. Any other change that alters golden-fixture output (cleaning, gait, views, measures) also bumps `RULES_VERSION`.
- **"Can't tell" over guessing.** A law the walker's view or visible landmarks can't support reports `can't tell` with a reason, never a number.
- Coordinates are MediaPipe world landmarks: metres, origin mid-hip, x right, y down, z away from the camera.
