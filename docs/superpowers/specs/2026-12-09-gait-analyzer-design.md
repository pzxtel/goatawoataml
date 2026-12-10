# GoataWoataML: Gait Analyzer, Stage 1 (Python on PC)

Date: 2026-12-09
Status: draft for approval

## Intent

A personal, open-source project that looks at how ordinary people walk and says how
GOATA or WOATA their walk is, law by law. The end goal is a **live readout of the person
in front of you on Meta Ray-Ban Display glasses**, where every live readout is also saved
as training data. This document designs **Stage 1**: a Python tool on a Windows PC that
does the analysis, labelling and training from recorded videos. It also fixes the
decisions that Stages 2 and 3 depend on, so that work recorded now stays usable later.

It's for the owner's own study of gait in the general population. It is not a coaching
product and not a medical tool.

## Background: what GOATA and WOATA mean here

GOATA ("Greatest Of All Time Actions") is a movement system modelled on babies and
durable elite athletes. WOATA is the community's name for the opposite, compressed
pattern. It isn't a peer-reviewed standard: there's no public labelled dataset, and the
"laws" come from coaching material. The project turns the laws into measurements:

| Law | GOATA | WOATA | Measured as (proposal) | Views that show it |
|---|---|---|---|---|
| Straight feet | 2nd toe points forward | Feet turned out (duck) | Angle between heel→toe and the direction of travel, at mid-stance | front, back, diagonal |
| Narrow base | Feet ≤ a fist width apart | Wide stance | Side-to-side distance between ankles at foot contacts, divided by hip width | front, back |
| Knee tracking | Kneecap stays over or slightly out from the foot under load | Knees cave in | Knee valgus angle in the frontal plane (hip–knee–ankle) during loading | front, back |
| Level columns | Shoulders and hips level | Tilted | Shoulder-line and hip-line tilt (mean and left/right asymmetry) | front, back |
| Tail back, crown forward | Slight forward lean from the hips | Leaning back, tail tucked | Trunk angle (mid-hip → mid-shoulder against vertical) in the sagittal plane | side, diagonal |
| Heel away | Heel lifts early at push-off, no hard heel strike | Heavy heel strike | Foot pitch at initial contact, and heel-lift timing in stance | side, diagonal |
| Limb cadence | Arms swing in time with opposite legs | Out of sync or stiff arms | Phase match between each wrist's fore-aft swing and the opposite ankle | side, diagonal |
| Head control | Head steady over the standing leg | Bobbing or drifting | Head (mid-ear) vertical and side-to-side wobble relative to the pelvis, divided by body height | any |
| Inside ankle bone high (IABH) | Arch holds | Arch collapses | Inward ankle drop relative to the heel–toe line, in the frontal plane | front, back |

**IABH is experimental.** The pose model only sees heel, ankle and toe points, so arch
collapse is guessed from them. It's measured and shown but kept **out of the overall
score** until the trusted labels show it works.

Sources: movementrecode.com/what-is-goata, an "Ascension MVMT" GOATA methodology deck
(the Global Laws: columns, foot control/IABH, bow and corner, head control, back-chain
dominance). The exact thresholds below are **starting guesses** to be calibrated, not
GOATA canon.

## Goals (Stage 1)

1. **Analyze a video.** Take a walking video (iPhone recording, any camera angle). Find the
   walker and turn their movement into a 3D skeleton track.
2. **Score each law** from 0 (WOATA) to 100 (GOATA), or **"can't tell"** when the walker's
   facing direction doesn't show that law or there aren't enough steps. Give an **overall
   GOATA score** from the visible, non-experimental laws.
3. **Save skeletons, not video.** Each analysed walk is saved as a skeleton-only record:
   no pixels, no faces, no file names that identify anyone. Records can be published as an
   open dataset.
4. **Label tool.** A stick-figure replay that can be turned to a front or side view no
   matter where the camera was. It shows the rule scores and lets the owner set labels.
5. **Train and compare.** Train a model on the labelled walks and report honestly whether it
   beats the rules on the trusted labels.
6. **Preview the readout.** Optionally play the video with the skeleton and live law scores
   drawn on it, as a stand-in for the glasses readout. It's shown on screen and never saved.

## Non-goals (Stage 1)

- The phone app and the glasses (Stages 2 and 3, below).
- More than one walker per video. Stage 1 analyzes **the most prominent person** (largest,
  most steadily tracked). Multi-person tracking comes with the live app.
- Heavier pose models, a separate 3D-lifting model, or sequence deep-learning models.
- Training straight from raw video.
- Health or injury claims.

## Anti-goals (a failure even if it works)

- **Identifying people.** The tool never recognizes, matches or re-identifies a person, by
  face, body or gait, across walks or sessions. This is also required by Meta's Wearables
  Acceptable Use Policy, which bans using device sensors to uniquely identify people from
  physical characteristics.
- **Saving footage or faces of strangers.** The dataset contains skeletons only.
- **Faking confidence.** Every law reports "can't tell" when it can't see. Nothing is filled in.
- **A model that only copies the rules and is presented as smarter.** It's judged only on
  labels the rules didn't produce.

## Constraints

- **Machine:** the owner's Windows 11 PC (it has an RTX 5070 laptop GPU, but nothing may
  require it). System Python is 3.15, which is newer than some dependencies support, so the
  project uses **uv** with a pinned Python version on which MediaPipe, OpenCV, NumPy and
  scikit-learn all install (expected 3.12 or 3.13; the builder confirms).
- **Pose model:** Google **MediaPipe Pose Landmarker** (33 landmarks including heel and foot
  index; gives both image landmarks and 3D "world" landmarks in metres, centred on the hips).
  This is the decision that keeps PC and phone in agreement: the same model runs on iOS and
  Android later. Use the **full** model variant by default (heavy is optional).
- **Video input:** iPhone recordings. iPhones record HEVC `.MOV` by default, and OpenCV on
  Windows may not decode it. The tool must either read it (for example with PyAV, which
  bundles FFmpeg) or tell the user clearly to switch the camera to "Most Compatible"
  (H.264). 30 or 60 fps; 1080p is enough.
- **Open source:** MIT licence (owner's call to change). MediaPipe models are Apache-2.0,
  which is compatible.
- **Privacy:** original videos stay wherever the owner keeps them and are never copied into
  the dataset folder. Trusted recordings are of people who agreed to it.

## Approaches considered

1. **Phone-matched (chosen by the owner).** MediaPipe Pose → rule scores → skeleton dataset →
   scikit-learn model on per-walk measurements. Runs on any PC, matches the future phone app
   exactly, works with little data and can explain itself. Trade-off: rough 3D (expect foot
   angles to be accurate to within about ±10°).
2. **Accuracy-first.** RTMPose whole-body plus a 3D lifter plus a sequence model. Sharper,
   but needs a GPU and can't run on a phone, so PC scores and glasses scores would differ and
   the PC-era training data wouldn't match the live data. Rejected.
3. **End-to-end video classifier.** Needs thousands of labelled clips, keeps footage and
   faces, can't explain itself. Rejected.

Phone platform (Android vs iPhone plus a Mac or cloud builds) is **deferred to Stage 2**. The
owner has an iPhone and a Windows PC. A cheap Android phone was the recommended option
because it needs no Apple tools or fees.

## Design

### Pipeline

```
video ──► pose (MediaPipe, per frame) ──► skeleton track
                                             │
                     gait events (foot contacts, steps, direction of travel)
                                             │
                     view (front / back / side / diagonal, per stretch of walk)
                                             │
                     law measurements ──► law scores (0–100 or can't tell) ──► overall
                                             │
                         walk record (skeleton + measurements + scores) ──► dataset/
```

### Pose and skeleton track

- Per frame: 33 image landmarks (x, y normalized, visibility) and 33 world landmarks
  (x, y, z in metres). Use the video timestamps (variable frame rate on iPhones).
- Frames where the person is lost or landmark visibility is low are marked as missing, not
  guessed. Short gaps can be interpolated; long gaps split the walk.
- Light smoothing over time is allowed (the builder chooses the filter). The same filter must
  be easy to port to the phone later.

### Gait events

- Foot contacts come from heel and toe height and speed (each foot's lowest, slowest moment).
- Direction of travel comes from the hip-centre movement over the walk. Because world
  landmarks are centred on the hips, travel direction comes from the image landmarks plus
  apparent size change. The builder works out the exact method; it has to tell "toward the
  camera" from "away".
- A walk needs **at least 4 foot contacts** (2 per foot) to score anything step-based.
  Fewer gives "not enough steps".

### View

Every stretch of the walk gets a view bucket (front = walking toward the camera, back = away,
side, diagonal) from the walker's travel direction and body orientation relative to the
camera. Each law declares the buckets it trusts (table above). A law is scored only from the
steps taken in a trusted view; otherwise it's "can't tell". The record keeps which views were
seen.

### Law scoring

- Each law produces a **raw measurement** in real units (degrees, ratios) and a **score**:
  a straight line from 100 at its GOATA threshold to 0 at its WOATA threshold, clamped.
- All thresholds, view lists and the "experimental" flag live together in **one Python
  module** (`laws.py`) so they can be tuned in one place and ported to the phone as-is.
- Starting thresholds are the builder's educated guesses, written down with a one-line
  reason each. Examples: straight feet 100 at ≤ 7° out-toeing, 0 at ≥ 20°; narrow base 100 at
  ≤ 0.5× hip width, 0 at ≥ 1.2×.
- **Overall score** = mean of the visible, non-experimental law scores, reported only when at
  least **3** such laws are visible; otherwise "can't tell overall". The record also stores
  which laws went into it.
- **Scores → rule labels** *(designer's call)*: fixed cut-offs in `laws.py`, part of
  `rules_version`. Per law ≥ 50 → `goata`, < 50 → `woata`. Overall ≥ 65 → `goata`,
  ≤ 35 → `woata`, otherwise `borderline`. These rule labels fill `auto` records and are what
  "the rules' accuracy" means in evaluation.
- Each record stores the `rules_version` that produced its scores, so scores from old and new
  thresholds are never mixed up.

### Walk record (dataset format)

**One walk = one continuous tracked stretch of one person** *(designer's call)*. A video gives
one record, unless tracking is lost for a long gap, in which case each stretch becomes its own
record. Turning, such as the L-shaped trusted route below, does not split a walk.

One walk = two files with the same random ID (for example a UUID) in a dataset folder:

- `<id>.npz`: arrays. `world` (frames × 33 × 3), `image` (frames × 33 × 2), `visibility`
  (frames × 33), `t` (timestamps, seconds).
- `<id>.json`: metadata. `fps`, `views_seen`, `source` (`recorded` | `live`), `trust`
  (`trusted` | `corrected` | `auto`), `group` (a made-up code for consenting people, for
  example `p01`, so evaluation can keep one person out of training; empty for strangers),
  `rules_version`, the per-law measurements and scores, the overall score, and `labels`.

No source file name, date-and-place, face or pixel data goes in a record. The original video
path is never stored.

**Publishing** *(owner's decision)*: the dataset folder is published as-is: full skeleton
tracks for everyone, strangers included, plus the made-up `group` codes. No separate export
step. `private/` (video links) is never published.

### Labels

- Per law: `goata` | `woata` | `cant_tell`. Overall: `goata` | `borderline` | `woata`.
- `trust` says where labels came from:
  - `trusted`: recorded sessions of the owner or consenting people, labelled by the owner.
    *(Designer's call)*: one iPhone on a tripod, one clip per walk along an **L-shaped route**:
    walk toward the camera (front view), then turn and walk across it (side view). One record
    therefore covers both views, and no two-camera sync is needed.
  - `corrected`: rule labels the owner reviewed and fixed in the label tool.
  - `auto`: rule labels nobody reviewed.

### Label tool

A desktop window (matplotlib, so no extra UI stack) that:

- replays the 3D stick figure, which can be switched between front, side and top views
  regardless of the original camera angle;
- shows foot-contact markers and each law's measurement, score and "can't tell" state;
- lets the owner set the per-law and overall labels with keys, then go to the next walk;
- by default works through walks that aren't labelled yet;
- saves straight into the walk's `.json`.

**Blind mode for trusted labels** *(designer's call)*: when labelling `trusted` walks, rule
scores are hidden so the labels don't lean toward the rules, and the **original video** plays
next to the stick figure, so MediaPipe's mistakes don't become ground truth. The link from
record ID to video file lives in a private, git-ignored `private/videos.json` outside the
dataset folder, never in the record. `analyze --trusted` writes that link. `corrected` and
`auto` walks are reviewed with scores shown, from the stick figure only.

### Model

- **Features:** each law's raw measurement (missing when it can't be seen) plus which views
  were seen.
- **Target:** the overall label.
- **Model:** scikit-learn `HistGradientBoostingClassifier` (handles missing values natively,
  works with small data, and shows which features matter).
- **Training data:** `trusted` and `corrected` walks. `auto` walks are excluded by default
  (they only teach the model to copy the rules).
- **Evaluation:** only on `trusted` walks, holding out whole people (by `group`). Report the
  model's accuracy next to the rules' accuracy on the same held-out walks, plus the top
  features. If the model doesn't beat the rules, say so.
- Saved model file plus a small report. A sequence model on the raw skeletons is a later
  option once there are hundreds of labelled walks.

### Command line

```
goata analyze VIDEO... [--show] [--source recorded|live] [--trusted --group p01]
goata label [DATASET]
goata train [DATASET]
goata report [DATASET]     # dataset counts, label coverage, rules-vs-model results
```

**Calibration** *(designer's call)*: Stage 1 doesn't tune thresholds automatically. `report`
shows, **per law**, how often the rule label agrees with the trusted label, and where each
law's raw measurements fall for trusted `goata` vs `woata` walks. The owner hand-tunes
`laws.py` from that and bumps `rules_version`. IABH moves into the overall score when the
owner decides the report supports it.

`analyze` prints a readout like:

```
Walk 3f2a… · 9 steps · views: front, diagonal
  Straight feet      34   WOATA-leaning (right foot 17° out)
  Narrow base        81
  Knee tracking      58
  Level columns      90
  Tail back          —    can't tell (no side view)
  Heel away          —    can't tell (no side view)
  Limb cadence       —    can't tell (no side view)
  Head control       77
  IABH (experimental) 40
  Overall            68   (from 5 laws)
```

### Tests

- Law measurements are tested on **synthetic skeletons** with known geometry (for example,
  feet turned out 20° → straight feet scores 0; a level frame → level columns scores 100; a
  side-only walk → front-only laws say "can't tell").
- A set of **golden fixtures** (skeleton in → expected measurements and scores) is kept in the
  repo, so the Stage 2 phone port can be checked against Python number for number.
- One end-to-end smoke test runs `analyze` on a short sample clip (owner-provided, kept out
  of the public repo if it shows a person) or on a synthetic record.

### Repository layout (proposal)

```
goata/        pose.py  gait.py  views.py  laws.py  record.py  label.py  model.py  cli.py
tests/        synthetic skeleton tests, golden fixtures
dataset/      (git-ignored) walk records
models/       (git-ignored) trained models
docs/
```

## Later stages (context only; not built now)

- **Stage 2: phone app.** The same MediaPipe model and a port of `laws.py`, checked against
  the golden fixtures, run on the phone camera. Platform to be decided (Android recommended;
  iPhone needs a Mac or cloud builds). It writes the same walk records.
- **Stage 3: glasses.** Meta Wearables Device Access Toolkit (1.x): the glasses' camera
  streams to the phone app, the readout is drawn on the Ray-Ban Display lens, and the head
  motion stream is used to separate the wearer's head turns from the walker's movement. Live
  captures are saved as `source: live, trust: auto` records and reviewed in the label tool.
  The lens readout design is decided then. Unknown: the camera stream's frame rate and
  resolution (heel timing needs about 15+ fps).

## Left to the builder

- Exact smoothing filter, gap rules, foot-contact detection and view-classification math.
- Starting thresholds (with a one-line reason each).
- How to pick "the most prominent person".
- Video reading library (must handle iPhone HEVC or give a clear error).
- Label-tool key bindings and layout.
- Exact pinned Python version.

## Risks

- MediaPipe's foot and depth accuracy may be too rough for subtle laws. Mitigation: per-law
  "can't tell", the experimental flag, and the trusted front/side recordings to measure it.
- One labeller (the owner) defines ground truth. Their judgment is the target by design.
- Published full skeleton tracks are a gait signature: a third party with other footage of
  the same person could, in principle, match them. Accepted by the owner. The tool itself
  never attempts matching. Revisit before publishing if the project is used in the EU or
  another place with biometric-data law.
- The thresholds start as guesses and may not match how GOATA coaches judge a walk until
  calibrated.
