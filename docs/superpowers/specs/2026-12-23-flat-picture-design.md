# GoataWoataML: measure from the flat picture (rules version 4)

Date: 2026-12-23
Status: approved by the owner on 2026-12-23
Builds on: the [Stage 1](2026-12-09-gait-analyzer-design.md),
[Stage 2](2026-12-18-gait-analyzer-stage2-design.md) and
[coaching rules](2026-12-23-coaching-rules-design.md) designs. Their guardrails still hold.

"Owner" marks the owner's decisions. "Designer's call" marks choices made in this document.

## Intent

The owner wants to train a model on real walks. A test on real footage showed that the same walk
scores differently depending on which side the camera is on, so a model trained now could learn the
camera instead of the walk. Fix the measurements first, then label and train (owner).

## What the test found

The [Liverpool John Moores gait dataset](https://opendata.ljmu.ac.uk/id/eprint/133) (CC BY, signed
consent) films each walk with two cameras. 200 clips of 10 of its 64 people were run through this
tool. In 50 of those walks one camera was in front and one behind.

**Cause:** MediaPipe's 3D points bend differently with the camera's side. Its picture points don't.

| Same walk, front / behind | 3D points (now) | Picture points |
|---|---|---|
| Hip width | 23 cm / 14 cm | |
| Heel to toe | 14 cm / 4 cm | |
| Knee bow, average | 3.2° in / 3.6° out | 0.3° in / 0.8° in |
| Knee bow, average gap | 6.9° | 0.8° |
| Knee bow, correlation | -0.31 | 0.83 |
| Narrow base, average | 0.59 / 1.19 | 0.67 / 0.66 |
| Knee bow, average score | 18 / 86 | 47 / 42 |
| Narrow base, average score | 85 / 16 | 76 / 77 |
| Steps a minute | 118 / 205 | 110 / 112 |

- **From the side,** 3D reads the foot about 4° toe-down at landing, so nearly everyone scores 100 on
  Heel away. The picture reads 17° toe-up, an ordinary heel strike.
- **Toe direction** can't be read from behind, where the 3D foot shrinks to 4 cm. From the front,
  Straight feet repeats well between two cameras (correlation 0.89), but Knee vs foot reads about 26°
  inside for all 10 people and scores 0.
- **Head control** doesn't show the person from any side. Between walks in opposite directions it
  correlates 0.35 from the side in 3D, 0.05 in the picture, and about -0.2 from the front.
- **Level columns** scores 80 to 90 for nearly everyone and correlates poorly between cameras.
  Healthy walkers may simply all be level, so this test can't settle it.
- **Limb cadence** never scored from the side, because the far wrist is hidden.

The picture-point figures come from a throwaway version of this exact design, not from the finished
code. Agreement between cameras isn't proof against lab equipment.

## Goals

1. Knee bow, Narrow base, Back chain / stack, Heel away and step timing are measured from the picture
   points, in both `goata/` and `ios/GoataCore`, as rules version 4.
2. A law is scored only from a side where it can be read.
3. New walks save what picture measurements need: the picture's shape and the camera's tilt.
4. A repeatable test on real skeletons shows that front and back agree.

## Non-goals

- Tuning thresholds. That needs labelled walks, and `goata rescore` applies it later.
- Importing or labelling the Liverpool walks. That's the next design.
- Changing Level columns, Limb cadence, the view cut-offs or the pose model.
- Running, or cameras at foot height or looking steeply down.

## Anti-goals

- Hiding the problem with a fixed correction per side. Front and back 3D knee readings don't rise and
  fall together, so no correction fits.
- Scoring a law from a side where the reading is known to be wrong.

## Approaches

1. **Measure from the flat picture (chosen by the owner).** Fixes the cause for four laws and the step
   timing. Trade-off: diagonal walks mostly say "can't tell", both copies of the scoring change, and
   records gain two fields.
2. **Stop scoring from behind.** Smallest change, but the front knee bow and side heel scores stay
   wrong.
3. **MediaPipe's heavier model.** Evens out the hips but not the feet or knees. On 10 walks the
   average front/back gap in Knee bow stayed at 8.2° (7.3° with today's model, 0.9° with this
   design), and it's slower on the phone.

## Design

### The flat skeleton

One new step turns each frame's picture points into a skeleton in the shape the current formulas
already take, so those formulas stay as they are. For each frame:

1. Take the picture points from `Track.image`: `x = (image_x - 0.5) × aspect`, `y = image_y - 0.5`.
2. Turn them upright by the frame's camera roll `r`:
   `x' = x cos r - y sin r`, `y' = x sin r + y cos r`.
3. Subtract the middle of the hips.
4. Scale so that mid-hip to mid-shoulder is 0.5, which keeps units close to metres. If a hip or
   shoulder is missing, the frame is missing.
5. Set z to 0.

The body axes also become flat. The view and facing still come from the 3D hips. Frame by frame
they read 97% of front clips as front, 87% of back clips as back and 76% of side clips as side. Most
of the rest read as diagonal, so those frames are skipped, not misread.

| View | Left axis | Forward axis |
|---|---|---|
| front | +x | none (zero) |
| back | -x | none (zero) |
| side, diagonal | none (zero) | +x or -x, the sign of the 3D forward axis's x |

Frames with no view have missing axes.

### Step timing

All laws use the new contacts. Each foot has one signal, chosen per frame by view:

- **Side and diagonal:** how far the ankle is ahead of mid-hip along the forward axis. A peak needs a
  prominence of **0.15**.
- **Front and back:** how much lower in the picture this ankle is than the other one, with the sign
  flipped from behind. The leading foot is lower from the front and higher from behind. A peak needs a
  prominence of **0.03**.

Each signal is missing outside its views, and events are found separately in each, then merged in
frame order. Peaks are contacts and troughs are toe-offs, as now. Events of one foot in one signal are
at least **0.6 s** apart (was 0.4 s). With the old settings, 12 of 50 side clips had an impossible step
rate; with these, none did. The tie rule for equal peaks is unchanged.

**A contact counts only while the walker travels** (owner, after the build). Take the averages over
the second before it and the second after it. The picture's mid-hip to mid-shoulder length must differ
by at least **3%**, or mid-hip by at least **0.15** of that length. Otherwise the jitter of someone
standing still in front of the camera passes for steps. All 1475 contacts in the 200 real clips stay.
Of 82 front and back clips frozen in place with their own jitter, 0 or 1 still get an overall,
depending on how much jitter is kept; without the rule, 14 or 62 did. Walking on the spot, or a camera
that follows the walker, says "not enough steps".

The label tool's contact marks use the same steps.

### Laws

| Law | Measured from | Views | In the overall |
|---|---|---|---|
| Straight feet | 3D | front (was front, back, diagonal) | yes, 2 |
| Narrow base | picture | front, back | yes, 1 |
| Knee vs foot | 3D | front (was front, back) | **no** (was 0.5) |
| Knee bow | picture | front, back | yes, 1 |
| Level columns | 3D | front, back | yes, 1 |
| Back chain / stack | picture | side (was side, diagonal) | yes, 2 |
| Heel away | picture | side (was side, diagonal) | yes, 1 |
| Limb cadence | 3D | side, diagonal | yes, 0.5 |
| Head control | 3D | side (was all) | **no** (was 1) |
| Ankle collapse | 3D | front (was front, back) | no |

- Knee vs foot becomes `experimental` with the label "Knee vs foot (exp)" (owner: it stops counting).
- **Head control becomes `experimental` too**, labelled "Head control (exp)" (owner, on
  approval). An earlier test seemed to show it worked from the side, but that rested on one unusual
  person. It's still measured and shown.
- `Law` gains one field, `flat`: true for the four picture laws. It goes into `laws.json` and the Swift
  `LawSpec`, so the choice lives in one place.
- Training still gets every law's measurement, counted or not, as now.
- Formulas, thresholds, weights of counted laws, step minimums and the 3-law minimum are unchanged.

What a walk now gets:

- **Front only:** up to 4 counted laws. **Behind only:** exactly 3, so one "can't tell" means no
  overall.
- **Side only:** law scores but no overall, because at most 2 laws count unless Limb cadence is read.
- **The L-shaped trusted route:** up to 6 counted laws. This stays the recommended way to record.
- **Diagonal only:** almost always "can't tell".

**Front-only and behind-only overalls still aren't comparable.** See the first risk.

### Arrows

(Owner, on approval.) The knee arrow's red and green come from the same reading as Knee vs foot. In 8 of 10
front walks, every coloured arrow was red. So the knee arrow is always **grey and solid**, in
`analyze --show`, the label tool and the iPhone app. It still appears only when the bend is readable,
and the foot arrow is unchanged. The outside/inside state and its colours are removed.

### Track and records

`Track` gains two fields, carried through cleaning, slicing, saving and loading:

- `aspect`: picture width divided by height, after the video is turned upright. NaN if unknown.
- `roll`: one angle per frame, in radians, 0 when the camera is level.

They're saved in the `.npz` as `aspect` (float64, shape `[1]`) and `roll` (float32, one per frame).
The `.json` keys don't change. Neither says anything about the person.

- **PC:** `aspect` comes from the decoded, upright frame. `roll` is all zeros: the PC assumes a level
  tripod, as it does today.
- **iPhone:** `PoseFrame` gains the aspect of the image given to MediaPipe. For gravity `g` in the
  camera frame, `roll = atan2(g.x, g.y)`, computed where the world points are levelled. Turning the
  phone already ends the walk, so the aspect can't change inside one.
- **Saved picture points stay as MediaPipe gave them.** Turning them before saving would push visible
  feet past the picture's edge, and cleaning would then drop them.
- **Cleaning** keeps `roll` in step with its rows and fills the frames of a bridged gap in a straight
  line, as it does for points. It doesn't smooth `roll`.

Roll matters: a 5° tilt moved Back chain by about 6.6° and Heel away by 5°, but Knee bow by 0.1° or
less. Forward or backward camera tilt isn't corrected in the picture.

### Walks saved under older rules

Walks saved before this have no picture shape, and the camera's roll can't be recovered. After
`goata rescore`, every law of such a walk says "can't tell" with the reason **`picture shape not
saved`**, and there is no overall. Hand labels stay. This affects test walks already on the iPhone. The
PC has no dataset yet.

`RULES_VERSION` becomes "4".

### Tests

- **Broken depth changes nothing:** shrinking the 3D hips to 0.6 and feet to 0.25 of their size, as
  seen from behind, leaves the four picture laws and the contacts unchanged.
- **Front equals back:** the synthetic walker at 0° and 180° gives the same Narrow base and Knee bow,
  within a tolerance for perspective.
- **Shape and roll:** the same walk stored with aspect 16:9, 9:16 and 1, or turned by 10° with the
  matching `roll`, gives the same measurements.
- **Steps:** known contacts are found from the front, back and side, and through a turn. A turn may
  lose the step at the switch but never counts one twice.
- **Views:** straight feet from behind, and back chain from a diagonal, say "can't tell".
- **Records:** both fields survive saving and loading in Python and Swift. An old record gives
  `picture shape not saved`.
- **Existing tests** of known geometry stay, with tolerances for perspective, since the synthetic
  picture is a perspective view.
- **Real walks** *(designer's call)*: a few skeletons from the Liverpool set go into
  `tests/fixtures/liverpool/`: 4 walks from front and back, and 4 from the side, with a credit file.
  They're skeletons only, about 1 to 2 MB, and keep this from coming back. The Python suite checks
  that front and back Knee bow differ by at most 2.5° on each walk and 1.2° on average.
- Fixtures are regenerated in the order AGENTS.md gives.

### Acceptance on real walks

Before merging, the finished tool scores the same 200 clips again from their saved raw skeletons, since
pose extraction doesn't change. 20 of them are also downloaded again to check the whole path from
video, which is deleted afterwards. It passes if:

| Check | Throwaway version | Pass |
|---|---|---|
| Knee bow, average front/back gap | 0.8° | ≤ 1.0° |
| Knee bow, front/back correlation | 0.83 | ≥ 0.75 |
| Narrow base, average front/back gap | 0.10 | ≤ 0.12 |
| Side clips with 90 to 135 steps a minute, of those with 4 contacts | 100% | ≥ 95% |
| Front / back clips with an overall | 98% / 88% | ≥ 95% / ≥ 85% |
| Side clips scoring both Back chain and Heel away | 90% | ≥ 85% |

On the iPhone, the README's 10° tilt check covers `roll`. It now compares Back chain / stack and Heel
away as well as Level columns.

### Documentation

- README: the law table, what each camera side can score, arrows, the two record fields, older walks,
  and the need for a level tripod at about hip height.
- AGENTS.md: which laws use the picture, and that the 3D points change with the camera's side.

## Left to the builder

- Module and function names. A small `flat` module in each language is the obvious home.
- Test tolerances for perspective, and which synthetic parameters they need.
- Which Liverpool walks become fixtures.
- Adding this branch to the workflow's push list.

## Risks

- **The overall still changes with the camera's side.** Its average front/back gap only falls from
  13.7 to 12.4 points, and the two agree on the label for about half the walks. The old errors in
  Narrow base and Knee bow were large but opposite, so they mostly cancelled out in the overall. What
  remains comes from Straight feet, which counts double and only from the front, and from Level
  columns, whose score differs by 19 points between the cameras. Compare laws, not overalls, between
  one-sided clips. The L-shaped route should help,
  because it records two sides in one walk, but that's untested.
- **One dataset, 10 people, one camera height.** Other setups may behave differently.
- **Step timing from the front needs the camera well above the feet.** At foot height both ankles
  stay level in the picture, so the law says "not enough steps".
- **Turning walks are only tested on the synthetic walker.** Check the first L-shaped recordings.
- **A walker who isn't heading straight at the camera** can look bowed or caved in on one leg. The two
  legs mostly cancel out, because the law averages both.
- **Scores will shift.** Heel away falls from about 100 to about 27 on ordinary walkers. That's the
  law's current threshold meeting a correct reading. Calibrate it after labelling.
