# GoataWoataML: coaching rules (rules version 3)

Date: 2026-12-23
Status: approved by the owner on 2026-12-23, including the ankle collapse change
Builds on: the [Stage 1](2026-12-09-gait-analyzer-design.md) and
[Stage 2](2026-12-18-gait-analyzer-stage2-design.md) designs. Their guardrails still hold.

"Owner" marks the owner's decisions. "Designer's call" marks choices made in this document.

## Intent

The owner's friends reviewed the first prototype and said it doesn't judge the leg the way a
GOATA coach does. Fix the measurements **before** collecting training data, because a trained
model learns from whatever the laws measure.

Their critiques, and where each one lands:

| Critique | Result |
|---|---|
| Show an arrow for where the knee points; take points off when it points further in than the foot | New law **Knee vs foot**, plus knee and foot arrows |
| Knee points further out than the foot | Same law: clearly outside gets full marks |
| No knee collapse on load; bowing outwards is optimal | **Knee tracking** becomes **Knee bow** |
| Back chain dominance; shoulders over hips over knees from the side | **Tail back** becomes **Back chain / stack** |
| Foot straight | Already scored, unchanged |
| Foot direction from the second toe, not the big toe | Kept on the tracker's single toe point (owner) |
| Inner ankle bone high, no ankle collapse on load | **IABH** becomes **Ankle collapse**, still experimental and uncounted. The tracker has one point per ankle, so it can't see the inner ankle bone |

## Goals

1. The four law changes below, in both `goata/` and `ios/GoataCore`, as rules version 3.
2. Knee and foot arrows in `analyze --show`, the label tool and the iPhone app.
3. An overall that weights the laws by coaching priority and how well each can be read.
4. Walks saved under older rules can be brought up to date from their skeletons.

## Non-goals

- A second foot model, a second-toe estimate, or any pose model change.
- Scoring the "corner" (knee turning in at push-off). Coaches want it, but nobody asked for it yet.
- Changing the other six laws or the overall cut-offs.
- A foot detector that finds the inner ankle bone. It's a possible later project.
- Automatic threshold tuning. The owner still tunes `laws.py` from `goata report`.

## Anti-goals

- Taking points off for a knee the tracker couldn't read. Unclear means "can't tell".
- Marking a knee that turns in at push-off as a fault.
- Presenting a high score as healthy. Scores say how GOATA a walk looks.
- Arrows or scores visible during blind labelling.

## What the research found

Sonnet agents searched the web on 2026-12-23, and nine Reddit threads were read in a browser
afterwards. Reddit repeated the same cues and changed nothing here. Much of the coaching detail comes
from one coach's videos, some of it about running.

- **Knee out is for loading only.** At release "the kneecap should point in" and the heel turns
  away ([Peiffer](https://www.instagram.com/p/DYbSAQEjNBl/)).
- **Bow size.** One GOATA video gives about 22.5° outside the second-toe line
  ([video](https://www.youtube.com/watch?v=rsWgZc7DMH0)). It's the only number found.
- **Foot direction.** Every coaching source that names a toe says the second. MediaPipe's docs
  don't say which toe "foot index" is. By geometry, 1 cm sideways over a 25 cm foot is 2.3°.
- **Back chain** is "tail back, crown forward", with the hips not pushed in front of the spine
  ([deck](https://www.gomotionapp.com/canbyst/UserFiles/Image/QuickUpload/belleville-beast-dryland-foundations_086696.pdf)).
  Stacking was described for standing. No walking lean angle was found, and no body-motion
  measure validated as back chain dominance.
- **Normal walking.** Knee bend is about 10.5° at contact and 16° in early to mid stance; the
  knee sits 0.8 ± 3.2° outward at mid-stance ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10696785/)).
  Peak forward trunk lean is 3.2 ± 5° in older adults ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10730124/)).
- **Against the doctrine.** Shin bones normally twist outward, so many healthy people's feet point
  further out than their knees. No study found shows that bowing out is optimal. In knees that
  already had arthritis, an outward thrust raised the odds of it worsening about fourfold
  ([abstract](https://pubmed.ncbi.nlm.nih.gov/15593195/)).

**Can the knee's direction be read?** It has to come from the bend between hip, knee and ankle. A
simulation of one leg over four steps (0.42 m segments, true direction 10°, 1 cm random error per
frame) gave this spread, as a standard deviation:

| Knee bend | 0.5 cm steady error | 1 cm | 2 cm |
|---|---|---|---|
| 5° | 13° | 27° | 48° |
| 10° | 6° | 12° | 27° |
| 16° | 4° | 7° | 15° |

So a nearly straight leg can't be read, and a normal loading bend can only be read roughly.
MediaPipe's real steady error on walking is unknown, and the simulation gives every axis the same
error. From the front, the forward part of the bend is depth, MediaPipe's weakest axis, so real
readings may be worse.

## Approaches

1. **Fold into the current laws (chosen by the owner).** One new law, three reworked. Each fault
   counts about once. Trade-off: rows don't match the critique list one for one.
2. **One law per critique.** Easy to check against the list, but one bad knee would lower the
   overall three times.
3. **Show the new laws without counting them** until labelled walks support them. Safest against
   tracker error, but no points come off, which the friends asked for.

For the toe, the owner chose the existing point over adding a second foot tracker with big and
little toes: the likely gain is smaller than the tracker's own error, and live speed on the phone
is unproven. Phone walks keep no video, so they can't be upgraded later.

## Design

### Weights in the overall

Proposed after a second round of research. The overall becomes a weighted average of the scores that
aren't "can't tell". It still needs at least 3 counted laws, whatever their weights.

| Law | Weight | Share, front and side seen | Why |
|---|---|---|---|
| Straight feet | 2 | 20% | Coaches rank it first or second |
| Back chain / stack | 2 | 20% | In one coach's top three; hip and trunk are the easiest parts to read |
| Knee bow | 1 | 10% | Friends' priority; readable only roughly |
| Narrow base, level columns, heel away, head control | 1 each | 10% each | Taught, but no coach calls them most important |
| Knee vs foot | 0.5 | 5% | Friends' priority, but the least readable; same coaching law as the bow |
| Limb cadence | 0.5 | 5% | No coach source ranks it |
| Ankle collapse | not counted | 0% | Coaches rank the inner ankle at the top, but the tracker can't see it |

Straight feet is 31% of a front-only overall, with the two knee laws at 23% together. Back chain /
stack is 44% of a side-only one.

What the evidence says:

- **Coaches** give no numbers. Inside ankle bone high is "A number one"
  ([talk](https://www.youtube.com/watch?v=ahANKzcha6M)) and columns come "first and foremost" with
  straight feet (same talk). [Movement Recode](https://movementrecode.com/what-is-goata/) names those
  two plus back chain as its top three. These sources are one school, not independent evidence.
- **A hobby app**, [goata-gpt](https://github.com/alfredliu9/goata-gpt), weights walks from TikTok
  raters: ankle 20, feet 18, knee over pinky toe 16, heel 14, column shift 10, feet close 8, spine
  stacked 8, the rest 6. Its author calls the thresholds estimates. It has no licence, so its code
  can't be reused.
- **Clinical gait scores** mostly add their items equally, for example the
  [Edinburgh score](https://pmc.ncbi.nlm.nih.gov/articles/PMC8192632/). None validates weights for
  healthy walkers. In health surveys, weighted and unweighted totals nearly matched, r = 0.97 to 0.99
  ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9166415/)).
- **Overlapping items** count double under equal weights
  ([OECD handbook](https://www.oecd.org/content/dam/oecd/en/publications/reports/2008/08/handbook-on-constructing-composite-indicators-methodology-and-user-guide_g1gh9301/9789264043466-en.pdf)),
  which is the case for the two knee laws.
- **Readability.** Even a multi-camera system read knee rotation poorly: about 9° off, r about -0.2
  ([study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11589150/)). That argues for not counting Knee vs
  foot at all. It keeps half weight because the friends asked for points off, and because it goes
  quiet when the knee can't be read.

So the weights are three coarse steps, not percentages: the evidence supports an order, not exact
numbers. Weights live in `laws.py` as a `weight` field and reach Swift through `laws.json`.

### Shared: the loading window

Loading runs from a foot contact to 0.30 s after it, end exclusive, cut short by that foot's
toe-off. It replaces the 0.15 s window in `knee_valgus_deg`, which ends before the usual peak bend.
Both knee laws use it *(designer's call)*.

### New law: Knee vs foot (`knee_vs_foot`)

- **Measurement:** degrees the knee points further out than the foot. Positive is outside.
- **Knee direction, per frame:** the knee's level offset from the point on the hip-ankle line at the
  knee's height, as an angle in the walker's forward/outward axes.
- **Foot direction, per frame:** heel to toe, projected the same way as in `toe_out_deg`.
- **Readable frames:** seen from the walker's side, the knee is bent forward at least **10°** (180°
  minus the hip-knee-ankle angle in the forward/up plane), and every point is present. Sideways
  displacement doesn't count as bend *(designer's call)*: otherwise a straight leg that caves in
  would read as a knee pointing 90° inwards.
- **Steps:** a step's value is the mean difference over its readable loading frames. It needs at
  least 2 of them. Each foot needs at least 2 such steps, or the law is "can't tell". The result is
  the mean of the two feet's means.
- **Views:** front and back. Step-based, counted in the overall.
- **Thresholds:** 100 at +10°, 0 at -10°, so level scores 50. 22.5° is the full bow in one video;
  10° is asked for here because the reading is rough and walking loads less than running.
- **Missing reason:** `knee direction unclear`.

### Reworked law: Knee bow (`knee_bow`, was `knee_tracking`)

- **Measurement:** `knee_valgus_deg` over the new window, sign unchanged: positive is caving in.
- **Thresholds:** 100 at -5° (bowed out), 0 at +5° (caved in), so a straight leg scores 50.
  It was 100 at 0° and 0 at 10°. The spread among healthy adults is about 3°.
- Views, step rule and missing reason are unchanged.

This law compares the knee with the hip-ankle line, and Knee vs foot compares it with the foot.
They're related, so a badly caving knee lowers both.

### Reworked law: Back chain / stack (`back_chain`, was `tail_back`)

- **When:** the moment the body passes over the foot. In each stance, find the first pair of frames
  where the ankle goes from ahead of mid-hip to no longer ahead, and estimate the moment between them
  by straight-line interpolation. Fit a straight line to each angle over those two frames and any
  others within 0.05 s of the moment, and read it at the moment, so the score doesn't depend on the
  frame rate. At least half those frames, and at least 2, must be readable. If tracking was lost at
  that moment, the step isn't readable.
- **Trunk:** mid-hip to mid-shoulder against vertical, forward positive. Allowed: **0° to 8°**.
- **Thigh:** knee ahead of the same side's hip, as an angle from vertical. Allowed: **-2° to 10°**.
  A normal mid-stance bend puts the knee slightly ahead of the hip.
- **Departure:** 0 inside the allowed range, otherwise the signed distance to its nearer edge.
- **Measurement:** each step takes the larger of its two departures, keeping its sign. The result
  is the mean over steps of the absolute value, given the sign of the plain mean (positive if that
  is zero). Negative means hips too far forward or leaning back; positive means stooped or
  crouched.
- **Missing points:** a step needs the trunk and that leg's thigh. At least half the steps must be
  readable, as in the other laws.
- **Views:** side and diagonal. Step-based now, counted in the overall.
- **Thresholds:** 100 at 0°, 0 at 5° either way. That makes a 3° backward lean score 40.

Scoring needs one new law field, `two_sided`: when true, the score uses the measurement's absolute
value. It's true only here. It goes in `laws.py`, the golden `laws.json` and the Swift `LawSpec`.

The old law gave an upright walker 38. This one gives 100 from upright to 8° forward, which settles
the conflict between "stacked" and "crown forward".

### Reworked law: Ankle collapse (`ankle_collapse`, was `iabh`)

- **Measurement:** how far the ankle moves inward between landing and load, as a share of foot
  length. Per frame, take the ankle's inward offset from the heel-toe midpoint divided by the
  heel-toe length, as today. A step's value is its mean from 0.15 s to 0.30 s after contact minus its
  mean over the first 0.05 s, cut short by that foot's toe-off.
- **Why a change, not a position:** a steady tracker error mostly cancels out. In a
  [landing study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11399566/), MediaPipe's knee angle was
  about 19° off, but its change from contact only 0.2° off on average. Whether that holds for ankles
  is unknown.
- **Steps:** each foot needs at least 2 steps with a readable frame in both windows. The result is
  the mean of the two feet's means.
- **Thresholds:** 100 at 0, 0 at 0.10 (2.5 cm on a 25 cm foot).
- Views, missing reason and the experimental flag are unchanged. It stays out of the overall.

### Names and order

The laws whose meaning changes get new keys, so old labels can't be mistaken for the new meaning.
The order is: straight feet, narrow base, knee vs foot, knee bow, level columns, back chain / stack,
heel away, limb cadence, head control, ankle collapse. The overall can now use nine laws.

### Arrows

Each leg gets two arrows of equal length: one from the knee (knee direction), one from the toe
(foot direction).

```
      o  knee
     /|
    / |          green: knee outside the foot
   v  o  heel    red:   knee inside the foot
      |          grey:  not loading
      v  foot
```

- **Drawn as if seen from above at an angle.** Seen level from the front, an arrow pointing at the
  camera is only a dot. So the sideways part keeps its size, and the part towards the camera is
  drawn downwards at half size. The same rule covers every view of the video. The label tool's
  front view uses it too; its side and top views use their normal projection.
- **Knee arrow shown** only when that frame is readable by the rule above.
- **Colour:** the knee arrow is green or red only while the leg looks loaded: its ankle is the lower
  of the two and is ahead of mid-hip. This needs one frame, so it works live. It's only a guide; the
  score uses the detected steps. Level counts as green. The foot arrow keeps the leg's colour.
- **No colour-only meaning:** when red, the arrow is also dashed.
- **Where:** `analyze --show`, the label tool when scores are shown, and the live iPhone view. **Blind
  review draws no arrows.** On the phone, directions come from the levelled skeleton.

### Walks saved under older rules

Old records lack the new law, so today the label tool and trainer would crash on them.

- New command `goata rescore [DATASET]`: re-scores every record whose `rules_version` isn't current
  from its saved skeleton, and rewrites the measurements, scores, overall and version.
- `auto` walks get fresh rule labels. `trusted` and `corrected` walks keep the overall label and the
  labels of laws that still exist; labels of the three renamed laws are dropped, and the owner sets
  them again. A `corrected` walk's labels count as the owner's even where they match the old rules,
  because the owner saved that review *(designer's call)*.
- `goata label` and `goata train` stop with "run `goata rescore`" if any record is out of date.
  `goata report` keeps working and gives the same advice in place of "Re-analyze old videos".
- A record from **newer** rules than this tool is never rewritten: the command stops and says to
  update the tool.

This also makes later threshold tuning usable for phone walks, which have no video to re-analyze.

### Close-up foot clip

The README's recording steps gain an optional second clip per consenting walker: barefoot, phone near
ankle height, feet and lower legs in view, about five steps towards the phone and five away. It isn't
analyzed. The owner keeps it with the original videos, outside `dataset/`, as material for a later foot
detector.

### Tests and fixtures

- The synthetic walker gains a knee bend and a knee direction. Known shapes must give known
  results: knee 10° outside scores 100, level 50, 10° inside 0; a straight leg is "can't tell"; a
  knee that turns in only after loading changes nothing.
- Bow: 5° out, straight and 5° in score 100, 50 and 0.
- Stack: upright and 5° forward score 100; 3° back scores 40; a stoop, a crouch and hips pushed
  forward lose points.
- An ankle that is off by a constant amount scores 100; one that moves in 0.05 under load scores 50.
- The golden walks cover all four laws with real scores, not only "can't tell", in both languages.
- The overall uses the weights, leaves out "can't tell" laws, and still needs 3 counted laws.
- Rescoring updates old records and keeps human labels. Blind review draws no arrows.
- `RULES_VERSION` becomes "3", with fixtures regenerated in the order AGENTS.md gives.
- The README describes the new laws, the weights, the arrows, `goata rescore` and the close-up clip.

## Left to the builder

- Arrow length, line widths, exact colours within each display's palette, and whether the live arrow
  needs smoothing.
- How the live app passes levelled directions to the stick figure.
- Growing the preview panel to fit ten rows.
- Synthetic walker parameter names and which golden cases gain a bend.

## Risks

- **The knee may rarely be readable on a real walk.** Then Knee vs foot mostly says "can't tell".
  Check it on the first trusted clips before collecting many.
- **A steady tracker error can still produce a wrong reading** that passes the 10° bend rule. If
  `goata report` shows poor agreement with trusted labels, mark the law experimental.
- **Every threshold here is a starting guess.** Healthy walkers may score low on both knee laws by
  design, because the doctrine asks for more than normal anatomy gives.
- **The weights are a judgement, not a finding.** Revisit them once labelled walks show which laws
  agree with the owner. `goata rescore` applies a change to saved walks.
- **A one-sided view leans on one law:** back chain / stack is 44% of a side-only overall.
