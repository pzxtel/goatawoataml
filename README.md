<img src="assets/icon.svg" width="64" height="64" alt="">

# GoataWoataML

GoataWoataML is an open-source Windows command-line tool for studying gait. It uses
MediaPipe Pose to turn a walking video into a 3D skeleton track and score it against
GOATA (Greatest Of All Time Actions) movement rules. You can review and label walks
and compare a trained model with the rules.

This project is not medical advice.

## Getting started

Install uv and run this from the repository root on Windows.
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
uv sync
```

uv uses the project's pinned Python 3.12. It runs on the CPU. The first `analyze`
downloads the full MediaPipe Pose Landmarker model. It reuses the cached
`models/pose_landmarker_full.task` on later runs.

## Record a trusted walk

1. Record yourself or someone who has agreed to be recorded. Put the phone on a
   tripod at hip height and keep it level.
2. Use 1080p at 30 or 60 fps. Frame one walker and keep their whole body, including
   both feet, in view through the entire route.
3. Walk about five steps toward the camera, turn, then walk about five steps across
   the frame. Record the L-shaped route in one clip so it includes a front and a
   side view.

If an iPhone clip fails to decode, choose **Most Compatible** under
**Settings → Camera → Formats** and record again in H.264.

## Analyze

```powershell
uv run goata analyze walk.mov
uv run goata analyze walk.mov --show
```

Use a made-up group code per consenting walker and reuse it for their clips. The
code is public dataset metadata. Supply `--group` whenever you use `--trusted`.
Replace the example filenames with your own paths.

If you will label the trusted walks yourself, redirect the rule readout to
`$null` in PowerShell and leave off `--show`. Errors still appear on the console.

```powershell
uv run goata analyze owner-walk-1.mov owner-walk-2.mov --trusted --group p01 > $null
uv run goata analyze guest-walk-1.mov guest-walk-2.mov --trusted --group p02 > $null
```

`analyze` prints a readout and saves one record per continuous cleaned tracking
stretch. A long loss of tracking can split a clip into several records.
The command continues to later clips if one fails and exits with an error status
after the batch. Check which records were saved before retrying a failed clip.
`--show` replays the first cleaned stretch of each clip with a skeleton overlay
and scores that update as it plays. The preview runs on screen only. Press **Q**
to close it.

## Label

```powershell
uv run goata label
```

The tool queues walks without an overall label first, with unlabelled trusted walks
at the front. It replays the skeleton and marks foot contacts. The front, side and
top views follow the walker's body as they turn. The video panel shows the
original camera footage during blind review.

| Key | Action |
| --- | --- |
| Up / Down | Select a law or the overall row |
| G / W | Label the selected row GOATA or WOATA |
| C | Label a law “can't tell” |
| B | Label the overall row borderline |
| V | Cycle through body-relative front, side and top views |
| Space | Play or pause |
| N | Save and open the next walk |
| Q | Save and quit |
| Close window | Discard edits to the current walk and quit |

- **Trusted** walks start with empty labels. Blind review hides rule scores and
  plays the linked original clip beside the skeleton when the file is available.
  Keep each original clip at its recorded path for review.
- **Auto** walks start with labels from the rules. Review shows the skeleton and
  rule scores. Saving in the label tool marks the walk **corrected**.
- **Corrected** walks keep their reviewed labels and show the rule scores when
  reopened.

## Train and report

```powershell
uv run goata train
uv run goata report
```

`train` uses law measurements and observed views to predict the overall label.
It needs at least two different overall labels across trusted and corrected
walks. It excludes auto labels.

To compare against the rules, provide trusted walks with overall labels from at
least two people with distinct group codes. Their scores must use the current
rules version. Each evaluation fold holds out one person's trusted walks and
excludes that entire group from training. Every fold needs at least two classes
left to train on. The comparison reports model accuracy, rule accuracy and rule coverage
on the same held-out walks. A final model can still be trained when evaluation
is unavailable if the full training set has at least two classes.

`report` shows dataset counts, label coverage, per-law agreement with trusted
labels and measurement summaries by rules version. It displays the last saved
model report from `models/`. Those model results describe the run that produced
them. If training cannot fit a new model, it keeps any previously saved model
and report.

After changing the rules version, re-analyze the original clips into a fresh
directory with `analyze --dataset` and pass that directory to `label`, `train`,
and `report`. Label the trusted set again before training. Keep the earlier
dataset if you want to compare the results.

## Walk records and privacy

`dataset/` is published as-is, including skeleton tracks, metadata and any group
codes. Each walk has a random ID shared by two files.

- `<id>.npz` stores 33 landmark positions per tracked frame in 3D world and 2D
  image coordinates, plus visibility and frame timestamps.
- `<id>.json` stores walk metadata, including duration, frame rate, foot contacts
  counted, views, source, trust, group code, rules version, measurements, scores
  and labels.

Records contain no video, pixels, face images, source filenames, video paths or
capture dates. Keep original clips outside `dataset/`. Trusted video paths live
only in the Git-ignored `private/videos.json`, outside the dataset. The tool
never identifies, matches or re-identifies people.

## Scoring laws

Scores range from 0 (WOATA) to 100 (GOATA). A law reports “can't tell” with a
reason when the camera view, step count or landmark visibility is insufficient.
Step-based laws need at least four foot contacts in supported views, with at
least two per foot. The overall score averages the scored non-experimental laws
and needs at least three. IABH is experimental and excluded from that average.
The thresholds are starting estimates. [Scoring rules](goata/laws.py)

| Law | Measurement | Camera views |
| --- | --- | --- |
| Straight feet | Toe-out angle relative to the body's forward axis at mid-stance | Front, back, diagonal |
| Narrow base | Ankle spacing at contacts divided by hip width | Front, back |
| Knee tracking | Inward knee angle relative to the hip-to-ankle line during loading | Front, back |
| Level columns | Larger of the average shoulder and hip tilts | Front, back |
| Tail back | Forward trunk lean from vertical | Side, diagonal |
| Heel away | Heel-to-toe pitch at foot contact | Side, diagonal |
| Limb cadence | Correlation of forward and backward motion between opposite wrists and ankles | Side, diagonal |
| Head control | Vertical and lateral head wobble relative to the pelvis, scaled by estimated body height | Front, back, side, diagonal |
| IABH (inside ankle bone high, experimental) | Inward ankle offset from the heel-to-toe midpoint, scaled by foot length | Front, back |

Created in [T3 Code](https://t3.codes).
