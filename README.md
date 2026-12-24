<img src="assets/icon.svg" width="64" height="64" alt="">

# GoataWoataML

GoataWoataML is an open-source Windows command-line tool for studying gait. It uses
MediaPipe Pose to turn a walking video into a skeleton track and score it against
GOATA (Greatest Of All Time Actions) movement rules. You can review and label walks
and compare a trained model with the rules. An [iPhone app](#iphone-app) scores a
walk live with the same rules.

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
   tripod at about hip height and keep it level, sideways and front to back. The PC
   tool takes the camera as level, so a tilted phone changes the angles it reads. From
   the front or back, steps are found from which foot is lower in the picture, so the
   camera has to be well above the feet.
2. Use 1080p at 30 or 60 fps. Frame one walker and keep their whole body, including
   both feet, in view through the entire route.
3. Walk about five steps toward the camera, turn, then walk about five steps across
   the frame. Record the L-shaped route in one clip so it includes a front and a
   side view.

If an iPhone clip fails to decode, choose **Most Compatible** under
**Settings → Camera → Formats** and record again in H.264.

### Optional close-up of the feet

After the main clip you can record a second one, only of people who agreed to it.
The walker is barefoot. Put the phone near ankle height, keep their feet and lower
legs in view, and record about five steps towards the phone and five away. Name it
like `p01-feet.mov` and keep it with the original videos, outside `dataset/`. Don't
run `analyze` on it: it is for a foot detector that doesn't exist yet.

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
`--show` replays the first cleaned stretch of each clip with a skeleton overlay,
[knee and foot arrows](#knee-and-foot-arrows) and scores that update as it plays.
The preview runs on screen only. Press **Q** to close it.

### Knee and foot arrows

Each leg has two arrows, seen as if from above at an angle. The side and top views of
the label tool instead show them from the side and from straight above.

- The arrow at the toe shows where the foot points, in the leg's colour.
- The arrow at the knee shows where the knee points. It appears only when the knee
  is bent forward enough to read. It is always grey.

`analyze --show`, the [label tool](#label) and the [iPhone app](#iphone-app) draw
the arrows.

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
  Blind review draws no arrows either. Keep each original clip at its recorded path
  for review.
- **Auto** walks start with labels from the rules. Review shows the skeleton,
  [arrows](#knee-and-foot-arrows) and rule scores. Saving in the label tool marks the
  walk **corrected**.
- **Corrected** walks keep their reviewed labels and show the arrows and rule
  scores when reopened.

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
excludes that entire group from training, along with every walk that has no group
code, since it could be the same person's. Every fold needs at least two classes
left to train on. The comparison reports model accuracy, rule accuracy and rule coverage
on the same held-out walks. A final model can still be trained when evaluation
is unavailable if the full training set has at least two classes.

`report` shows dataset counts, label coverage, per-law agreement with trusted
labels and measurement summaries by rules version. It displays the last saved
model report from `models/`. Those model results describe the run that produced
them. If training cannot fit a new model, it keeps any previously saved model
and report.

When the scoring rules change, score the saved walks again:

```powershell
uv run goata rescore
```

Until you run it, `label` and `train` refuse older walks, and `report` warns about
them.

`rescore` works from the saved skeletons, so it needs no video and also works for
walks from the iPhone app. Give it a folder if yours isn't `dataset`. It overwrites the
old scores, so copy `dataset/` first if you want to keep them. Hand labels stay,
except labels for laws that have been renamed; it says how many walks lost some, and
you can add them again with `label`. If any walk was scored by a newer version of
the tool, `rescore` changes nothing: update the tool.

Walks saved before rules version 4 don't hold the picture's shape, so after `rescore`
every law says "can't tell" (`picture shape not saved`) and there is no overall. To
replace them:

- Run `analyze` on a PC clip again, with the same `--trusted` and `--group` as before,
  or record the walk again on the iPhone.
- The new walk has no hand labels. Add them with `label`.
- Delete the `.npz` and `.json` of every old walk you replaced or labelled, even one
  you can't replace. Otherwise `train` still uses a labelled one, with no measurements.
- Delete an old iPhone walk from the phone's `dataset` folder in Files too. If you
  don't, the next [copy](#copy-walks-to-the-pc) brings it back, and `label` and `train`
  refuse to run until you `rescore` again.

## Walk records and privacy

`dataset/` is published as-is, including skeleton tracks, metadata and any group
codes. Each walk has a random ID shared by two files.

- `<id>.npz` stores 33 landmark positions per tracked frame in 3D world and 2D
  image coordinates, plus visibility and frame timestamps. It also stores the
  picture's shape (width divided by height) and the camera's sideways tilt in each
  frame. The PC tool saves the tilt as zero.
- `<id>.json` stores walk metadata, including duration, frame rate, foot contacts
  counted, views, source, trust, group code, rules version, measurements, scores
  and labels.

Records contain no video, pixels, face images, source filenames, video paths or
capture dates. Keep original clips outside `dataset/`. Trusted video paths live
only in the Git-ignored `private/videos.json`, outside the dataset. The tool
never identifies, matches or re-identifies people.

MediaPipe itself tries to send usage statistics to Google. On Windows this tool
blocks them: nothing reaches Google. On Linux and macOS it doesn't.

## Scoring laws

Scores range from 0 (WOATA) to 100 (GOATA). They say how GOATA a walk looks, not
whether it is healthy, and the thresholds are starting guesses.
[Scoring rules](goata/laws.py)

A law reports “can't tell” with a reason when the camera view, step count or
landmarks can't support it, or the pose rate is under 15 frames per second. Every
law needs at least four foot contacts in the walk. Level columns, limb cadence and
head control also need a second of supported view. The other laws need at least two
contacts per foot in supported views. A contact counts only while the walker comes
nearer, moves away or crosses the picture. So standing still, walking on the spot and
a camera that follows the walker usually give "not enough steps".

The overall score is a weighted average of the scored laws and needs at least three.
Experimental laws are shown but left out of it. The tracker has one ankle point and
can't see the inner ankle bone, so Ankle collapse only estimates how far the ankle
moves inward.

MediaPipe gives each point in the picture and as an estimate in 3D. The 3D estimate
changes with the side the camera is on, so foot contacts and four laws are read from
the picture points instead.

| Law | Weight | Measurement | Camera views | Read from |
| --- | --- | --- | --- | --- |
| Straight feet | 2 | Toe-out angle relative to the body's forward axis at mid-stance | Front | 3D |
| Narrow base | 1 | Ankle spacing at contacts divided by hip width | Front, back | Picture |
| Knee vs foot (experimental) | none | How much further out than the foot the bent knee points during loading | Front | 3D |
| Knee bow | 1 | Angle of the knee in or out from the hip-to-ankle line during loading; bowed out scores higher | Front, back | Picture |
| Level columns | 1 | Larger of the average shoulder and hip tilts | Front, back | 3D |
| Back chain / stack | 2 | How far the trunk or thigh angle leaves its range as the body passes over the foot | Side | Picture |
| Heel away | 1 | Heel-to-toe pitch at foot contact | Side | Picture |
| Limb cadence | 0.5 | Correlation of forward and backward motion between opposite wrists and ankles | Side, diagonal | 3D |
| Head control (experimental) | none | Vertical and lateral head wobble relative to the pelvis, scaled by estimated body height | Side | 3D |
| Ankle collapse (experimental) | none | Inward movement of the ankle over the foot from landing to loading, scaled by foot length | Front | 3D |

### What a walk can score

| Walk | Counted laws it can score | Overall |
| --- | --- | --- |
| Towards the camera | Straight feet, Narrow base, Knee bow, Level columns | If three of them score |
| Away from the camera | Narrow base, Knee bow, Level columns | Only if all three score |
| Across the frame | Back chain / stack, Heel away, Limb cadence | Usually none: the far wrist is often hidden, which stops Limb cadence |
| L-shaped, towards then across | All of the above | The recommended way to record |
| Diagonal | Limb cadence | None |

Don't compare overall scores of one-sided walks filmed from different sides: they
count different laws. In tests on 10 people from one public dataset, with one camera
height, Narrow base and Knee bow agreed between a camera in front and one behind, and
Level columns often did not. Nothing has been checked against lab equipment. Walks
with a turn have only been tested on a synthetic walker: at the turn a step can be
missed, or counted twice.

## iPhone app

The app reads the back camera, draws a stick figure with
[knee and foot arrows](#knee-and-foot-arrows) on the walker and scores the walk law
by law while they walk. It saves each walk as the same skeleton-only
record the PC tool uses. The [checklist](#on-device-checklist) passed on an iPhone
with rules version 3. The app has not been run on a phone with rules version 4.

It needs iOS 15 or later. A free Apple ID is enough; you don't need a Mac.

### Get the .ipa

The `.ipa` is the app file. GitHub builds it, without a signature. For AltStore,
download it on the iPhone in Safari, at step 7 below. For Sideloadly, download it on
the PC.

1. Sign in to GitHub and open the [`ios` runs for
   `master`](../../actions/workflows/ios.yml?query=branch%3Amaster).
2. Open the latest run with a green tick.
3. Under **Artifacts**, download `GoataWoataML-unsigned.ipa`. It is the `.ipa`
   itself, not a zip.

Artifacts expire after 90 days, GitHub's
[default](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts).
If there is no recent build, [run the workflow yourself](#after-updates).

### Install with AltStore

A signer signs the app with your Apple ID and puts it on the phone. Type your
Apple ID password only into the signer or Apple's own software.

AltStore is a signer that runs on the phone, helped by AltServer on the PC.
AltStore [needs iOS 17.4 or later](https://faq.altstore.io/release-notes/altstore).
On 22 December 2026 its FAQ and release notes did not mention iOS 27, so iOS 27
support is not confirmed there.

Follow [AltStore's Windows
instructions](https://faq.altstore.io/altstore-classic/how-to-install-altstore-windows).
In short:

1. Install iTunes from the Microsoft Store. iCloud is not needed. AltStore's
   [troubleshooting guide](https://faq.altstore.io/altstore-classic/troubleshooting-guide)
   says the opposite: iTunes and iCloud straight from Apple, with the Store versions
   uninstalled first. Try that next if the phone isn't found.
2. Install AltServer and run it as administrator. If the Windows firewall asks, allow
   it on private networks.
3. Connect the iPhone by USB, tap **Trust** on it and sign in to iTunes. Click the
   phone's icon in iTunes, then **Summary**, and under **Options** turn on syncing
   over Wi-Fi.
4. Click the AltServer icon at the right end of the taskbar (it may be behind the
   **^** arrow), choose **Install AltStore** and pick the phone. Sign in with your
   Apple ID.
5. On the iPhone, trust your Apple ID under **Settings → General → VPN & Device
   Management** (the name varies between iOS versions).
6. Turn on **Settings → Privacy & Security → Developer Mode**. The phone
   restarts; then confirm and enter your passcode
   ([Apple's steps](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device)).
   The switch is normally missing until AltStore is on the phone. If it still isn't
   there, open AltStore once and reopen Settings.
7. On the iPhone, [download the `.ipa`](#get-the-ipa) in Safari. In AltStore, open
   **My Apps**, tap **+** and choose it from Downloads. AltServer must be running,
   with the phone on the same Wi-Fi or connected by USB.

A free Apple ID allows [3 sideloaded apps at a time and each lasts 7
days](https://faq.altstore.io/altstore-classic/your-altstore), and
[10 App IDs a week](https://faq.altstore.io/altstore-classic/app-ids).

### Or install with Sideloadly

[Sideloadly](https://sideloadly.io/) installs the `.ipa` from the PC. Its
[FAQ](https://sideloadly.io/faq.html) says it "should support" up to iOS 27+.
It needs iTunes and iCloud downloaded from the links on its site; remove the
Microsoft Store versions first. That conflicts with AltStore's step 1, so pick one
signer.

Connect the phone, drag the `.ipa` into Sideloadly, enter your Apple ID and start.
Then trust your Apple ID and turn on Developer Mode as in steps 5 and 6. If the first
install fails asking for Developer Mode, turn it on and install again.

### Every 7 days

An expired app does not open. Saved walks stay on the phone as long as you don't
delete the app.

- **AltStore:** keep AltServer running on the same Wi-Fi, or connect by USB, and
  tap **Refresh All** in **My Apps**. Background refresh is not guaranteed. If
  AltStore itself has expired, install it again from AltServer
  [without deleting it](https://faq.altstore.io/altstore-classic/altserver).
- **Sideloadly:** leave its auto-refresh on, with the PC running and the phone connected
  by USB, or on the same Wi-Fi with step 3's Wi-Fi sync on. Or install the same `.ipa`
  again over the app with the same Apple ID.

**Deleting the app deletes its walks.**
[Copy them to the PC](#copy-walks-to-the-pc) first, and before using AltStore's
**Deactivate** too. That removes the app from the phone; AltStore says it [backs up the
data and restores it](https://faq.altstore.io/altstore-classic/activating-apps), which
is untested here.

### Film a walk

1. Put the phone still on a stand at hip height, portrait or landscape, and open
   the app. Allow the camera. Don't lean it forward or back: the app corrects a
   sideways tilt only.
2. Walk with the whole body in view, feet included. In one go, walk towards the
   phone and then across in front of it, so that both front-view and side-view
   laws can be [scored](#what-a-walk-can-score). Stay in view for at least 5 seconds.
   Landscape from further back fits a walk across better; choose it before you start,
   because turning the phone ends the walk.

Scores appear during the walk. A law that says **can't tell** gives a reason:
`no … view` (walk in one of the named directions), `not enough steps`, `feet not
visible`, `body not visible`, `knee direction unclear` or `frame rate too low`. The
overall needs three counted laws.

Leaving the picture ends the walk. So does losing sight of the hips for more than a
quarter of a second, which splits one walk into two. Each part is saved only if it
lasted at least 2 seconds; the app says nothing about splits or parts it drops. After
a save the scores stay under **Last walk** and **Walks saved** goes up. The bottom
line shows poses a second; under 15 it also says **Too slow for heel timing**.

Keep the app on screen. The phone does not auto-lock while the camera runs, and
locking it, switching apps or turning it ends the walk.

### Copy walks to the PC

The walks are in the app's `dataset` folder, visible in the iPhone's Files app
under **On My iPhone → GoataWoataML**. With the [Apple Devices
app](https://support.apple.com/en-us/120402) on the PC:

1. Connect the iPhone by USB and open **Files** in Apple Devices.
2. Select GoataWoataML, select `dataset`, click **Save** and choose a temporary
   folder.
3. Copy the `.npz` and `.json` files into this repository's `dataset/`; create it if
   it is missing. Each walk needs both files.

**If Windows says the files already exist, choose Skip.** Walks stay on the phone, so
every copy brings the old ones again, and replacing a `.json` erases the labels you
gave it.

Saving a whole folder this way is untested. If it doesn't work, try [iTunes file
sharing](https://support.apple.com/en-us/120403), or use the iPhone's Files app to copy
`dataset` to a USB drive or a cloud folder the PC can open. Check that the files are on
the PC before you delete the app.

```powershell
uv run goata report
uv run goata label
```

These records say `source: live`. `label` shows their skeletons without video.

### App privacy

A record holds the skeleton, scores and the walk metadata described
[above](#walk-records-and-privacy). The app writes no video, photos or location.

The pose library, MediaPipe, sends usage statistics to Google and [has no off
switch](https://github.com/google-ai-edge/mediapipe/issues/6291). The app blocks
the address they go to, but the refused connection attempt can still show Google
the phone's IP address. The PC tool [blocks them
too](#walk-records-and-privacy).

### After updates

After a major iOS update, update AltStore and AltServer (or Sideloadly), install
the app again over the old one if it no longer opens, and run the checklist. A new
signer can lag behind a new iOS by days or weeks.

To build the app yourself, use the [`ios` workflow](.github/workflows/ios.yml);
it is the build. It runs on pushes to `master`, `2026-12-18-gait-analyzer-stage2`,
`2026-12-23-coaching-rules` and `2026-12-23-flat-picture`.
Once it is on the default branch it also runs monthly and by hand: open it under
**Actions** and click **Run workflow**. GitHub [stops monthly
runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/disable-and-enable-workflows)
after 60 days without activity in the repository; click **Enable workflow** to start
them again.

### On-device checklist

- [ ] The app installs, opens and asks for the camera. It shows "Walk past the
  camera with your whole body in view." and soon a pose rate, about 30.
- [ ] Someone walks past for 5 seconds or more. The stick figure sits on their
  body, the dot says **Tracking**, and "not enough steps" gives way to scores.
  (A figure but never **Tracking** is a bug: report it.)
- [ ] After a walk towards the phone and then across, the overall score is readable
  from 2 to 3 m away.
- [ ] They leave the picture. It says **Not tracking**, the scores stay under
  **Last walk** and **Walks saved** goes up by 1.
- [ ] The pose rate stays at 15 a second or more.
- [ ] The same walk with the phone level and then rolled about 10° gives Level
  columns, Back chain / stack and Heel away within a few points.
- [ ] The arrows start on the knee and toe and follow the leg.
- [ ] Walking past also works in landscape, turned each way.
- [ ] Turning the phone more than 2 seconds into a walk saves it and starts a new
  one.
- [ ] Pressing the side button during a walk, then unlocking: **Walks saved** has
  gone up by 1 and the camera runs again.
- [ ] Left open longer than the auto-lock time, the screen stays on.
- [ ] With VoiceOver, each law row is read once, for example "Straight feet: 88
  out of 100, goata."
- [ ] In Files, `dataset` holds one `.npz` and one `.json` per saved walk and
  nothing else.
- [ ] The copied records pass `uv run goata report` and open in
  `uv run goata label`.

Created in [T3 Code](https://t3.codes).
