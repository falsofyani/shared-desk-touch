# Recording checklist

Allow about one hour. You need: one phone, a stand, the printed keypad, tape, a ruler and a quiet room.

## 1. Print

- [ ] Print [keypad.pdf](keypad.pdf) on A4, landscape, at **100% / Actual size** (not "Fit to page").
- [ ] Measure the line at the bottom of page 1. It must be **100 mm**. If not, fix the print scale.
- [ ] Page 2 is your prompt list. Keep it beside you, outside the camera view.

## 2. Set up

- [ ] Tape the keypad flat to the desk. Loose paper rustles.
- [ ] Fix the phone about 40 cm above the sheet. All four black markers must be visible and sharp.
- [ ] Video: 1080p, 60 fps. Lock focus and exposure.
- [ ] Turn off noise reduction, audio zoom and automatic gain if your camera app has these settings.
- [ ] Silence notifications. Turn off fans and music.
- [ ] Do not move the phone, stand or sheet until every recording is finished.
- [ ] Write down: phone model, app, video settings, phone height, desk material, lighting, room.

## 3. Test clip

- [ ] Record 10 seconds: hand away for 3 seconds, then 5 taps.
- [ ] Play it back. Each tap is clearly audible, and your fingertip stays visible.

## 4. Record (keep the original files)

| File name | What to record |
|---|---|
| `calib.mp4` | 20 firm taps on key 6, about 1 second apart |
| `take1.mp4` to `take4.mp4` | One take from the prompt list each (prompts 1-40): 30 taps and 10 HOLDs |
| `neighbour.mp4` | 60 neighbour taps (see below) |
| `live.mp4` | Optional: right hand uses the keypad, left hand taps outside the view |

**For every take**
- [ ] Keep your hand out of view for the first 3 seconds, so all markers can be seen.
- [ ] Use one index finger and leave about 2 seconds between prompts.
- [ ] Lift your finger clearly between prompts.
- [ ] **HOLD** means: move to the key, stop just above it for about 1 second, do not touch, then lift.
- [ ] If you make a mistake, note the take and prompt number. Do not repeat that prompt.

**For the neighbour recording**
- [ ] Leave the phone exactly where it is and use the same settings.
- [ ] Tap the bare desk 50-100 cm from the sheet, outside the camera view.
- [ ] Stay silent for the first 3 seconds, then leave about 1 second between taps.
- [ ] Vary it: 20 soft, 20 medium, 20 firm. Use different spots.
- [ ] Make no other sounds. Anything loud may be counted as a tap.

## 5. Copy and mix

Copy the original files into this folder by USB. Messaging apps compress video and change the sound.

```powershell
.venv\Scripts\python mix_taps.py --user take1.mp4 take2.mp4 take3.mp4 take4.mp4 --neighbour neighbour.mp4 --expect 60
```

- [ ] The script should find 60 taps. Listen to `mixed/neighbour_clips.wav` to confirm.
- [ ] Too many found: add `--threshold 60`. Too few: add `--threshold 15`.
- [ ] If it warns about distortion, record that file again with softer taps.

The results are in `mixed/`. Each `.csv` lists the exact time of every added neighbour tap. The number after `_r` is the average number of neighbour taps per second; `_r0` has none.

## 6. Detect and score

**Once only:** download Google's hand-tracking model (about 8 MB) into this folder.

```powershell
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -OutFile hand_landmarker.task
```

Then run:

```powershell
.venv\Scripts\python detect_taps.py --takes take1.mp4 take2.mp4 take3.mp4 take4.mp4 --calib calib.mp4
```

- [ ] **Check the true taps.** `truth/take1.csv` and the others list when you really tapped, taken from your clean recordings. Each take should have 30. If the script reports a different number, fix the file (one line per real tap) and run it again.
- [ ] "Hand seen in" should be high, except for the first 3 seconds. If it is low, improve the lighting or move the phone.
- [ ] Results are in `results/summary.csv`. `results/events.csv` lists every decision, for finding mistakes.
- [ ] If you record a take again, delete its file in `truth/`.

| Method in the results | Meaning |
|---|---|
| `matched` | The proposed system: sound and finger stop within 40 ms |
| `loose` | The same with a 250 ms window |
| `camera_only` | Every finger stop on a key counts as a tap |
| `sound_only` | Every tap sound counts; it cannot name the key |

Choose settings such as `--window` using takes 1-2 only, then report takes 3-4 with those settings unchanged.