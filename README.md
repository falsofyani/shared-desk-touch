# Whose Tap Was It? Audio-visual touch sensing on shared desks

A phone camera and one small microphone turn a printed sheet into a 12-key keypad. On a shared desk, other people's taps also make sounds, so a tap is accepted only when **its sound matches the moment the user's fingertip stops over a key** (within 40 ms).

This is the code, data and results of a term project for the course *Ubiquitous Sensing*.

![A tap and a hover over the same key](figures/figure2.png)

*A tap (left) makes a sound when the finger stops; a hover (right) does not. Circle: tracked fingertip. Square: key 6.*

Short clips: [taps](samples/taps.mp4) and [hovers](samples/hovers.mp4). The full recordings are in this repository's **Releases**.

## Results

Pilot with one participant: 160 taps and 33 hovers. Recorded neighbour taps were mixed in at random times.

**F1 score of tap detection**

| Neighbour taps/s | Proposed (40 ms) | Loose (250 ms) | Camera only | Sound only |
|---|---|---|---|---|
| 0 | 0.958 | 0.981 | 0.364 | 0.988 |
| 0.5 | **0.923** | 0.858 | 0.364 | 0.645 |
| 1 | **0.871** | 0.760 | 0.364 | 0.479 |
| 2 | **0.792** | 0.628 | 0.364 | 0.316 |
| 4 | **0.658** | 0.459 | 0.364 | 0.197 |

**Hovers wrongly accepted as taps** (mean of 8 random mixes; camera only: 91%)

| Neighbour taps/s | Proposed | Loose |
|---|---|---|
| 0.5 | 16% | 41% |
| 1 | 25% | 56% |
| 2 | 40% | 81% |
| 4 | 59% | 94% |

Every matched tap was given the correct key. Hovering while a neighbour taps is the main weakness.

## How it works

![System architecture](figures/figure1.png)

## Files

| File | Purpose |
|---|---|
| `make_keypad.py` | Makes the printed sheet `keypad.pdf`, `keypad_layout.json` and the prompt list `prompts.csv` |
| `mix_taps.py` | Adds recorded neighbour taps to the clean recordings at known times |
| `detect_taps.py` | The detector, the three baselines and the scoring |
| `score_hovers.py` | The hover test |
| `make_figure1.py`, `make_figure2.py` | Draw the figures |
| `tracks/` | Fingertip position on the sheet (mm) for every video frame |
| `truth/` | Time and key of every real tap |
| `results/` | `summary.csv` (F1 table), `hover.csv` (hover table), `events.csv` (every decision) |
| `RECORDING_CHECKLIST.md` | The instructions written before recording |

## Run it again

Made with Python 3.13 on Windows.

1. Install the packages:
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```
2. Download the videos from **Releases** into this folder.
3. Download Google's hand-tracking model:
   ```powershell
   Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -OutFile hand_landmarker.task
   ```
4. Run the three steps:
   ```powershell
   .venv\Scripts\python mix_taps.py --user take1.mp4 take2.mp4 take3.mp4 take4.mp4 --neighbour neighbour.mp4
   .venv\Scripts\python detect_taps.py --takes take1.mp4 take2.mp4 take3.mp4 take4.mp4 --calib calib.mp4
   .venv\Scripts\python score_hovers.py
   ```

The random mixes use fixed seeds. If the videos are newer than the files in `tracks/`, the fingertip is tracked again, which takes several minutes.

## Notes on the data

- `take1`–`take4`: 40 prompts each. The 10 "hold" prompts in each take were touched by mistake, so all 40 are scored as real taps. The hovers were recorded separately in `take5`, under different light.
- `calib`: 20 taps used to measure the delay between sound and video.
- `neighbour`: 66 taps on the desk, made by the same person as the other recordings.
- The true tap times come from the sound of the clean recordings. This favours the results without neighbour taps.
