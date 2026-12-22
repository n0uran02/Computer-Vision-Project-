# Smart Parking Occupancy Counter

From one fixed camera, reports which marked bays are occupied, logs it over time and charts the occupancy rate.

## Run it

```
pip install -r requirements.txt
python get_data.py
python evaluate.py --config configs/lot1.yaml --labels labels/lot1.csv --mode setup --model models/lot1.json
python run.py --config configs/lot1.yaml --model models/lot1.json --out outputs/lot1
python plot_log.py outputs/lot1_log.csv --out outputs/lot1_chart.png
```

`run.py` writes an annotated video, a log (one row per second) and an event log (each bay change).

## How it meets the brief

| Brief | Where | What it does |
|---|---|---|
| One-time camera calibration | `geometry.py`, `configs/lot1.yaml`, `calibrate_lens.py` | Homography from 14 clicked line ends to a ground grid (mean error 2.3 px). Optional chessboard lens calibration for your own camera. |
| Bay ROI definition | `geometry.py`, `mark_bays.py` | The homography generates the 21 centre bays; other rows follow their painted lines. Each measuring region is shrunk to avoid the lines, and raised where front-row cars hide the row behind. |
| Background modelling (MOG2) | `MotionGate` in `pipeline.py` | Flags bays with something moving through them, so passing cars and people do not count. |
| Edge density per bay | `FeatureExtractor` | Share of Canny edge pixels after local contrast enhancement. |
| Per-bay classification | `Classifier` | Logistic regression on edge density and tonal spread, calibrated on the first 10 s of each camera. |
| Temporal smoothing | `Smoother` | 3 s vote; changes state at 70% agreement; ignores a bay for up to 10 s while something moves in it; restarts after a video cut. |
| Stretch goal | `run.py`, `plot_log.py` | Occupancy log and occupancy-rate chart. |

**Tonal spread** is the mean distance of log brightness from the bay's own median. A car mixes glass, paint and shadow; tarmac is even. The log turns a lighting change into a constant offset, and subtracting the median removes it.

**Why MOG2 does not decide occupancy alone:** it only sees change. Cars parked since the first frame become background, so it must be told the true starting state, and lighting changes look like cars.

## Results

Scored at 5 frames per second against hand labels. Frames where a car is mid-manoeuvre are not scored.
Clip 1: 36 bays, 150 s. Clip 2: 10 bays, 126 s.

Calibrated on the first 10 s, scored on the rest (`--mode setup`):

| Method | Clip 1 accuracy | Clip 1 state changes | Clip 2 accuracy |
|---|---|---|---|
| MOG2 only, given the true starting state | 90.7% | 144 | 98.6% |
| Edge density, one threshold | 92.2% | 532 | 89.4% |
| Edge density + tonal spread | 98.0% | 89 | 99.0% |
| + temporal smoothing | 98.1% | 23 | 99.0% |
| **+ MOG2 motion gate and cut reset (final)** | **98.6%** | **17** | **99.3%** |

The true number of state changes in clip 1 is 3. Average error in the occupied count: 0.35 bays (clip 1), 0.07 (clip 2).

Harder tests of the final system:

| Test | Accuracy |
|---|---|
| Clip 1, each bay judged by a model that never saw it (`--mode bays`) | 98.7% |
| Clip 2, same test | 89.3% (the white pickup's bay, P2, is missed throughout) |
| Clip 2 using clip 1's model unchanged (`--mode transfer`) | 76.1% |

## Limitations

- **Calibrate every camera.** The 76.1% shows that a model does not carry over between car parks.
- **The accuracy is somewhat optimistic.** Features and measuring regions were chosen while looking at these two clips, most bays never change state, and the same cars appear in setup and scoring. Clip 1 has 3 real state changes and clip 2 has 1. A fresh clip is needed for an independent figure.
- **Clip 1 contains a cut at 63 s** between two recordings. Two of its three changes happen at that cut.
- **Remaining errors:** partial sun on the far row reads as occupied (C7, C9, C10, 41-63 s), a black car in bright light reads as free (F1), and slow traffic beside a bay can count briefly (B6, C9, about 110 s).
- **Not tested:** night, rain, or a full day.
- `outputs/simulated_day_chart.png` uses **invented data** from `simulate_day.py` to show the day chart. Do not report it as a result.

## Use your own campus footage

1. Fix the camera (tripod or window clamp), lock focus and exposure if possible, and record. Record normal-speed video: the 3 s vote and the log times assume it.
2. `python mark_bays.py --video data/campus.mp4 --name campus` (click the corners, press `o` for occupied or `f` for free). Include both free and occupied bays.
3. `python evaluate.py --config configs/campus.yaml --labels labels/campus.csv --mode setup --model models/campus.json`
4. `python run.py --config configs/campus.yaml --model models/campus.json --out outputs/campus --start "2026-01-12 07:00:00" --log-every 60`
5. `python plot_log.py outputs/campus_log.csv --bin 15min --title "Campus car park"`

To measure accuracy on your clip, add rows to `labels/campus.csv` for the time after setup, then repeat step 3.

## Data

Both clips come from the public repository github.com/olgarose/ParkingLot. Its README states no licence for them, so cite it and check before redistributing the clips.
