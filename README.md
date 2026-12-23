# Intersection Traffic & Anomaly Monitoring System

Prototype system for monitoring fixed-CCTV intersection and roadway traffic using **YOLO11n**, **ByteTrack**, **OpenCV**, **Pandas**, and **Streamlit** on the **2021 AI City Challenge (Track 1 & Track 4)** datasets.

## Team Structure

- **Member 1 (`xsenola00`) — Detection & Tracking Pipeline:** `src/detection_tracking/`
- **Member 2 (`xadsayb00`) — Spatial Regions & Movement Analysis:** `src/spatial_analysis/`, `configs/cameras/`
- **Member 3 (`xcoskua00`) — Anomaly Alerts, Dashboard & Evaluation:** `src/anomaly/`, `src/dashboard/`, `scripts/evaluate_track*.py`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Detection & Tracking (`xsenola00`)

Place Track 1 videos under `data/track1/` (ignored by git) and run on a single video or in batch:

```bash
# Single video
python scripts/run_tracking.py --video data/track1/sample.mp4 --save-video --max-frames 300

# Batch across all Track 1 clips
python scripts/run_batch_tracking.py --input-dir data/track1 --recursive --skip-existing
```

### Shared Tracking Output Schema

`run_tracking.py` exports a CSV with the following columns for downstream modules:

| Column | Description |
| --- | --- |
| `frame_id` | 0-based video frame index |
| `timestamp_sec` | Frame timestamp in seconds (`frame_id / video_fps`) |
| `track_id` | Persistent ByteTrack vehicle ID |
| `class_id` / `class_name` | COCO vehicle class (`car`, `motorcycle`, `bus`, `truck`) |
| `confidence` | Detection confidence score |
| `x1, y1, x2, y2` | Bounding box pixel coordinates |
| `cx, cy` | Bounding box center coordinates |
| `bx, by` | Bounding box bottom-center coordinates (for lane/ROI polygon checks) |

## 2. Spatial Regions & Movement Analysis (`xadsayb00`)

1. Define camera-specific lane, entry, exit, and ROI polygons (configs for all 20 AI City Track 1 cameras are in `configs/cameras/cam_1.yaml` .. `cam_20.yaml`):

```bash
python scripts/define_zones.py --video data/track1/cam_1.mp4 --camera-id cam_1
```

2. Run lane association, left/right/straight movement classification, and unusual-trajectory detection:

```bash
# Single clip
python scripts/run_spatial_analysis.py \
  --tracks-csv outputs/tracks/cam_1.csv \
  --camera-config configs/cameras/cam_1.yaml \
  --video data/track1/cam_1.mp4 \
  --save-video

# Batch across all 31 Track 1 clips
python scripts/run_batch_spatial_analysis.py \
  --tracks-dir outputs/tracks \
  --cameras-dir configs/cameras \
  --output-dir outputs/movements
```

### Spatial Analysis Outputs

Written under `outputs/movements/`:

- `<stem>_movements.csv` — One row per `track_id` with `entry_lane`, `exit_lane`, `entry_zone`, `exit_zone`, `movement_type` (`left`/`right`/`straight`/`unknown`), `movement_id`, `classification_source`, `is_unusual`, `unusual_reasons`, `turn_angle_deg`, timestamps, and displacement stats.
- `<stem>_counts.csv` — Aggregated counts grouped by `movement_id`, `entry_lane`, `exit_lane`, `movement_type`, and `class_name`.
- `<stem>_annotated_tracks.csv` — Original tracking rows enriched with `in_roi`, `lane_id`, `entry_zone`, `exit_zone`, `movement_type`, `is_unusual`, and `unusual_reasons`.
- `<stem>_summary.json` — Compact summary dictionary for dashboard cards and evaluation logs.

Unusual-trajectory flags implemented: `disallowed_movement`, `u_turn`, `wrong_way_entry`, and `wrong_way_heading`.

## 3. Anomaly Detection (`xcoskua00`)

### Track 1 — Track-Based Alerts (Stalled Vehicles, Crashes, Unusual Trajectories)

```bash
# Single annotated track CSV
python scripts/run_anomaly_detection.py --tracks-csv outputs/movements/cam_1_annotated_tracks.csv

# Batch across all Track 1 clips
python scripts/run_batch_anomaly_detection.py --tracks-dir outputs/movements --output-dir outputs/anomalies
```

### Track 4 — Video-Level Anomaly Detection (Background Modeling + YOLO11n + 1-FPS Backtracking)

```bash
python scripts/run_track4_anomaly.py \
  --input-dir data/track4/AICity21-Track4-Anomaly-Detection/AIC21-Track4-Anomaly-Detection/aic21-track4-train-data \
  --output-dir outputs/anomalies \
  --workers 4
```

Both anomaly pipelines write standardized `<stem>_alerts.csv` and `<stem>_anomaly_summary.json` files to `outputs/anomalies/`.

## 4. Quantitative Evaluation

```bash
# Track 1 evaluation (FPS, movement Macro-F1 on manual subset, counting nwRMSE)
python scripts/evaluate_track1.py \
  --batch-summary outputs/batch_summary.csv \
  --metadata-dir outputs/metadata \
  --movements-dir outputs/movements \
  --annotations-csv outputs/movement_classification/movement_classification.csv \
  --gt-counts-csv outputs/track1_gt_counts_cam5_1min.csv \
  --output-json outputs/track1_evaluation.json

# Track 4 evaluation (Precision, Recall, F1, Onset RMSE, S4 score)
python scripts/evaluate_track4.py \
  --gt-csv outputs/track4_gt.csv \
  --anomalies-dir outputs/anomalies \
  --output-json outputs/track4_eval.json
```

### Summary of Results

#### AI City 2021 — Track 1

| Metric | Result | Reference / Scope |
| --- | :---: | --- |
| **Processing Speed (FPS)** | **39.40 FPS** (min 23.43 / max 54.91) | All 31 Track 1 clips |
| **Movement Macro-F1 / Accuracy** | **0.8587** / **0.8667** | 60 manually annotated tracks (`cam_1`, `cam_2_rain`, `cam_4_dawn`, `cam_6_snow`) |
| **Counting Effectiveness (nwRMSE)** | **0.8318** | Official `cam_5` 1-min GT (9 movements); Kocur & Ftacnik baseline: 0.8882 |

#### AI City 2021 — Track 4 (N = 100 Train Videos)

| Metric | Result | Reference Baseline (Doshi & Yilmaz, CVPRW 2021) |
| --- | :---: | :---: |
| **TP / FP / FN / TN** | **14 / 0 / 3 / 83** | — |
| **Precision / Recall / F1** | **1.0000 / 0.8235 / 0.9032** | F1 = 0.9157 |
| **Anomaly-Onset RMSE** | **24.14 s** | 8.40 s |
| **S4 Score** | **0.8305** | ~0.8901 |

## 5. Interactive Dashboard

Launch the Streamlit dashboard to inspect Track 1 and Track 4 videos, movement counts, anomaly alerts, and evaluation benchmarks:

```bash
streamlit run src/dashboard/app.py
```

## 6. Unit Tests

```bash
python -m unittest discover -s tests -v
```
