# Intersection Traffic & Anomaly Monitoring System

Prototype system for monitoring fixed-CCTV intersection traffic using **YOLO11n**, **ByteTrack**, **OpenCV**, **Pandas**, and **Streamlit** on the **2021 AI City Challenge (Track 1 & Track 4)** datasets.

## Team Structure

- **Member 1 (`xsenola00`) — Detection & Tracking Pipeline:** `src/detection_tracking/`
- **Member 2 (`xadsayb00`) — Spatial Regions & Movement Analysis:** `src/spatial_analysis/`
- **Member 3 (`xcoskua00`) — Anomaly Alerts, Dashboard & Evaluation:** `src/anomaly/`, `src/dashboard/`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Detection & Tracking (`xsenola00`)

Place test videos under `data/track1/` (ignored by git) and run:

```bash
python scripts/run_tracking.py --video data/track1/sample.mp4 --save-video --max-frames 300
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

## Running Spatial Regions & Movement Analysis (`xadsayb00`)

1. Define camera-specific lane, entry, exit, and ROI polygons (or start from `configs/cameras/sample_intersection.yaml`):

```bash
python scripts/define_zones.py --video data/track1/cam01.mp4 --camera-id cam01
```

Edit the generated YAML (`configs/cameras/cam01.yaml`) to add `approach`, `expected_direction`, and `allowed_movements` pairs.

2. Run lane association, left/right/straight movement classification, and unusual-trajectory detection on a tracking CSV from `run_tracking.py`:

```bash
python scripts/run_spatial_analysis.py \
  --tracks-csv outputs/tracks/cam01.csv \
  --camera-config configs/cameras/cam01.yaml \
  --video data/track1/cam01.mp4 \
  --save-video
```

### Spatial Analysis Outputs

Written under `outputs/movements/`:

- `<stem>_movements.csv` — One row per `track_id` with `entry_lane`, `exit_lane`, `entry_zone`, `exit_zone`, `movement_type` (`left`/`right`/`straight`/`unknown`), `movement_id`, `classification_source`, `is_unusual`, `unusual_reasons`, `turn_angle_deg`, timestamps, and displacement stats.
- `<stem>_counts.csv` — Aggregated counts grouped by `movement_id`, `entry_lane`, `exit_lane`, `movement_type`, and `class_name`.
- `<stem>_annotated_tracks.csv` — Original tracking rows enriched with `in_roi`, `lane_id`, `entry_zone`, `exit_zone`, `movement_type`, `is_unusual`, and `unusual_reasons`.
- `<stem>_summary.json` — Compact summary dictionary for dashboard cards and evaluation logs.

Unusual-trajectory flags currently implemented: `disallowed_movement`, `u_turn`, `wrong_way_entry`, and `wrong_way_heading`.
