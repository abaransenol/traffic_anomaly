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
