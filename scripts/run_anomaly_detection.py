"""CLI entry point for stalled-vehicle, crash, and unusual-trajectory alerts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly import AnomalyConfig, AnomalyDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect stalled vehicles and crashes from tracking or annotated tracks CSV."
    )
    parser.add_argument(
        "--tracks-csv",
        type=Path,
        required=True,
        help="Path to tracking CSV or *_annotated_tracks.csv file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anomalies",
        help="Directory to write alerts CSV and anomaly summary JSON.",
    )
    parser.add_argument(
        "--stall-min-sec",
        type=float,
        default=45.0,
        help="Minimum stationary duration (seconds) to flag a stalled vehicle.",
    )
    parser.add_argument(
        "--stall-max-disp-px",
        type=float,
        default=18.0,
        help="Maximum displacement (pixels) allowed for a stalled vehicle.",
    )
    parser.add_argument(
        "--crash-iou-thresh",
        type=float,
        default=0.40,
        help="Minimum bounding box IoU overlap to consider a potential crash.",
    )
    parser.add_argument(
        "--crash-min-frames",
        type=int,
        default=5,
        help="Minimum overlapping frames required for a crash alert.",
    )
    parser.add_argument(
        "--no-unusual-movements",
        action="store_true",
        help="Disable importing unusual movement flags from spatial analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AnomalyConfig(
        stall_min_duration_sec=args.stall_min_sec,
        stall_max_disp_px=args.stall_max_disp_px,
        crash_iou_thresh=args.crash_iou_thresh,
        crash_min_overlap_frames=args.crash_min_frames,
        include_unusual_movements=not args.no_unusual_movements,
    )

    detector = AnomalyDetector(config)
    result = detector.analyze_csv(args.tracks_csv)

    stem = args.tracks_csv.stem.replace("_annotated_tracks", "")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    alerts_path = args.output_dir / f"{stem}_alerts.csv"
    summary_path = args.output_dir / f"{stem}_anomaly_summary.json"

    result.alerts_df.to_csv(alerts_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)

    s = result.summary
    print(f"Total alerts: {s['total_alerts']} | By type: {s['by_type']}")
    if s["first_anomaly_time_sec"] is not None:
        print(f"First anomaly time: {s['first_anomaly_time_sec']:.2f} s")
    print(f"Saved alerts CSV to: {alerts_path}")
    print(f"Saved summary JSON to: {summary_path}")


if __name__ == "__main__":
    main()