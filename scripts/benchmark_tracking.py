"""Benchmark YOLO11n + ByteTrack across image sizes and confidence thresholds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection_tracking import TrackingConfig, VehicleTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO11n + ByteTrack FPS vs. detection/track counts."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to sample video.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "tracking.yaml",
        help="Base tracking YAML config.",
    )
    parser.add_argument(
        "--imgsz-list",
        type=int,
        nargs="+",
        default=[640, 960, 1280],
        help="Input image sizes to benchmark.",
    )
    parser.add_argument(
        "--conf-list",
        type=float,
        nargs="+",
        default=[0.25],
        help="Confidence thresholds to benchmark.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Number of frames per benchmark run (default: 300).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save benchmark summary CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = TrackingConfig.from_yaml(args.config)
    base_config.save_annotated_video = False

    tracker = VehicleTracker(base_config)
    rows: list[dict] = []

    for imgsz in args.imgsz_list:
        for conf in args.conf_list:
            tracker.config.imgsz = imgsz
            tracker.config.conf_threshold = conf

            result = tracker.process_video(
                video_path=args.video,
                max_frames=args.max_frames,
            )
            filtered_tracks = (
                int(result.tracks_df["track_id"].nunique()) if not result.tracks_df.empty else 0
            )
            rows.append(
                {
                    "imgsz": imgsz,
                    "conf": conf,
                    "frames": result.total_frames,
                    "processing_fps": round(result.processing_fps, 2),
                    "detections": len(result.tracks_df),
                    "raw_tracks": result.raw_track_count,
                    "filtered_tracks": filtered_tracks,
                }
            )

    summary_df = pd.DataFrame(rows)
    print("\nBenchmark Results:")
    print(summary_df.to_string(index=False))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.output_csv, index=False)
        print(f"\nSaved benchmark summary to: {args.output_csv}")


if __name__ == "__main__":
    main()
