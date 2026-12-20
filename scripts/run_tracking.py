"""CLI entry point to run YOLO11n + ByteTrack on a traffic video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection_tracking import TrackingConfig, VehicleTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO11n + ByteTrack vehicle detection and tracking on a video."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "tracking.yaml",
        help="Path to tracking YAML config.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to save extracted tracks CSV (defaults to outputs/tracks/<video_stem>.csv).",
    )
    parser.add_argument(
        "--output-meta",
        type=Path,
        default=None,
        help="Path to save video metadata JSON (defaults to outputs/metadata/<video_stem>.json).",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save an annotated debug video with bounding boxes and track IDs.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional custom path for the annotated debug video.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for quick development testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrackingConfig.from_yaml(args.config)
    if args.save_video or args.output_video is not None:
        config.save_annotated_video = True

    tracker = VehicleTracker(config)
    result = tracker.process_video(
        video_path=args.video,
        output_video_path=args.output_video,
        max_frames=args.max_frames,
    )

    output_csv = (
        args.output_csv
        if args.output_csv is not None
        else PROJECT_ROOT / "outputs" / "tracks" / f"{args.video.stem}.csv"
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.tracks_df.to_csv(output_csv, index=False)

    output_meta = (
        args.output_meta
        if args.output_meta is not None
        else PROJECT_ROOT / "outputs" / "metadata" / f"{args.video.stem}.json"
    )
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    metadata = result.to_metadata_dict(args.video)
    with open(output_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Processed {result.total_frames} frames at {result.processing_fps:.2f} FPS")
    print(
        f"Detected {metadata['detections']} box records across "
        f"{metadata['filtered_tracks']} unique vehicle IDs (raw: {metadata['raw_tracks']})"
    )
    print(f"Saved tracks CSV to: {output_csv}")
    print(f"Saved metadata JSON to: {output_meta}")
    if result.output_video_path is not None:
        print(f"Saved annotated video to: {result.output_video_path}")


if __name__ == "__main__":
    main()
