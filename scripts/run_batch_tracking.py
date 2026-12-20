"""Batch runner for YOLO11n + ByteTrack across a directory of traffic videos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection_tracking import TrackingConfig, VehicleTracker

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO11n + ByteTrack on all videos in a directory."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input videos (e.g., data/track1).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "tracking.yaml",
        help="Path to tracking YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Base output directory (creates tracks/, metadata/, and batch_summary.csv).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for videos inside subdirectories.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip videos whose output CSV and metadata JSON already exist.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated debug videos for each processed clip.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit per video for quick testing.",
    )
    return parser.parse_args()


def discover_videos(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in input_dir.glob(pattern) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    videos = discover_videos(args.input_dir, args.recursive)
    if not videos:
        print(f"No video files found in: {args.input_dir}")
        return

    config = TrackingConfig.from_yaml(args.config)
    if args.save_video:
        config.save_annotated_video = True

    tracks_dir = args.output_dir / "tracks"
    meta_dir = args.output_dir / "metadata"
    videos_dir = args.output_dir / "videos"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    tracker = VehicleTracker(config)
    summary_rows: list[dict] = []

    print(f"Found {len(videos)} video(s) in {args.input_dir}")

    for idx, video_path in enumerate(videos, start=1):
        # Preserve relative subfolder stem uniqueness when scanning recursively
        rel_stem = video_path.relative_to(args.input_dir).with_suffix("")
        safe_name = "__".join(rel_stem.parts)
        csv_path = tracks_dir / f"{safe_name}.csv"
        meta_path = meta_dir / f"{safe_name}.json"

        if args.skip_existing and csv_path.exists() and meta_path.exists():
            print(f"[{idx}/{len(videos)}] Skipping existing: {video_path.name}")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["status"] = "skipped"
            summary_rows.append(meta)
            continue

        print(f"[{idx}/{len(videos)}] Processing: {video_path}")
        out_video_path = videos_dir / f"{safe_name}_tracked.mp4" if config.save_annotated_video else None

        result = tracker.process_video(
            video_path=video_path,
            output_video_path=out_video_path,
            max_frames=args.max_frames,
        )

        result.tracks_df.to_csv(csv_path, index=False)
        meta = result.to_metadata_dict(video_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        meta["status"] = "processed"
        summary_rows.append(meta)
        print(
            f"  -> {meta['total_frames']} frames | {meta['processing_fps']:.2f} FPS | "
            f"{meta['filtered_tracks']} tracks"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / "batch_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nBatch complete. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
