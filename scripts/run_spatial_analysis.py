"""CLI entry point for spatial region association and movement classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spatial_analysis import (
    CameraSpatialConfig,
    SpatialMovementAnalyzer,
    render_annotated_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign entry/exit lanes, classify left/right/straight movements, "
        "and flag unusual trajectories from a tracking CSV."
    )
    parser.add_argument(
        "--tracks-csv",
        type=Path,
        required=True,
        help="Path to tracking CSV exported by scripts/run_tracking.py.",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        required=True,
        help="Path to camera-specific spatial YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "movements",
        help="Directory to write movements CSV, counts CSV, annotated tracks CSV, and summary JSON.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional source video path (required when --save-video is set).",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Render an annotated debug video with polygons, movement labels, and alerts.",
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
        help="Optional frame limit when rendering debug video.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CameraSpatialConfig.from_yaml(args.camera_config)
    analyzer = SpatialMovementAnalyzer(config)
    result = analyzer.analyze_csv(args.tracks_csv)

    stem = args.tracks_csv.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    movements_path = args.output_dir / f"{stem}_movements.csv"
    counts_path = args.output_dir / f"{stem}_counts.csv"
    annotated_tracks_path = args.output_dir / f"{stem}_annotated_tracks.csv"
    summary_path = args.output_dir / f"{stem}_summary.json"

    result.movements_df.to_csv(movements_path, index=False)
    result.counts_df.to_csv(counts_path, index=False)
    result.annotated_tracks_df.to_csv(annotated_tracks_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)

    s = result.summary
    print(f"Camera: {s['camera_id']} | Analyzed {s['total_tracks']} unique tracks")
    print(f"Movements: {s['movement_counts']}")
    print(f"Unusual trajectories: {s['unusual_count']} ({s['unusual_by_reason']})")
    print(f"Saved movements CSV to: {movements_path}")
    print(f"Saved counts CSV to: {counts_path}")
    print(f"Saved annotated tracks CSV to: {annotated_tracks_path}")
    print(f"Saved summary JSON to: {summary_path}")

    if args.save_video or args.output_video is not None:
        if args.video is None:
            raise ValueError("--video is required when --save-video or --output-video is specified.")
        out_video = (
            args.output_video
            if args.output_video is not None
            else PROJECT_ROOT / "outputs" / "videos" / f"{stem}_spatial.mp4"
        )
        rendered = render_annotated_video(
            video_path=args.video,
            annotated_tracks_df=result.annotated_tracks_df,
            config=config,
            output_video_path=out_video,
            max_frames=args.max_frames,
        )
        print(f"Saved annotated spatial video to: {rendered}")


if __name__ == "__main__":
    main()
