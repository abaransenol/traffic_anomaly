"""Batch runner for spatial region association and movement classification."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spatial_analysis import CameraSpatialConfig, SpatialMovementAnalyzer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run spatial analysis on all tracking CSVs in a directory."
    )
    parser.add_argument(
        "--tracks-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tracks",
        help="Directory containing tracking CSVs exported by run_tracking.py / run_batch_tracking.py.",
    )
    parser.add_argument(
        "--cameras-dir",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cameras",
        help="Directory containing camera YAML configs (e.g., cam_1.yaml .. cam_20.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "movements",
        help="Directory to write *_movements.csv, *_counts.csv, *_summary.json, and batch summary.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip CSVs whose movement outputs already exist.",
    )
    parser.add_argument(
        "--no-annotated-tracks",
        action="store_true",
        help="Skip writing large *_annotated_tracks.csv files to save disk space.",
    )
    return parser.parse_args()


def resolve_camera_config(stem: str, cameras_dir: Path) -> Optional[Path]:
    """Match a tracking CSV stem (e.g. cam_1, cam_1_dawn, cam_1__clip) to a camera YAML."""
    exact = cameras_dir / f"{stem}.yaml"
    if exact.exists():
        return exact

    cam_match = re.search(r"(cam_\d+)", stem, flags=re.IGNORECASE)
    if cam_match:
        candidate = cameras_dir / f"{cam_match.group(1).lower()}.yaml"
        if candidate.exists():
            return candidate

    # Support AI City c001..c020 naming if present
    c_match = re.search(r"(?:^|[_/])c0*(\d+)(?:$|[_/])", stem, flags=re.IGNORECASE)
    if c_match:
        candidate = cameras_dir / f"cam_{int(c_match.group(1))}.yaml"
        if candidate.exists():
            return candidate

    return None


def main() -> None:
    args = parse_args()
    if not args.tracks_dir.exists():
        raise FileNotFoundError(f"Tracks directory not found: {args.tracks_dir}")
    if not args.cameras_dir.exists():
        raise FileNotFoundError(f"Cameras directory not found: {args.cameras_dir}")

    csv_files = sorted(args.tracks_dir.glob("*.csv"))
    if not csv_files:
        print(f"No tracking CSV files found in: {args.tracks_dir}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    analyzer_cache: dict[Path, SpatialMovementAnalyzer] = {}

    print(f"Found {len(csv_files)} tracking CSV(s) in {args.tracks_dir}")

    for idx, csv_path in enumerate(csv_files, start=1):
        stem = csv_path.stem
        movements_path = args.output_dir / f"{stem}_movements.csv"
        counts_path = args.output_dir / f"{stem}_counts.csv"
        annotated_path = args.output_dir / f"{stem}_annotated_tracks.csv"
        summary_path = args.output_dir / f"{stem}_summary.json"

        if (
            args.skip_existing
            and movements_path.exists()
            and counts_path.exists()
            and summary_path.exists()
        ):
            print(f"[{idx}/{len(csv_files)}] Skipping existing: {csv_path.name}")
            with open(summary_path, "r", encoding="utf-8") as f:
                s = json.load(f)
            mov_counts = s.get("movement_counts", {})
            summary_rows.append(
                {
                    "video_stem": stem,
                    "camera_id": s.get("camera_id", ""),
                    "total_tracks": s.get("total_tracks", 0),
                    "left": mov_counts.get("left", 0),
                    "right": mov_counts.get("right", 0),
                    "straight": mov_counts.get("straight", 0),
                    "unknown": mov_counts.get("unknown", 0),
                    "unusual_count": s.get("unusual_count", 0),
                    "status": "skipped",
                }
            )
            continue

        cam_cfg_path = resolve_camera_config(stem, args.cameras_dir)
        if cam_cfg_path is None:
            print(f"[{idx}/{len(csv_files)}] WARNING: No matching camera YAML for '{stem}', skipping.")
            summary_rows.append(
                {
                    "video_stem": stem,
                    "camera_id": "",
                    "total_tracks": 0,
                    "left": 0,
                    "right": 0,
                    "straight": 0,
                    "unknown": 0,
                    "unusual_count": 0,
                    "status": "missing_camera_config",
                }
            )
            continue

        if cam_cfg_path not in analyzer_cache:
            config = CameraSpatialConfig.from_yaml(cam_cfg_path)
            analyzer_cache[cam_cfg_path] = SpatialMovementAnalyzer(config)

        analyzer = analyzer_cache[cam_cfg_path]
        print(f"[{idx}/{len(csv_files)}] Analyzing {csv_path.name} with {cam_cfg_path.name}")
        result = analyzer.analyze_csv(csv_path)

        result.movements_df.to_csv(movements_path, index=False)
        result.counts_df.to_csv(counts_path, index=False)
        if not args.no_annotated_tracks:
            result.annotated_tracks_df.to_csv(annotated_path, index=False)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(result.summary, f, indent=2)

        s = result.summary
        mov_counts = s.get("movement_counts", {})
        print(
            f"  -> {s['total_tracks']} tracks | movements={mov_counts} | unusual={s['unusual_count']}"
        )
        summary_rows.append(
            {
                "video_stem": stem,
                "camera_id": s.get("camera_id", ""),
                "total_tracks": s.get("total_tracks", 0),
                "left": mov_counts.get("left", 0),
                "right": mov_counts.get("right", 0),
                "straight": mov_counts.get("straight", 0),
                "unknown": mov_counts.get("unknown", 0),
                "unusual_count": s.get("unusual_count", 0),
                "status": "processed",
            }
        )

    batch_summary_df = pd.DataFrame(summary_rows)
    batch_summary_path = args.output_dir / "spatial_batch_summary.csv"
    batch_summary_df.to_csv(batch_summary_path, index=False)
    print(f"\nSpatial batch complete. Summary saved to: {batch_summary_path}")


if __name__ == "__main__":
    main()
