"""Batch runner for track-based anomaly detection across all Track 1 annotated track CSVs."""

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
        description="Run stalled-vehicle, crash, and unusual-trajectory anomaly detection in batch."
    )
    parser.add_argument(
        "--tracks-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "movements",
        help="Directory containing *_annotated_tracks.csv (or raw tracking CSVs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anomalies",
        help="Directory to write <stem>_alerts.csv and <stem>_anomaly_summary.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(args.tracks_dir.glob("*_annotated_tracks.csv"))
    if not files:
        files = sorted(args.tracks_dir.glob("*.csv"))
    if not files:
        print(f"No CSV files found in {args.tracks_dir}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detector = AnomalyDetector(AnomalyConfig())
    totals = {"stalled_vehicle": 0, "crash": 0, "unusual_trajectory": 0}

    for idx, csv_path in enumerate(files, start=1):
        stem = csv_path.stem.replace("_annotated_tracks", "")
        result = detector.analyze_csv(csv_path)
        result.alerts_df.to_csv(args.output_dir / f"{stem}_alerts.csv", index=False)
        with open(args.output_dir / f"{stem}_anomaly_summary.json", "w", encoding="utf-8") as f:
            json.dump(result.summary, f, indent=2)
        for k in totals:
            totals[k] += int(result.summary["by_type"].get(k, 0))
        print(f"[{idx}/{len(files)}] {stem}: {result.summary['by_type']}", flush=True)

    print(f"\nBatch anomaly detection complete ({len(files)} clips). Totals: {totals}")


if __name__ == "__main__":
    main()
