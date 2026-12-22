"""Evaluate Track 4 traffic anomaly detection metrics: Precision, Recall, F1, RMSE, and S4."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute AI City Track 4 metrics (Precision, Recall, F1, RMSE, S4)."
    )
    parser.add_argument(
        "--gt-csv",
        type=Path,
        required=True,
        help="Ground-truth CSV with columns: video_name,has_anomaly,start_time_sec (optional: end_time_sec).",
    )
    parser.add_argument(
        "--anomalies-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anomalies",
        help="Directory containing <video>_anomaly_summary.json files.",
    )
    parser.add_argument(
        "--max-rmse-sec",
        type=float,
        default=300.0,
        help="Normalization cap in seconds for S4 score (default: 300.0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "track4_evaluation.json",
        help="Path to save the JSON evaluation report.",
    )
    return parser.parse_args()


def _normalize_stem(name: str) -> str:
    return Path(str(name).strip()).stem


def _load_prediction(anomalies_dir: Path, video_stem: str) -> tuple[bool, float | None]:
    summary_path = anomalies_dir / f"{video_stem}_anomaly_summary.json"
    if not summary_path.exists():
        return False, None

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_alerts = int(data.get("total_alerts", 0))
    first_time = data.get("first_anomaly_time_sec")
    pred_has_anomaly = total_alerts > 0
    pred_start = float(first_time) if first_time is not None else None
    return pred_has_anomaly, pred_start


def evaluate_track4(gt_csv: Path, anomalies_dir: Path, max_rmse_sec: float = 300.0) -> dict:
    gt_df = pd.read_csv(gt_csv)
    required = {"video_name", "has_anomaly"}
    missing = required - set(gt_df.columns)
    if missing:
        raise ValueError(f"Ground-truth CSV is missing required columns: {sorted(missing)}")

    tp = fp = fn = tn = 0
    squared_errors: list[float] = []
    details: list[dict] = []

    for row in gt_df.itertuples(index=False):
        stem = _normalize_stem(row.video_name)
        gt_has = bool(int(row.has_anomaly)) if str(row.has_anomaly).isdigit() else str(row.has_anomaly).strip().lower() in ("true", "1", "yes")
        gt_start = getattr(row, "start_time_sec", None)
        gt_start_val = float(gt_start) if gt_start is not None and pd.notna(gt_start) else None

        pred_has, pred_start = _load_prediction(anomalies_dir, stem)

        if gt_has and pred_has:
            tp += 1
            if gt_start_val is not None and pred_start is not None:
                err = pred_start - gt_start_val
                squared_errors.append(err * err)
        elif not gt_has and pred_has:
            fp += 1
        elif gt_has and not pred_has:
            fn += 1
        else:
            tn += 1

        details.append(
            {
                "video_name": stem,
                "gt_has_anomaly": gt_has,
                "pred_has_anomaly": pred_has,
                "gt_start_time_sec": gt_start_val,
                "pred_start_time_sec": pred_start,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    rmse_sec = math.sqrt(float(np.mean(squared_errors))) if squared_errors else 0.0
    nrmse = min(rmse_sec, max_rmse_sec) / max_rmse_sec if max_rmse_sec > 0 else 1.0
    s4_score = f1 * (1.0 - nrmse)

    return {
        "num_videos": int(len(gt_df)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "rmse_sec": round(rmse_sec, 4),
        "nrmse": round(nrmse, 4),
        "s4_score": round(s4_score, 4),
        "reference_baseline": {
            "paper": "Doshi and Yilmaz (CVPRW 2021)",
            "f1": 0.9157,
            "rmse_sec": 8.4027,
        },
        "details": details,
    }


def main() -> None:
    args = parse_args()
    report = evaluate_track4(
        gt_csv=args.gt_csv,
        anomalies_dir=args.anomalies_dir,
        max_rmse_sec=args.max_rmse_sec,
    )

    print(
        f"[Track 4] Precision: {report['precision']:.4f} | "
        f"Recall: {report['recall']:.4f} | F1: {report['f1']:.4f}"
    )
    print(
        f"[Track 4] RMSE: {report['rmse_sec']:.4f} s | "
        f"S4 Score: {report['s4_score']:.4f} (N={report['num_videos']})"
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Track 4 evaluation report to: {args.output_json}")


if __name__ == "__main__":
    main()