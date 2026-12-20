"""Evaluate Track 1 metrics: average FPS, movement macro-F1, and counting nwRMSE."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MOVEMENT_LABELS = ("left", "right", "straight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Track 1 evaluation metrics (FPS, macro-F1, nwRMSE)."
    )
    parser.add_argument(
        "--batch-summary",
        type=Path,
        default=None,
        help="Path to outputs/batch_summary.csv for average processing FPS.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "metadata",
        help="Directory with <video>.json metadata files (used for FPS fallback & video duration).",
    )
    parser.add_argument(
        "--movements-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "movements",
        help="Directory containing <video>_movements.csv files from run_spatial_analysis.py.",
    )
    parser.add_argument(
        "--annotations-csv",
        type=Path,
        default=None,
        help="Manual subset annotations CSV with columns: video_name,track_id,true_movement.",
    )
    parser.add_argument(
        "--gt-counts-csv",
        type=Path,
        default=None,
        help="Ground-truth segment counts CSV with columns: video_name,movement_id,segment_id,count.",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        default=10,
        help="Number of time segments (k) for cumulative nwRMSE (default: 10).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "track1_evaluation.json",
        help="Path to save the JSON evaluation summary.",
    )
    return parser.parse_args()


def _normalize_stem(name: str) -> str:
    return Path(str(name).strip()).stem


def _find_movements_csv(movements_dir: Path, video_name: str) -> Optional[Path]:
    stem = _normalize_stem(video_name)
    for candidate in (
        movements_dir / f"{stem}_movements.csv",
        movements_dir / f"{stem}.csv",
    ):
        if candidate.exists():
            return candidate
    return None


def _load_video_durations(metadata_dir: Path) -> dict[str, float]:
    durations: dict[str, float] = {}
    if not metadata_dir.exists():
        return durations
    for json_path in metadata_dir.glob("*.json"):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            stem = _normalize_stem(meta.get("video_name", json_path.stem))
            if "duration_sec" in meta:
                durations[stem] = float(meta["duration_sec"])
        except Exception:
            continue
    return durations


def evaluate_fps(batch_summary: Optional[Path], metadata_dir: Path) -> Optional[dict]:
    if batch_summary is not None and batch_summary.exists():
        df = pd.read_csv(batch_summary)
        if not df.empty and "processing_fps" in df.columns:
            fps_vals = pd.to_numeric(df["processing_fps"], errors="coerce").dropna()
            if not fps_vals.empty:
                return {
                    "num_videos": int(len(fps_vals)),
                    "mean_processing_fps": round(float(fps_vals.mean()), 2),
                    "min_processing_fps": round(float(fps_vals.min()), 2),
                    "max_processing_fps": round(float(fps_vals.max()), 2),
                }

    if metadata_dir.exists():
        fps_list: list[float] = []
        for json_path in metadata_dir.glob("*.json"):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if "processing_fps" in meta:
                    fps_list.append(float(meta["processing_fps"]))
            except Exception:
                continue
        if fps_list:
            return {
                "num_videos": len(fps_list),
                "mean_processing_fps": round(float(np.mean(fps_list)), 2),
                "min_processing_fps": round(float(np.min(fps_list)), 2),
                "max_processing_fps": round(float(np.max(fps_list)), 2),
            }
    return None


def evaluate_macro_f1(annotations_csv: Path, movements_dir: Path) -> dict:
    gt_df = pd.read_csv(annotations_csv)
    required = {"video_name", "track_id", "true_movement"}
    missing = required - set(gt_df.columns)
    if missing:
        raise ValueError(f"annotations CSV missing required columns: {sorted(missing)}")

    gt_df["video_stem"] = gt_df["video_name"].map(_normalize_stem)
    gt_df["track_id"] = gt_df["track_id"].astype(int)
    gt_df["true_movement"] = gt_df["true_movement"].astype(str).str.strip().str.lower()

    pred_cache: dict[str, pd.DataFrame] = {}
    y_true: list[str] = []
    y_pred: list[str] = []
    unmatched = 0

    for row in gt_df.itertuples(index=False):
        stem = row.video_stem
        if stem not in pred_cache:
            csv_path = _find_movements_csv(movements_dir, stem)
            if csv_path is None:
                pred_cache[stem] = pd.DataFrame()
            else:
                df = pd.read_csv(csv_path)
                df["track_id"] = df["track_id"].astype(int)
                pred_cache[stem] = df.set_index("track_id")

        pred_df = pred_cache[stem]
        if pred_df.empty or row.track_id not in pred_df.index:
            unmatched += 1
            pred_label = "unknown"
        else:
            val = pred_df.loc[row.track_id, "movement_type"]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            pred_label = str(val).strip().lower()

        y_true.append(row.true_movement)
        y_pred.append(pred_label)

    per_class: dict[str, dict] = {}
    f1_scores: list[float] = []
    for label in MOVEMENT_LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(sum(1 for t in y_true if t == label)),
        }

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1)
    macro_f1 = float(np.mean(f1_scores))

    return {
        "total_annotated": len(y_true),
        "unmatched_tracks": unmatched,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def evaluate_nwrmse(
    gt_counts_csv: Path,
    movements_dir: Path,
    metadata_dir: Path,
    num_segments: int,
) -> dict:
    gt_df = pd.read_csv(gt_counts_csv)
    required = {"video_name", "movement_id", "segment_id", "count"}
    missing = required - set(gt_df.columns)
    if missing:
        raise ValueError(f"gt-counts CSV missing required columns: {sorted(missing)}")

    gt_df["video_stem"] = gt_df["video_name"].map(_normalize_stem)
    gt_df["movement_id"] = gt_df["movement_id"].astype(str).str.strip()
    gt_df["segment_id"] = gt_df["segment_id"].astype(int)
    gt_df["count"] = pd.to_numeric(gt_df["count"], errors="coerce").fillna(0.0)

    durations = _load_video_durations(metadata_dir)
    # AI City Track 1 progressive segment weights summing to 1.0
    weights = np.array(
        [(2.0 * i) / (num_segments * (num_segments + 1)) for i in range(1, num_segments + 1)],
        dtype=float,
    )

    pair_scores: list[dict] = []
    for (stem, mov_id), group in gt_df.groupby(["video_stem", "movement_id"]):
        gt_by_seg = group.set_index("segment_id")["count"].to_dict()
        gt_cum = np.array([float(gt_by_seg.get(s, 0.0)) for s in range(num_segments)], dtype=float)

        csv_path = _find_movements_csv(movements_dir, stem)
        if csv_path is None:
            pred_cum = np.zeros(num_segments, dtype=float)
        else:
            mov_df = pd.read_csv(csv_path)
            sub = mov_df[mov_df["movement_id"].astype(str).str.strip() == mov_id]
            duration = durations.get(stem)
            if not duration or duration <= 0:
                duration = float(mov_df["exit_time_sec"].max()) if not mov_df.empty else 1.0
                duration = max(duration, 1e-3)

            pred_cum = np.zeros(num_segments, dtype=float)
            if not sub.empty:
                times = pd.to_numeric(sub["exit_time_sec"], errors="coerce").dropna().to_numpy()
                for s in range(num_segments):
                    cutoff = duration * ((s + 1) / num_segments)
                    pred_cum[s] = float(np.sum(times <= cutoff))

        wrmse = math.sqrt(float(np.sum(weights * ((pred_cum - gt_cum) ** 2))))
        total_gt = float(gt_cum[-1]) if len(gt_cum) > 0 else 0.0
        nwrmse = max(0.0, 1.0 - (wrmse / total_gt)) if total_gt > 0 else (1.0 if wrmse == 0.0 else 0.0)

        pair_scores.append(
            {
                "video_name": stem,
                "movement_id": mov_id,
                "gt_total": round(total_gt, 1),
                "pred_total": round(float(pred_cum[-1]), 1),
                "wrmse": round(wrmse, 4),
                "nwrmse": round(nwrmse, 4),
            }
        )

    mean_nwrmse = float(np.mean([p["nwrmse"] for p in pair_scores])) if pair_scores else 0.0
    return {
        "num_segments": num_segments,
        "num_video_movements": len(pair_scores),
        "effectiveness_nwrmse": round(mean_nwrmse, 4),
        "details": pair_scores,
    }


def main() -> None:
    args = parse_args()
    report: dict = {}

    fps_report = evaluate_fps(args.batch_summary, args.metadata_dir)
    if fps_report is not None:
        report["fps"] = fps_report
        print(
            f"[FPS] Mean: {fps_report['mean_processing_fps']:.2f} FPS "
            f"across {fps_report['num_videos']} video(s)"
        )

    if args.annotations_csv is not None:
        f1_report = evaluate_macro_f1(args.annotations_csv, args.movements_dir)
        report["movement_classification"] = f1_report
        print(
            f"[Movement] Macro-F1: {f1_report['macro_f1']:.4f} | "
            f"Accuracy: {f1_report['accuracy']:.4f} "
            f"(N={f1_report['total_annotated']}, unmatched={f1_report['unmatched_tracks']})"
        )

    if args.gt_counts_csv is not None:
        nwrmse_report = evaluate_nwrmse(
            args.gt_counts_csv,
            args.movements_dir,
            args.metadata_dir,
            args.num_segments,
        )
        report["counting"] = nwrmse_report
        print(
            f"[Counting] Effectiveness (nwRMSE): {nwrmse_report['effectiveness_nwrmse']:.4f} "
            f"across {nwrmse_report['num_video_movements']} (video, movement) pairs"
        )

    if not report:
        print("No evaluation inputs found. Provide --batch-summary, --annotations-csv, or --gt-counts-csv.")
        return

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Track 1 evaluation report to: {args.output_json}")


if __name__ == "__main__":
    main()
