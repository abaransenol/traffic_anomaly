"""Batch runner for AI City Challenge Track 4 video-level traffic anomaly detection."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

from src.anomaly.track4_detector import (
    Track4AnomalyConfig,
    build_track4_alerts_and_summary,
    extract_video_candidates,
    get_video_info,
    refine_onset_1fps,
    score_and_filter_candidates,
)

# Per-worker YOLO singleton for multiprocessing
_WORKER_MODEL: YOLO | None = None


def _init_worker(model_weights: str, threads_per_worker: int) -> None:
    global _WORKER_MODEL
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    import torch

    torch.set_num_threads(threads_per_worker)
    _WORKER_MODEL = YOLO(model_weights)


def _process_one_extract(args_tuple: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    video_path_str, cache_path_str, cfg_dict = args_tuple
    video_path = Path(video_path_str)
    cache_path = Path(cache_path_str)
    cfg = Track4AnomalyConfig(**cfg_dict)

    t0 = time.perf_counter()
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        rec["_elapsed"] = 0.0
        rec["_cached"] = True
        return rec

    assert _WORKER_MODEL is not None
    rec = extract_video_candidates(video_path, _WORKER_MODEL, cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    rec["_elapsed"] = round(time.perf_counter() - t0, 2)
    rec["_cached"] = False
    return rec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track 4 video-level anomaly detection (background modeling + YOLO11n)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "track4"
        / "AICity21-Track4-Anomaly-Detection"
        / "AIC21-Track4-Anomaly-Detection"
        / "aic21-track4-train-data",
        help="Directory containing Track 4 .mp4 videos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anomalies",
        help="Directory to write <stem>_alerts.csv and <stem>_anomaly_summary.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "track4_cache",
        help="Directory to cache extracted stationary candidates per video.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "yolo11n.pt"),
        help="Path to YOLO11n weights.",
    )
    parser.add_argument(
        "--videos",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of specific video stems (e.g. 1 2 9 14) to process.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="YOLO inference image size (default: 800).",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Skip 1-FPS fine onset backtracking (uses keyframe-level start time).",
    )
    return parser.parse_args()


def _video_sort_key(p: Path) -> tuple[int, str]:
    try:
        return (0, f"{int(p.stem):06d}")
    except ValueError:
        return (1, p.stem)


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Track 4 video directory not found: {args.input_dir}")

    all_videos = sorted(args.input_dir.glob("*.mp4"), key=_video_sort_key)
    if args.videos:
        wanted = {Path(v).stem for v in args.videos}
        videos = [p for p in all_videos if p.stem in wanted]
    else:
        videos = all_videos

    if not videos:
        print("No matching videos found.")
        return

    cfg = Track4AnomalyConfig(model_weights=args.model, imgsz=args.imgsz)
    cfg_dict = cfg.__dict__.copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    n_workers = max(1, min(args.workers, len(videos)))
    threads_per_worker = max(1, (os.cpu_count() or 8) // n_workers)

    print(
        f"Extracting Track 4 candidates for {len(videos)} video(s) "
        f"(workers={n_workers}, threads/worker={threads_per_worker}, imgsz={cfg.imgsz})..."
    )
    t_start = time.perf_counter()

    records: dict[str, dict[str, Any]] = {}
    tasks = [
        (str(v), str(args.cache_dir / f"{v.stem}.json"), cfg_dict) for v in videos
    ]

    if n_workers == 1:
        _init_worker(cfg.model_weights, threads_per_worker)
        for idx, t in enumerate(tasks, start=1):
            rec = _process_one_extract(t)
            records[rec["video_stem"]] = rec
            tag = "cached" if rec["_cached"] else f"{rec['_elapsed']}s"
            print(
                f"[{idx}/{len(tasks)}] {rec['video_name']}: "
                f"{len(rec['candidates'])} raw candidate(s) ({tag})"
            )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(cfg.model_weights, threads_per_worker),
        ) as ex:
            futs = {ex.submit(_process_one_extract, t): t[0] for t in tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                rec = fut.result()
                done_cnt += 1
                records[rec["video_stem"]] = rec
                tag = "cached" if rec["_cached"] else f"{rec['_elapsed']}s"
                if done_cnt % 10 == 0 or done_cnt == len(tasks) or len(tasks) <= 20:
                    print(
                        f"[{done_cnt}/{len(tasks)}] {rec['video_name']}: "
                        f"{len(rec['candidates'])} raw candidate(s) ({tag})",
                        flush=True,
                    )

    print(f"Extraction finished in {time.perf_counter() - t_start:.1f}s. Filtering & exporting alerts...")

    flagged_count = 0
    for vpath in videos:
        stem = vpath.stem
        rec = records[stem]
        accepted = score_and_filter_candidates(rec, cfg)

        refined_starts: list[float] | None = None
        if accepted and not args.no_refine:
            info = get_video_info(vpath)
            refined_starts = [refine_onset_1fps(vpath, c, info, cfg) for c in accepted]

        alerts_df, summary = build_track4_alerts_and_summary(
            accepted, fps=float(rec["fps"]), refined_starts=refined_starts
        )

        alerts_path = args.output_dir / f"{stem}_alerts.csv"
        summary_path = args.output_dir / f"{stem}_anomaly_summary.json"
        alerts_df.to_csv(alerts_path, index=False)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if summary["total_alerts"] > 0:
            flagged_count += 1
            print(
                f"  [ALERT] {vpath.name}: {summary['total_alerts']} alert(s), "
                f"first_t={summary['first_anomaly_time_sec']}s"
            )

    print(
        f"\nDone! Processed {len(videos)} videos in {time.perf_counter() - t_start:.1f}s. "
        f"Flagged {flagged_count}/{len(videos)} video(s) with anomalies."
    )


if __name__ == "__main__":
    main()
