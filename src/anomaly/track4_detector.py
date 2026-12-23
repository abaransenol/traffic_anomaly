"""Video-level traffic anomaly detector for AI City Challenge Track 4.

Uses temporal median background modeling + YOLO11n vehicle detection +
unsupervised road-motion ROI masking + crop-similarity onset backtracking
(inspired by Doshi & Yilmaz, CVPRW 2021).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from .schemas import ALERT_COLUMNS, ALERT_CRASH, ALERT_STALLED_VEHICLE


@dataclass
class Track4AnomalyConfig:
    """Configuration for Track 4 video-level stalled/crash anomaly detection."""

    model_weights: str = "yolo11n.pt"
    vehicle_class_ids: list[int] = field(default_factory=lambda: [2, 3, 5, 7])
    imgsz: int = 800
    detect_conf: float = 0.12
    detect_iou: float = 0.50

    # Temporal median background modeling over keyframes (~8.3s spacing)
    window_keyframes: int = 5
    stride_keyframes: int = 3
    link_iou_thresh: float = 0.30
    max_window_gap: int = 2

    # Stage 1: High-precision video-level confirmation thresholds
    min_persist_sec: float = 45.0
    min_windows: int = 4
    min_max_conf: float = 0.35
    min_mean_conf: float = 0.20
    min_box_area_px: float = 80.0
    max_box_area_ratio: float = 0.25

    # Motion / roadway activity filtering
    motion_diff_thresh: float = 15.0
    motion_active_frac: float = 0.06
    motion_dilate_px: int = 35
    min_ring_motion_p90: float = 0.14
    min_during_ncc: float = 0.66

    # Temporal contrast (distinguishes newly-stopped/departing vehicles from permanent static objects)
    min_onset_contrast: float = 0.30
    min_mad_contrast: float = 24.0
    full_video_min_max_conf: float = 0.65
    full_video_min_ring_motion_p90: float = 0.35
    full_video_min_box_area_px: float = 500.0
    full_video_min_during_ncc: float = 0.78

    # Stage 2: Earlier secondary/precursor onset search inside confirmed anomaly videos
    onset_search_min_windows: int = 2
    onset_search_min_persist_sec: float = 50.0
    onset_search_min_max_conf: float = 0.24
    onset_search_min_during_ncc: float = 0.85
    onset_search_min_contrast: float = 0.45
    onset_search_min_mad: float = 30.0

    # Backtracking parameters
    ncc_match_thresh: float = 0.65
    backtrack_margin_sec: float = 50.0


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    local_app_data = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet"
    if local_app_data.exists():
        matches = list(local_app_data.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])
    return None


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def _ncc(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    """Normalized cross-correlation between two float32 grayscale patches."""
    a = crop_a.ravel()
    b = crop_b.ravel()
    a_mean = a - a.mean()
    b_mean = b - b.mean()
    denom = float(np.linalg.norm(a_mean) * np.linalg.norm(b_mean))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a_mean, b_mean) / denom)


def _crop_gray(frame_gray: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame_gray.shape[:2]
    x1 = max(0, min(w - 2, int(round(box[0]))))
    y1 = max(0, min(h - 2, int(round(box[1]))))
    x2 = max(x1 + 2, min(w, int(round(box[2]))))
    y2 = max(y1 + 2, min(h, int(round(box[3]))))
    return frame_gray[y1:y2, x1:x2]


def get_video_info(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration_sec = total_frames / fps if fps > 0 else 0.0
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
    }


def extract_keyframes(video_path: Path, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract keyframes and their timestamps (seconds) rapidly via ffmpeg (fallback OpenCV)."""
    w, h = info["width"], info["height"]
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-skip_frame",
            "nokey",
            "-i",
            str(video_path),
            "-fps_mode",
            "passthrough",
            "-vf",
            "showinfo",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True)
        frame_bytes = w * h * 3
        n_decoded = len(proc.stdout) // frame_bytes
        if n_decoded >= 10:
            raw = np.frombuffer(proc.stdout[: n_decoded * frame_bytes], dtype=np.uint8)
            frames = raw.reshape((n_decoded, h, w, 3))
            stderr_text = proc.stderr.decode("utf-8", errors="ignore")
            pts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", stderr_text)]
            if len(pts) == n_decoded:
                times = np.array(pts, dtype=np.float64)
            else:
                times = np.linspace(0.0, info["duration_sec"], n_decoded, dtype=np.float64)
            return frames, times

    cap = cv2.VideoCapture(str(video_path))
    step = max(1, int(round(info["fps"] * 8.0)))
    frames_list: list[np.ndarray] = []
    times_list: list[float] = []
    idx = 0
    while True:
        if idx % step == 0:
            ok, fr = cap.read()
            if not ok:
                break
            frames_list.append(fr)
            times_list.append(idx / info["fps"])
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()
    return np.stack(frames_list, axis=0), np.array(times_list, dtype=np.float64)


def extract_slice_1fps(
    video_path: Path, start_sec: float, duration_sec: float, info: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a short time slice at 1 FPS for precise onset backtracking."""
    w, h = info["width"], info["height"]
    start_sec = max(0.0, float(start_sec))
    duration_sec = max(2.0, float(duration_sec))
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.2f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration_sec:.2f}",
            "-vf",
            "fps=1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True)
        frame_bytes = w * h * 3
        n = len(proc.stdout) // frame_bytes
        if n >= 2:
            raw = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
            frames = raw.reshape((n, h, w, 3))
            times = start_sec + np.arange(n, dtype=np.float64)
            return frames, times
    return np.empty((0, h, w, 3), dtype=np.uint8), np.empty((0,), dtype=np.float64)


def compute_motion_masks(
    grays: np.ndarray, cfg: Track4AnomalyConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel motion frequency map and dilated active roadway mask."""
    if len(grays) < 2:
        h, w = grays.shape[1], grays.shape[2]
        return np.zeros((h, w), dtype=np.float32), np.ones((h, w), dtype=np.uint8)

    diffs = np.abs(grays[1:] - grays[:-1])
    active_freq = (diffs > cfg.motion_diff_thresh).mean(axis=0).astype(np.float32)

    raw_mask = (active_freq >= cfg.motion_active_frac).astype(np.uint8)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_k)
    dil_size = max(3, int(cfg.motion_dilate_px) * 2 + 1)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_size, dil_size))
    dilated_mask = cv2.dilate(clean_mask, dil_k)
    return active_freq, dilated_mask


def build_median_windows(
    frames: np.ndarray, times: np.ndarray, cfg: Track4AnomalyConfig
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Create sliding temporal median background snapshots covering the entire video."""
    n = len(frames)
    w_len = min(cfg.window_keyframes, n)
    stride = max(1, cfg.stride_keyframes)

    starts = list(range(0, max(1, n - w_len + 1), stride))
    if starts[-1] != n - w_len:
        starts.append(n - w_len)

    medians: list[np.ndarray] = []
    intervals: list[tuple[float, float]] = []
    for s in starts:
        e = min(n, s + w_len)
        med = np.median(frames[s:e], axis=0).astype(np.uint8)
        medians.append(med)
        intervals.append((float(times[s]), float(times[e - 1])))

    return medians, intervals


def _find_contiguous_high_span(
    ncc_arr: np.ndarray, peak_k: int, thresh: float
) -> tuple[int, int]:
    """Find contiguous high-NCC interval around peak_k allowing brief 2-keyframe occlusions."""
    n = len(ncc_arr)
    # Snap peak_k to nearest keyframe >= thresh within +/- 3 keyframes if peak itself was occluded
    if ncc_arr[peak_k] < thresh:
        best_k = peak_k
        best_val = ncc_arr[peak_k]
        for delta in range(-3, 4):
            cand = peak_k + delta
            if 0 <= cand < n and ncc_arr[cand] > best_val:
                best_val = ncc_arr[cand]
                best_k = cand
        peak_k = best_k

    onset_k = peak_k
    while onset_k > 0:
        if ncc_arr[onset_k - 1] >= thresh:
            onset_k -= 1
        elif onset_k > 1 and ncc_arr[onset_k - 2] >= thresh:
            onset_k -= 2
        elif onset_k > 2 and ncc_arr[onset_k - 3] >= thresh:
            onset_k -= 3
        else:
            break

    end_k = peak_k
    while end_k + 1 < n:
        if ncc_arr[end_k + 1] >= thresh:
            end_k += 1
        elif end_k + 2 < n and ncc_arr[end_k + 2] >= thresh:
            end_k += 2
        elif end_k + 3 < n and ncc_arr[end_k + 3] >= thresh:
            end_k += 3
        else:
            break

    return onset_k, end_k


def extract_video_candidates(
    video_path: Path,
    model: YOLO,
    cfg: Track4AnomalyConfig,
) -> dict[str, Any]:
    """Extract all stationary vehicle candidates and rich temporal features for one video."""
    info = get_video_info(video_path)
    frames, times = extract_keyframes(video_path, info)
    grays = np.array(
        [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames],
        dtype=np.float32,
    )
    active_freq, dilated_mask = compute_motion_masks(grays, cfg)
    medians, intervals = build_median_windows(frames, times, cfg)

    # Batch YOLO11n across all median background windows
    results = model.predict(
        medians,
        imgsz=cfg.imgsz,
        classes=cfg.vehicle_class_ids,
        conf=cfg.detect_conf,
        iou=cfg.detect_iou,
        verbose=False,
        batch=min(16, len(medians)),
    )

    win_dets: list[list[dict[str, Any]]] = []
    for w_idx, res in enumerate(results):
        dets: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                dets.append(
                    {
                        "win_idx": w_idx,
                        "box": [float(v) for v in box],
                        "conf": float(conf),
                        "class_id": int(cls_id),
                    }
                )
        win_dets.append(dets)

    # Link detections across consecutive windows by spatial IoU
    tracks: list[dict[str, Any]] = []
    for w_idx, dets in enumerate(win_dets):
        used_track_ids: set[int] = set()
        for det in sorted(dets, key=lambda d: d["conf"], reverse=True):
            best_tid = -1
            best_iou = cfg.link_iou_thresh
            for tid, tr in enumerate(tracks):
                if tid in used_track_ids:
                    continue
                if w_idx - tr["last_win"] > cfg.max_window_gap + 1:
                    continue
                iou = _box_iou(tuple(det["box"]), tuple(tr["last_box"]))
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid >= 0:
                tr = tracks[best_tid]
                tr["dets"].append(det)
                tr["last_win"] = w_idx
                tr["last_box"] = det["box"]
                used_track_ids.add(best_tid)
            else:
                tracks.append(
                    {
                        "dets": [det],
                        "first_win": w_idx,
                        "last_win": w_idx,
                        "last_box": det["box"],
                    }
                )

    frame_area = float(info["width"] * info["height"])
    candidates: list[dict[str, Any]] = []
    for tr in tracks:
        dets = tr["dets"]
        if len(dets) < 2:
            continue

        boxes = np.array([d["box"] for d in dets], dtype=np.float64)
        med_box = tuple(float(v) for v in np.median(boxes, axis=0))
        confs = [d["conf"] for d in dets]
        w_indices = [d["win_idx"] for d in dets]

        x1, y1, x2, y2 = med_box
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        area_px = bw * bh
        area_ratio = area_px / max(frame_area, 1.0)

        best_det = max(dets, key=lambda d: d["conf"])
        ref_gray = cv2.cvtColor(medians[best_det["win_idx"]], cv2.COLOR_BGR2GRAY).astype(np.float32)
        ref_crop = _crop_gray(ref_gray, med_box)

        ncc_series = [
            _ncc(_crop_gray(grays[k], med_box), ref_crop) for k in range(len(grays))
        ]
        ncc_arr = np.array(ncc_series, dtype=np.float64)

        first_t = intervals[w_indices[0]][0]
        last_t = intervals[w_indices[-1]][1]
        peak_time = 0.5 * (intervals[best_det["win_idx"]][0] + intervals[best_det["win_idx"]][1])
        peak_k = int(np.argmin(np.abs(times - peak_time)))

        onset_k, end_k = _find_contiguous_high_span(ncc_arr, peak_k, cfg.ncc_match_thresh)
        coarse_start_sec = float(times[onset_k])
        coarse_end_sec = float(times[end_k])

        before_ncc = float(np.median(ncc_arr[:onset_k])) if onset_k >= 3 else None
        during_ncc = float(np.median(ncc_arr[onset_k : end_k + 1]))
        after_ncc = float(np.median(ncc_arr[end_k + 1 :])) if (len(ncc_arr) - 1 - end_k) >= 3 else None

        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2 = min(info["width"], max(ix1 + 1, int(round(x2))))
        iy2 = min(info["height"], max(iy1 + 1, int(round(y2))))
        direct_motion = float(active_freq[iy1:iy2, ix1:ix2].mean())
        near_motion = float(dilated_mask[iy1:iy2, ix1:ix2].mean())

        if onset_k >= 4:
            pre_diffs = np.abs(
                grays[1:onset_k, iy1:iy2, ix1:ix2] - grays[: onset_k - 1, iy1:iy2, ix1:ix2]
            )
            pre_box_motion = float((pre_diffs > cfg.motion_diff_thresh).mean())
        else:
            pre_box_motion = None

        if (len(grays) - 1 - end_k) >= 4:
            post_diffs = np.abs(
                grays[end_k + 2 :, iy1:iy2, ix1:ix2] - grays[end_k + 1 : -1, iy1:iy2, ix1:ix2]
            )
            post_box_motion = float((post_diffs > cfg.motion_diff_thresh).mean())
        else:
            post_box_motion = None

        rx1, ry1 = max(0, ix1 - 40), max(0, iy1 - 40)
        rx2, ry2 = min(info["width"], ix2 + 40), min(info["height"], iy2 + 40)
        ring_patch = active_freq[ry1:ry2, rx1:rx2]
        ring_motion_p90 = float(np.percentile(ring_patch, 90)) if ring_patch.size > 0 else 0.0
        ring_motion_mean = float(ring_patch.mean()) if ring_patch.size > 0 else 0.0

        # How much the stationary object differs from pre-onset or post-end median (appearance energy)
        mad_contrast = 0.0
        if onset_k >= 3:
            pre_med = np.median(grays[:onset_k, iy1:iy2, ix1:ix2], axis=0)
            mad_contrast = max(mad_contrast, float(np.mean(np.abs(ref_crop - pre_med))))
        if (len(grays) - 1 - end_k) >= 3:
            post_med = np.median(grays[end_k + 1 :, iy1:iy2, ix1:ix2], axis=0)
            mad_contrast = max(mad_contrast, float(np.mean(np.abs(ref_crop - post_med))))

        candidates.append(
            {
                "box": [round(v, 1) for v in med_box],
                "area_px": round(area_px, 1),
                "area_ratio": round(area_ratio, 5),
                "num_windows": len(dets),
                "total_windows": len(medians),
                "first_win_idx": int(w_indices[0]),
                "last_win_idx": int(w_indices[-1]),
                "first_win_sec": round(first_t, 2),
                "last_win_sec": round(last_t, 2),
                "coarse_start_sec": round(coarse_start_sec, 2),
                "coarse_end_sec": round(coarse_end_sec, 2),
                "coarse_duration_sec": round(max(0.0, coarse_end_sec - coarse_start_sec), 2),
                "max_conf": round(float(max(confs)), 4),
                "mean_conf": round(float(np.mean(confs)), 4),
                "class_id": int(best_det["class_id"]),
                "direct_motion": round(direct_motion, 4),
                "near_motion": round(near_motion, 4),
                "pre_box_motion": round(pre_box_motion, 4) if pre_box_motion is not None else None,
                "post_box_motion": round(post_box_motion, 4) if post_box_motion is not None else None,
                "ring_motion_mean": round(ring_motion_mean, 4),
                "ring_motion_p90": round(ring_motion_p90, 4),
                "before_ncc": round(before_ncc, 4) if before_ncc is not None else None,
                "during_ncc": round(during_ncc, 4),
                "after_ncc": round(after_ncc, 4) if after_ncc is not None else None,
                "mad_contrast": round(mad_contrast, 2),
                "onset_k": int(onset_k),
                "end_k": int(end_k),
                "n_keyframes": int(len(times)),
                "best_win_idx": int(best_det["win_idx"]),
            }
        )

    return {
        "video_name": video_path.name,
        "video_stem": video_path.stem,
        "width": info["width"],
        "height": info["height"],
        "fps": round(info["fps"], 3),
        "duration_sec": round(info["duration_sec"], 2),
        "n_keyframes": int(len(times)),
        "n_windows": int(len(medians)),
        "candidates": candidates,
    }


def refine_onset_1fps(
    video_path: Path,
    candidate: dict[str, Any],
    info: dict[str, Any],
    cfg: Track4AnomalyConfig,
) -> float:
    """Refine anomaly start time to ~1s accuracy using 1-FPS crop backtracking."""
    coarse_start = float(candidate["coarse_start_sec"])
    if coarse_start <= 10.0:
        return 0.0

    box = tuple(float(v) for v in candidate["box"])
    ref_start = min(max(0.0, info["duration_sec"] - 10.0), coarse_start + 10.0)
    ref_frames, _ = extract_slice_1fps(video_path, ref_start, 8.0, info)
    if len(ref_frames) == 0:
        return coarse_start

    ref_med = np.median(ref_frames, axis=0).astype(np.uint8)
    ref_gray = cv2.cvtColor(ref_med, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref_crop = _crop_gray(ref_gray, box)

    slice_start = max(0.0, coarse_start - cfg.backtrack_margin_sec)
    slice_dur = (coarse_start + 15.0) - slice_start
    s_frames, s_times = extract_slice_1fps(video_path, slice_start, slice_dur, info)
    if len(s_frames) < 3:
        return coarse_start

    nccs = np.array(
        [
            _ncc(_crop_gray(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32), box), ref_crop)
            for fr in s_frames
        ],
        dtype=np.float64,
    )

    high = nccs >= cfg.ncc_match_thresh
    idx = len(s_times) - 1
    while idx > 0 and not high[idx]:
        idx -= 1
    if not high[idx]:
        return coarse_start

    while idx > 0:
        if high[idx - 1]:
            idx -= 1
        elif idx > 1 and high[idx - 2]:
            idx -= 2
        elif idx > 2 and high[idx - 3]:
            idx -= 3
        else:
            break

    refined = float(s_times[idx])
    return 0.0 if refined <= 5.0 else round(refined, 2)


def _is_full_video_static(c: dict[str, Any], duration: float, n_win: int) -> bool:
    """Detect candidates spanning nearly the entire video (including slight illumination drift)."""
    by_ncc = c["coarse_start_sec"] <= 18.0 and c["coarse_end_sec"] >= (duration - 25.0)
    by_wins = (
        n_win > 0
        and c["num_windows"] >= 0.80 * n_win
        and c["first_win_sec"] <= 18.0
        and c["last_win_sec"] >= (duration - 25.0)
    )
    return bool(by_ncc or by_wins)


def score_and_filter_candidates(
    video_record: dict[str, Any], cfg: Track4AnomalyConfig
) -> list[dict[str, Any]]:
    """Apply two-stage confirmation and onset localization rules to stationary candidates."""
    duration = float(video_record["duration_sec"])
    n_win = int(video_record.get("n_windows", 0))
    all_cands = video_record.get("candidates", [])
    accepted: list[dict[str, Any]] = []
    accepted_indices: set[int] = set()

    # Stage 1: High-precision anomaly confirmation
    for idx, c in enumerate(all_cands):
        if c["num_windows"] < cfg.min_windows:
            continue
        if c["coarse_duration_sec"] < cfg.min_persist_sec:
            continue
        if c["area_px"] < cfg.min_box_area_px or c["area_ratio"] > cfg.max_box_area_ratio:
            continue
        if c["max_conf"] < cfg.min_max_conf or c["mean_conf"] < cfg.min_mean_conf:
            continue
        if c["ring_motion_p90"] < cfg.min_ring_motion_p90:
            continue

        is_full = _is_full_video_static(c, duration, n_win)
        if is_full:
            if (
                c["max_conf"] < cfg.full_video_min_max_conf
                or c["ring_motion_p90"] < cfg.full_video_min_ring_motion_p90
                or c["area_px"] < cfg.full_video_min_box_area_px
                or c["during_ncc"] < cfg.full_video_min_during_ncc
            ):
                continue
            c_copy = dict(c)
            c_copy["coarse_start_sec"] = 0.0
            c_copy["coarse_end_sec"] = round(duration, 2)
            accepted.append(c_copy)
            accepted_indices.add(idx)
        else:
            if c["during_ncc"] < cfg.min_during_ncc:
                continue
            contrast_before = (
                (c["during_ncc"] - c["before_ncc"]) if c["before_ncc"] is not None else 0.0
            )
            contrast_after = (
                (c["during_ncc"] - c["after_ncc"]) if c["after_ncc"] is not None else 0.0
            )
            if max(contrast_before, contrast_after) < cfg.min_onset_contrast:
                continue
            if float(c.get("mad_contrast", 0.0)) < cfg.min_mad_contrast:
                continue
            c_copy = dict(c)
            if c_copy["coarse_start_sec"] <= 18.0:
                c_copy["coarse_start_sec"] = 0.0
            accepted.append(c_copy)
            accepted_indices.add(idx)

    if not accepted:
        return []

    # Stage 2: Once video is confirmed anomalous, check for earlier high-persistence
    # precursor/initial-incident vehicles (e.g., smaller/shorter car before responder arrives)
    earliest_stage1 = min(float(c["coarse_start_sec"]) for c in accepted)
    for idx, c in enumerate(all_cands):
        if idx in accepted_indices:
            continue
        if float(c["coarse_start_sec"]) >= earliest_stage1:
            continue
        if _is_full_video_static(c, duration, n_win):
            continue
        if c["num_windows"] < cfg.onset_search_min_windows:
            continue
        if c["coarse_duration_sec"] < cfg.onset_search_min_persist_sec:
            continue
        if c["area_px"] < cfg.min_box_area_px or c["area_ratio"] > cfg.max_box_area_ratio:
            continue
        if c["max_conf"] < cfg.onset_search_min_max_conf:
            continue
        if c["ring_motion_p90"] < cfg.min_ring_motion_p90:
            continue
        if c["during_ncc"] < cfg.onset_search_min_during_ncc:
            continue

        contrast_before = (
            (c["during_ncc"] - c["before_ncc"]) if c["before_ncc"] is not None else 0.0
        )
        contrast_after = (
            (c["during_ncc"] - c["after_ncc"]) if c["after_ncc"] is not None else 0.0
        )
        if max(contrast_before, contrast_after) < cfg.onset_search_min_contrast:
            continue
        if float(c.get("mad_contrast", 0.0)) < cfg.onset_search_min_mad:
            continue

        c_copy = dict(c)
        if c_copy["coarse_start_sec"] <= 18.0:
            c_copy["coarse_start_sec"] = 0.0
        accepted.append(c_copy)

    accepted.sort(key=lambda c: (c["coarse_start_sec"], -c["max_conf"]))
    return accepted


def build_track4_alerts_and_summary(
    accepted: list[dict[str, Any]],
    fps: float,
    refined_starts: Optional[list[float]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert accepted Track 4 anomaly candidates to standard project alert schema."""
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(accepted, start=1):
        start_t = refined_starts[idx - 1] if refined_starts is not None else float(c["coarse_start_sec"])
        end_t = float(c["coarse_end_sec"])
        dur = max(0.0, end_t - start_t)
        alert_type = ALERT_STALLED_VEHICLE
        if len(accepted) >= 2:
            for other in accepted:
                if other is c:
                    continue
                if abs(float(other["coarse_start_sec"]) - float(c["coarse_start_sec"])) <= 30.0:
                    if _box_iou(tuple(c["box"]), tuple(other["box"])) >= 0.05:
                        alert_type = ALERT_CRASH
                        break

        rows.append(
            {
                "alert_id": idx,
                "alert_type": alert_type,
                "track_ids": f"bg_{idx}",
                "start_frame": int(round(start_t * fps)),
                "end_frame": int(round(end_t * fps)),
                "start_time_sec": round(start_t, 3),
                "end_time_sec": round(end_t, 3),
                "duration_sec": round(dur, 3),
                "confidence": round(float(c["max_conf"]), 3),
                "details": (
                    f"box={c['box']};wins={c['num_windows']};"
                    f"ring_motion={c['ring_motion_p90']:.2f};ncc={c['during_ncc']:.2f}"
                ),
            }
        )

    alerts_df = pd.DataFrame.from_records(rows, columns=ALERT_COLUMNS)
    counts = alerts_df["alert_type"].value_counts().to_dict() if not alerts_df.empty else {}
    summary = {
        "total_alerts": int(len(alerts_df)),
        "by_type": {
            ALERT_STALLED_VEHICLE: int(counts.get(ALERT_STALLED_VEHICLE, 0)),
            ALERT_CRASH: int(counts.get(ALERT_CRASH, 0)),
            "unusual_trajectory": 0,
        },
        "first_anomaly_time_sec": (
            round(float(alerts_df["start_time_sec"].min()), 3) if not alerts_df.empty else None
        ),
    }
    return alerts_df, summary
