"""Duran araç (stalled vehicle), kaza (crash) ve kural dışı hareket anomali tespiti."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .schemas import (
    ALERT_COLUMNS,
    ALERT_CRASH,
    ALERT_STALLED_VEHICLE,
    ALERT_UNUSUAL_TRAJECTORY,
)

REQUIRED_COLUMNS = {"frame_id", "timestamp_sec", "track_id", "x1", "y1", "x2", "y2", "cx", "cy"}


@dataclass
class AnomalyConfig:
    """Anomali tespiti eşik değerleri (kameraya ve FPS'e göre ayarlanabilir)."""

    # Stalled vehicle parameters
    stall_min_duration_sec: float = 45.0
    stall_max_disp_px: float = 18.0
    stall_min_frames: int = 20
    stall_require_prior_motion: bool = True
    stall_prior_min_disp_px: float = 25.0

    # Crash parameters (overlap + prior approach + both vehicles stationary post-impact)
    crash_iou_thresh: float = 0.40
    crash_min_overlap_frames: int = 5
    crash_pre_window_sec: float = 3.0
    crash_pre_min_disp_px: float = 30.0
    crash_post_window_sec: float = 5.0
    crash_post_max_disp_px: float = 20.0
    crash_post_min_frames: int = 8
    crash_require_both_stopped: bool = True

    # ROI & spatial integration
    require_in_roi: bool = True
    include_unusual_movements: bool = True


@dataclass
class AnomalyResult:
    """Anomali tespit çıktıları."""

    alerts_df: pd.DataFrame
    summary: dict


def _compute_iou(
    box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]
) -> float:
    """İki bounding box (x1, y1, x2, y2) arasındaki IoU değerini döndürür."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area


class AnomalyDetector:
    """Tracking CSV üzerinde duran araç, kaza ve kural dışı hareket uyarıları üretir."""

    def __init__(self, config: Optional[AnomalyConfig] = None) -> None:
        self.config = config or AnomalyConfig()

    def analyze_csv(self, tracks_csv: str | Path) -> AnomalyResult:
        df = pd.read_csv(tracks_csv, low_memory=False)
        return self.analyze_tracks(df)

    def analyze_tracks(self, tracks_df: pd.DataFrame) -> AnomalyResult:
        missing = REQUIRED_COLUMNS - set(tracks_df.columns)
        if missing:
            raise ValueError(f"tracks_df şu zorunlu sütunları içermeli: {sorted(missing)}")

        if tracks_df.empty:
            empty_df = pd.DataFrame(columns=ALERT_COLUMNS)
            return AnomalyResult(alerts_df=empty_df, summary=self._build_summary(empty_df))

        df = tracks_df.sort_values(["frame_id", "track_id"]).reset_index(drop=True)

        # Restrict stalled/crash analysis to active roadway ROI when available
        if self.config.require_in_roi and "in_roi" in df.columns:
            roi_mask = df["in_roi"].astype(str).str.lower().isin(["true", "1", "yes"])
            roi_df = df[roi_mask].reset_index(drop=True)
        else:
            roi_df = df

        alerts: list[dict] = []
        if not roi_df.empty:
            alerts.extend(self._detect_stalled_vehicles(roi_df))
            alerts.extend(self._detect_crashes(roi_df))

        if self.config.include_unusual_movements and "is_unusual" in df.columns:
            alerts.extend(self._collect_unusual_movements(df))

        alerts.sort(key=lambda a: (a["start_time_sec"], a["alert_type"]))
        for idx, alert in enumerate(alerts, start=1):
            alert["alert_id"] = idx

        alerts_df = pd.DataFrame.from_records(alerts, columns=ALERT_COLUMNS)
        return AnomalyResult(alerts_df=alerts_df, summary=self._build_summary(alerts_df))

    def _detect_stalled_vehicles(self, df: pd.DataFrame) -> list[dict]:
        """Belirli süre boyunca ROI içinde hareketsiz kalan araçları bulur."""
        cfg = self.config
        found: list[dict] = []

        for track_id, grp in df.groupby("track_id", sort=True):
            grp = grp.sort_values("frame_id")
            times = grp["timestamp_sec"].to_numpy(dtype=float)
            frames = grp["frame_id"].to_numpy(dtype=int)
            cxs = grp["cx"].to_numpy(dtype=float)
            cys = grp["cy"].to_numpy(dtype=float)

            n = len(grp)
            if n < max(2, cfg.stall_min_frames):
                continue
            if (times[-1] - times[0]) < cfg.stall_min_duration_sec:
                continue

            i = 0
            while i < n:
                j = i
                while j < n and (times[j] - times[i]) < cfg.stall_min_duration_sec:
                    j += 1
                if j >= n:
                    break

                if (j - i + 1) < cfg.stall_min_frames:
                    i += 1
                    continue

                dx = cxs[i : j + 1] - cxs[i]
                dy = cys[i : j + 1] - cys[i]
                max_disp = float(np.max(np.hypot(dx, dy)))

                if max_disp <= cfg.stall_max_disp_px:
                    end_idx = j
                    while end_idx + 1 < n:
                        next_disp = float(
                            np.hypot(cxs[end_idx + 1] - cxs[i], cys[end_idx + 1] - cys[i])
                        )
                        if next_disp <= cfg.stall_max_disp_px:
                            end_idx += 1
                        else:
                            break

                    # Filter permanently parked roadside objects if prior motion is required
                    prior_disp = (
                        float(np.max(np.hypot(cxs[: i + 1] - cxs[i], cys[: i + 1] - cys[i])))
                        if i > 0
                        else 0.0
                    )
                    if cfg.stall_require_prior_motion and prior_disp < cfg.stall_prior_min_disp_px:
                        i = end_idx + 1
                        continue

                    duration = float(times[end_idx] - times[i])
                    found.append(
                        {
                            "alert_id": 0,
                            "alert_type": ALERT_STALLED_VEHICLE,
                            "track_ids": str(int(track_id)),
                            "start_frame": int(frames[i]),
                            "end_frame": int(frames[end_idx]),
                            "start_time_sec": round(float(times[i]), 3),
                            "end_time_sec": round(float(times[end_idx]), 3),
                            "duration_sec": round(duration, 3),
                            "confidence": round(min(1.0, 0.55 + 0.008 * duration), 3),
                            "details": f"max_disp={max_disp:.1f}px;prior_disp={prior_disp:.1f}px",
                        }
                    )
                    i = end_idx + 1
                else:
                    i += 1

        return found

    def _detect_crashes(self, df: pd.DataFrame) -> list[dict]:
        """Hareketli yaklaşma + yüksek IoU çakışması + sonrasında durgun kalma ile kaza tespiti."""
        cfg = self.config
        pair_hits: dict[tuple[int, int], list[tuple[int, float, float]]] = {}

        for frame_id, grp in df.groupby("frame_id", sort=True):
            if len(grp) < 2:
                continue
            rows = grp[["track_id", "timestamp_sec", "x1", "y1", "x2", "y2"]].to_numpy()
            n = len(rows)
            for a in range(n):
                id_a = int(rows[a, 0])
                t_a = float(rows[a, 1])
                box_a = (
                    float(rows[a, 2]),
                    float(rows[a, 3]),
                    float(rows[a, 4]),
                    float(rows[a, 5]),
                )
                for b in range(a + 1, n):
                    id_b = int(rows[b, 0])
                    box_b = (
                        float(rows[b, 2]),
                        float(rows[b, 3]),
                        float(rows[b, 4]),
                        float(rows[b, 5]),
                    )
                    iou = _compute_iou(box_a, box_b)
                    if iou >= cfg.crash_iou_thresh:
                        key = (min(id_a, id_b), max(id_a, id_b))
                        pair_hits.setdefault(key, []).append((int(frame_id), t_a, iou))

        found: list[dict] = []
        by_track = {int(tid): grp.sort_values("frame_id") for tid, grp in df.groupby("track_id")}

        for (id_a, id_b), hits in pair_hits.items():
            if len(hits) < cfg.crash_min_overlap_frames:
                continue

            start_frame, start_time, _ = hits[0]
            end_frame, end_time, _ = hits[-1]
            max_iou = max(h[2] for h in hits)

            stopped_count = 0
            approached_count = 0
            for tid in (id_a, id_b):
                tgrp = by_track.get(tid)
                if tgrp is None:
                    continue

                # Check motion prior to overlap (avoids flagging two already-parked vehicles)
                pre = tgrp[
                    (tgrp["timestamp_sec"] >= start_time - cfg.crash_pre_window_sec)
                    & (tgrp["timestamp_sec"] <= start_time)
                ]
                if len(pre) >= 2:
                    pre_dx = pre["cx"].to_numpy(dtype=float) - float(pre["cx"].iloc[-1])
                    pre_dy = pre["cy"].to_numpy(dtype=float) - float(pre["cy"].iloc[-1])
                    if float(np.max(np.hypot(pre_dx, pre_dy))) >= cfg.crash_pre_min_disp_px:
                        approached_count += 1

                # Check low displacement right after overlap
                post = tgrp[
                    (tgrp["timestamp_sec"] >= start_time)
                    & (tgrp["timestamp_sec"] <= start_time + cfg.crash_post_window_sec)
                ]
                if len(post) < cfg.crash_post_min_frames:
                    continue
                if (float(post["timestamp_sec"].iloc[-1]) - float(post["timestamp_sec"].iloc[0])) < (
                    cfg.crash_post_window_sec * 0.5
                ):
                    continue
                dx = post["cx"].to_numpy(dtype=float) - float(post["cx"].iloc[0])
                dy = post["cy"].to_numpy(dtype=float) - float(post["cy"].iloc[0])
                if float(np.max(np.hypot(dx, dy))) <= cfg.crash_post_max_disp_px:
                    stopped_count += 1

            min_stopped = 2 if cfg.crash_require_both_stopped else 1
            if stopped_count >= min_stopped and approached_count >= 1:
                found.append(
                    {
                        "alert_id": 0,
                        "alert_type": ALERT_CRASH,
                        "track_ids": f"{id_a};{id_b}",
                        "start_frame": int(start_frame),
                        "end_frame": int(end_frame),
                        "start_time_sec": round(float(start_time), 3),
                        "end_time_sec": round(float(end_time), 3),
                        "duration_sec": round(max(0.0, float(end_time - start_time)), 3),
                        "confidence": round(min(1.0, 0.5 + 0.5 * max_iou), 3),
                        "details": f"max_iou={max_iou:.2f};overlap_frames={len(hits)}",
                    }
                )

        return found

    def _collect_unusual_movements(self, df: pd.DataFrame) -> list[dict]:
        """Spatial Analysis (Bahri) modülünün işaretlediği kural dışı hareketleri ekler."""
        mask = df["is_unusual"].astype(str).str.lower().isin(["true", "1", "yes"])
        unusual = df[mask]
        if unusual.empty:
            return []

        found: list[dict] = []
        for track_id, grp in unusual.groupby("track_id", sort=True):
            grp = grp.sort_values("frame_id")
            start_t = float(grp["timestamp_sec"].iloc[0])
            end_t = float(grp["timestamp_sec"].iloc[-1])
            reason = (
                str(grp["unusual_reasons"].iloc[0]) if "unusual_reasons" in grp.columns else ""
            )
            found.append(
                {
                    "alert_id": 0,
                    "alert_type": ALERT_UNUSUAL_TRAJECTORY,
                    "track_ids": str(int(track_id)),
                    "start_frame": int(grp["frame_id"].iloc[0]),
                    "end_frame": int(grp["frame_id"].iloc[-1]),
                    "start_time_sec": round(start_t, 3),
                    "end_time_sec": round(end_t, 3),
                    "duration_sec": round(max(0.0, end_t - start_t), 3),
                    "confidence": 0.9,
                    "details": reason,
                }
            )
        return found

    @staticmethod
    def _build_summary(alerts_df: pd.DataFrame) -> dict:
        if alerts_df.empty:
            return {
                "total_alerts": 0,
                "by_type": {
                    ALERT_STALLED_VEHICLE: 0,
                    ALERT_CRASH: 0,
                    ALERT_UNUSUAL_TRAJECTORY: 0,
                },
                "first_anomaly_time_sec": None,
            }

        counts = alerts_df["alert_type"].value_counts().to_dict()
        return {
            "total_alerts": int(len(alerts_df)),
            "by_type": {
                ALERT_STALLED_VEHICLE: int(counts.get(ALERT_STALLED_VEHICLE, 0)),
                ALERT_CRASH: int(counts.get(ALERT_CRASH, 0)),
                ALERT_UNUSUAL_TRAJECTORY: int(counts.get(ALERT_UNUSUAL_TRAJECTORY, 0)),
            },
            "first_anomaly_time_sec": round(float(alerts_df["start_time_sec"].min()), 3),
        }
