"""Anomali tespiti modülü için ortak sabitler ve çıktı sütun adları."""

from __future__ import annotations

ALERT_STALLED_VEHICLE = "stalled_vehicle"
ALERT_CRASH = "crash"
ALERT_UNUSUAL_TRAJECTORY = "unusual_trajectory"

ALERT_COLUMNS: list[str] = [
    "alert_id",
    "alert_type",       # "stalled_vehicle", "crash", "unusual_trajectory"
    "track_ids",        # Örn: "12" veya kaza için "12;15"
    "start_frame",
    "end_frame",
    "start_time_sec",
    "end_time_sec",
    "duration_sec",
    "confidence",       # 0.0 - 1.0 arası basit güven skoru
    "details",          # Açıklayıcı kısa not (örn. "max_iou=0.42")
]