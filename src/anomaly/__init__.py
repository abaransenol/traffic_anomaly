"""Crash and stalled-vehicle anomaly detection (Member 3 - xcoskua00)."""

from .detector import AnomalyConfig, AnomalyDetector, AnomalyResult
from .schemas import (
    ALERT_COLUMNS,
    ALERT_CRASH,
    ALERT_STALLED_VEHICLE,
    ALERT_UNUSUAL_TRAJECTORY,
)
from .track4_detector import (
    Track4AnomalyConfig,
    build_track4_alerts_and_summary,
    extract_video_candidates,
    refine_onset_1fps,
    score_and_filter_candidates,
)

__all__ = [
    "ALERT_COLUMNS",
    "ALERT_CRASH",
    "ALERT_STALLED_VEHICLE",
    "ALERT_UNUSUAL_TRAJECTORY",
    "AnomalyConfig",
    "AnomalyDetector",
    "AnomalyResult",
    "Track4AnomalyConfig",
    "build_track4_alerts_and_summary",
    "extract_video_candidates",
    "refine_onset_1fps",
    "score_and_filter_candidates",
]
