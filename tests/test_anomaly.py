"""Unit tests for track-based stalled vehicle, crash, and unusual trajectory detection."""

from __future__ import annotations

import unittest

import pandas as pd

from src.anomaly import (
    ALERT_CRASH,
    ALERT_STALLED_VEHICLE,
    ALERT_UNUSUAL_TRAJECTORY,
    AnomalyConfig,
    AnomalyDetector,
)


def _make_rows(
    track_id: int,
    coords: list[tuple[float, float]],
    fps: float = 10.0,
    start_frame: int = 0,
    in_roi: bool = True,
    is_unusual: bool = False,
    unusual_reasons: str = "",
) -> list[dict]:
    rows = []
    for i, (cx, cy) in enumerate(coords):
        f = start_frame + i
        rows.append(
            {
                "frame_id": f,
                "timestamp_sec": f / fps,
                "track_id": track_id,
                "x1": cx - 20.0,
                "y1": cy - 15.0,
                "x2": cx + 20.0,
                "y2": cy + 15.0,
                "cx": cx,
                "cy": cy,
                "in_roi": in_roi,
                "is_unusual": is_unusual,
                "unusual_reasons": unusual_reasons,
            }
        )
    return rows


class TestAnomalyDetector(unittest.TestCase):
    def test_stalled_vehicle_requires_roi_and_prior_motion(self) -> None:
        cfg = AnomalyConfig(
            stall_min_duration_sec=5.0,
            stall_max_disp_px=10.0,
            stall_min_frames=10,
            stall_require_prior_motion=True,
            stall_prior_min_disp_px=20.0,
            require_in_roi=True,
        )
        detector = AnomalyDetector(cfg)

        rows: list[dict] = []
        # Track 1: drives 40px into ROI then stops for 6s -> MUST trigger
        pts1 = [(100.0 + 4.0 * i, 200.0) for i in range(12)] + [(144.0, 200.0)] * 65
        rows.extend(_make_rows(1, pts1, fps=10.0, in_roi=True))

        # Track 2: static parked vehicle outside ROI -> MUST NOT trigger
        rows.extend(_make_rows(2, [(50.0, 50.0)] * 80, fps=10.0, in_roi=False))

        # Track 3: permanently stationary inside ROI with no prior motion -> MUST NOT trigger
        rows.extend(_make_rows(3, [(300.0, 300.0)] * 80, fps=10.0, in_roi=True))

        res = detector.analyze_tracks(pd.DataFrame(rows))
        stalls = res.alerts_df[res.alerts_df["alert_type"] == ALERT_STALLED_VEHICLE]
        self.assertEqual(len(stalls), 1)
        self.assertEqual(str(stalls.iloc[0]["track_ids"]), "1")

    def test_crash_requires_approach_and_both_stopped(self) -> None:
        cfg = AnomalyConfig(
            stall_min_duration_sec=100.0,  # isolate crash test
            crash_iou_thresh=0.40,
            crash_min_overlap_frames=5,
            crash_pre_window_sec=3.0,
            crash_pre_min_disp_px=25.0,
            crash_post_window_sec=3.0,
            crash_post_max_disp_px=15.0,
            crash_post_min_frames=6,
            crash_require_both_stopped=True,
        )
        detector = AnomalyDetector(cfg)

        # Track 10 drives toward Track 11, collides at frame 20, both stop for 4s
        pts10 = [(100.0 + 5.0 * i, 200.0) for i in range(20)] + [(200.0, 200.0)] * 45
        pts11 = [(202.0, 200.0)] * 65

        # Track 20 passes over stopped Track 21 (occlusion) without stopping -> NOT a crash
        pts20 = [(400.0 + 10.0 * i, 400.0) for i in range(65)]
        pts21 = [(600.0, 400.0)] * 65

        df = pd.DataFrame(
            _make_rows(10, pts10)
            + _make_rows(11, pts11)
            + _make_rows(20, pts20)
            + _make_rows(21, pts21)
        )
        res = detector.analyze_tracks(df)
        crashes = res.alerts_df[res.alerts_df["alert_type"] == ALERT_CRASH]
        self.assertEqual(len(crashes), 1)
        self.assertEqual(str(crashes.iloc[0]["track_ids"]), "10;11")

    def test_unusual_trajectory_passthrough(self) -> None:
        detector = AnomalyDetector()
        df = pd.DataFrame(
            _make_rows(
                7,
                [(100.0 + 10.0 * i, 100.0) for i in range(10)],
                is_unusual=True,
                unusual_reasons="u_turn",
            )
        )
        res = detector.analyze_tracks(df)
        unusual = res.alerts_df[res.alerts_df["alert_type"] == ALERT_UNUSUAL_TRAJECTORY]
        self.assertEqual(len(unusual), 1)
        self.assertEqual(unusual.iloc[0]["details"], "u_turn")


if __name__ == "__main__":
    unittest.main()
