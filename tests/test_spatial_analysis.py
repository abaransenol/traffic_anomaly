"""Unit tests for spatial region association, movement classification, and unusual rules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import pandas as pd

    from src.spatial_analysis import (
        AllowedMovement,
        CameraSpatialConfig,
        PolygonRegion,
        SpatialMovementAnalyzer,
        SpatialRulesConfig,
        UNUSUAL_DISALLOWED_MOVEMENT,
        UNUSUAL_U_TURN,
        UNUSUAL_WRONG_WAY_ENTRY,
        UNUSUAL_WRONG_WAY_HEADING,
        classify_turn_from_angle,
        signed_turn_angle_deg,
        vector_angle_diff_deg,
    )

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def _make_track_rows(
    track_id: int,
    points: list[tuple[float, float]],
    start_frame: int = 0,
    fps: float = 10.0,
    class_id: int = 2,
    class_name: str = "car",
) -> list[dict]:
    rows = []
    for i, (x, y) in enumerate(points):
        frame_id = start_frame + i
        rows.append(
            {
                "frame_id": frame_id,
                "timestamp_sec": frame_id / fps,
                "track_id": track_id,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": 0.9,
                "x1": x - 15,
                "y1": y - 20,
                "x2": x + 15,
                "y2": y,
                "cx": x,
                "cy": y - 10,
                "bx": x,
                "by": y,
            }
        )
    return rows


def _make_intersection_config() -> CameraSpatialConfig:
    return CameraSpatialConfig(
        camera_id="test_cam",
        frame_width=1000,
        frame_height=1000,
        roi_polygon=[(0, 0), (1000, 0), (1000, 1000), (0, 1000)],
        entry_zones=[
            PolygonRegion(
                id="S_entry",
                role="entry",
                lane_id="S_in",
                approach="south",
                expected_direction=(0, -1),
                points=[(500, 700), (700, 700), (700, 950), (500, 950)],
            ),
            PolygonRegion(
                id="W_entry",
                role="entry",
                lane_id="W_in",
                approach="west",
                expected_direction=(1, 0),
                points=[(50, 500), (300, 500), (300, 700), (50, 700)],
            ),
        ],
        exit_zones=[
            PolygonRegion(
                id="N_exit",
                role="exit",
                lane_id="N_out",
                approach="north",
                expected_direction=(0, -1),
                points=[(500, 50), (700, 50), (700, 300), (500, 300)],
            ),
            PolygonRegion(
                id="E_exit",
                role="exit",
                lane_id="E_out",
                approach="east",
                expected_direction=(1, 0),
                points=[(700, 500), (950, 500), (950, 700), (700, 700)],
            ),
            PolygonRegion(
                id="S_exit",
                role="exit",
                lane_id="S_out",
                approach="south",
                expected_direction=(0, 1),
                points=[(300, 700), (500, 700), (500, 950), (300, 950)],
            ),
        ],
        allowed_movements=[
            AllowedMovement(
                id="S_straight",
                entry_lane="S_in",
                exit_lane="N_out",
                movement_type="straight",
                allowed=True,
            ),
            AllowedMovement(
                id="S_right",
                entry_lane="S_in",
                exit_lane="E_out",
                movement_type="right",
                allowed=True,
            ),
            AllowedMovement(
                id="S_left_disallowed",
                entry_lane="S_in",
                exit_lane="W_out",
                movement_type="left",
                allowed=False,
            ),
        ],
        rules=SpatialRulesConfig(
            min_track_points=5,
            min_displacement_px=30.0,
            min_zone_hits=2,
            min_heading_points_for_wrong_way=3,
        ),
    )


@unittest.skipUnless(HAS_DEPS, "Requires numpy, opencv-python, pandas, and pyyaml")
class TestSpatialAnalysis(unittest.TestCase):
    def test_turn_angles_in_image_coordinates(self) -> None:
        # Driving UP (0, -1): turning right goes toward (+1, 0), turning left toward (-1, 0)
        self.assertAlmostEqual(signed_turn_angle_deg((0, -1), (0, -1)), 0.0)
        self.assertAlmostEqual(signed_turn_angle_deg((0, -1), (1, 0)), 90.0)
        self.assertAlmostEqual(signed_turn_angle_deg((0, -1), (-1, 0)), -90.0)

        # Driving DOWN (0, 1): driver's right is (-1, 0), driver's left is (+1, 0)
        self.assertAlmostEqual(signed_turn_angle_deg((0, 1), (-1, 0)), 90.0)
        self.assertAlmostEqual(signed_turn_angle_deg((0, 1), (1, 0)), -90.0)

        self.assertEqual(classify_turn_from_angle(10.0), "straight")
        self.assertEqual(classify_turn_from_angle(65.0), "right")
        self.assertEqual(classify_turn_from_angle(-65.0), "left")
        self.assertAlmostEqual(vector_angle_diff_deg((0, -1), (0, 1)), 180.0)

    def test_config_yaml_round_trip(self) -> None:
        config = _make_intersection_config()
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "cam.yaml"
            config.to_yaml(yaml_path)
            loaded = CameraSpatialConfig.from_yaml(yaml_path)
            self.assertEqual(loaded.camera_id, "test_cam")
            self.assertEqual(len(loaded.entry_zones), 2)
            self.assertEqual(len(loaded.exit_zones), 3)
            self.assertEqual(len(loaded.allowed_movements), 3)

    def test_normal_and_unusual_movements(self) -> None:
        config = _make_intersection_config()
        analyzer = SpatialMovementAnalyzer(config)

        rows: list[dict] = []
        # Track 1: S_entry -> N_exit (allowed straight)
        rows.extend(
            _make_track_rows(
                1,
                [(600, 900), (600, 800), (600, 600), (600, 400), (600, 200), (600, 120)],
            )
        )
        # Track 2: S_entry -> E_exit (allowed right turn)
        rows.extend(
            _make_track_rows(
                2,
                [(600, 900), (600, 780), (620, 640), (740, 600), (830, 600), (910, 600)],
            )
        )
        # Track 3: S_entry -> S_exit (U-turn + disallowed)
        rows.extend(
            _make_track_rows(
                3,
                [(600, 900), (600, 750), (500, 600), (400, 750), (400, 850), (400, 920)],
            )
        )
        # Track 4: W_entry -> N_exit (not listed in allowed_movements -> geometric left + disallowed)
        rows.extend(
            _make_track_rows(
                4,
                [(100, 600), (220, 600), (420, 560), (580, 420), (600, 260), (600, 140)],
            )
        )
        # Track 5: N_exit -> S_entry (wrong-way entry + wrong-way heading)
        rows.extend(
            _make_track_rows(
                5,
                [(600, 100), (600, 200), (600, 280), (600, 500), (600, 750), (600, 850), (600, 920)],
            )
        )

        df = pd.DataFrame(rows)
        result = analyzer.analyze_tracks(df)
        by_id = result.movements_df.set_index("track_id")

        self.assertEqual(by_id.loc[1, "movement_type"], "straight")
        self.assertEqual(by_id.loc[1, "classification_source"], "config")
        self.assertFalse(bool(by_id.loc[1, "is_unusual"]))

        self.assertEqual(by_id.loc[2, "movement_type"], "right")
        self.assertFalse(bool(by_id.loc[2, "is_unusual"]))

        self.assertTrue(bool(by_id.loc[3, "is_unusual"]))
        self.assertIn(UNUSUAL_U_TURN, by_id.loc[3, "unusual_reasons"])
        self.assertIn(UNUSUAL_DISALLOWED_MOVEMENT, by_id.loc[3, "unusual_reasons"])

        self.assertEqual(by_id.loc[4, "movement_type"], "left")
        self.assertEqual(by_id.loc[4, "classification_source"], "geometry")
        self.assertTrue(bool(by_id.loc[4, "is_unusual"]))
        self.assertIn(UNUSUAL_DISALLOWED_MOVEMENT, by_id.loc[4, "unusual_reasons"])

        self.assertTrue(bool(by_id.loc[5, "is_unusual"]))
        self.assertIn(UNUSUAL_WRONG_WAY_ENTRY, by_id.loc[5, "unusual_reasons"])
        self.assertIn(UNUSUAL_WRONG_WAY_HEADING, by_id.loc[5, "unusual_reasons"])

        self.assertEqual(result.summary["total_tracks"], 5)
        self.assertEqual(result.summary["unusual_count"], 3)
        self.assertEqual(int(result.counts_df["count"].sum()), 5)

    def test_sample_intersection_yaml_is_valid(self) -> None:
        sample_yaml = Path(__file__).resolve().parents[1] / "configs" / "cameras" / "sample_intersection.yaml"
        config = CameraSpatialConfig.from_yaml(sample_yaml)
        self.assertEqual(config.camera_id, "sample_cam")
        self.assertGreaterEqual(len(config.entry_zones), 1)
        self.assertGreaterEqual(len(config.exit_zones), 1)
        self.assertGreaterEqual(len(config.allowed_movements), 1)

    def test_empty_tracks_dataframe(self) -> None:
        config = _make_intersection_config()
        analyzer = SpatialMovementAnalyzer(config)
        empty_df = pd.DataFrame(columns=["frame_id", "timestamp_sec", "track_id", "bx", "by"])
        result = analyzer.analyze_tracks(empty_df)
        self.assertTrue(result.movements_df.empty)
        self.assertTrue(result.counts_df.empty)
        self.assertEqual(result.summary["total_tracks"], 0)


if __name__ == "__main__":
    unittest.main()
