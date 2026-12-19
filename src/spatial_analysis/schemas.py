"""Shared data contracts and constants for spatial region and movement analysis."""

from __future__ import annotations

MOVEMENT_CLASSES: tuple[str, ...] = ("left", "right", "straight", "unknown")

UNUSUAL_DISALLOWED_MOVEMENT = "disallowed_movement"
UNUSUAL_U_TURN = "u_turn"
UNUSUAL_WRONG_WAY_ENTRY = "wrong_way_entry"
UNUSUAL_WRONG_WAY_HEADING = "wrong_way_heading"

MOVEMENT_COLUMNS: list[str] = [
    "track_id",
    "class_id",
    "class_name",
    "first_frame",
    "last_frame",
    "entry_time_sec",
    "exit_time_sec",
    "duration_sec",
    "num_points",
    "entry_lane",
    "exit_lane",
    "entry_zone",
    "exit_zone",
    "movement_type",
    "movement_id",
    "classification_source",
    "is_unusual",
    "unusual_reasons",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "displacement_px",
    "path_length_px",
    "turn_angle_deg",
    "avg_confidence",
]

COUNT_COLUMNS: list[str] = [
    "movement_id",
    "entry_lane",
    "exit_lane",
    "movement_type",
    "class_name",
    "count",
]

ANNOTATED_TRACK_EXTRA_COLUMNS: list[str] = [
    "in_roi",
    "lane_id",
    "entry_zone",
    "exit_zone",
    "movement_type",
    "is_unusual",
    "unusual_reasons",
]
