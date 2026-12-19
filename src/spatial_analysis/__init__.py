"""Spatial regions, lane association, and movement classification (Member 2 - xadsayb00)."""

from .analyzer import MovementAnalysisResult, SpatialMovementAnalyzer
from .config import (
    AllowedMovement,
    CameraSpatialConfig,
    PolygonRegion,
    SpatialRulesConfig,
)
from .geometry import (
    classify_turn_from_angle,
    estimate_heading_vector,
    path_length,
    point_distance_to_polygon,
    point_in_polygon,
    signed_turn_angle_deg,
    vector_angle_diff_deg,
)
from .schemas import (
    ANNOTATED_TRACK_EXTRA_COLUMNS,
    COUNT_COLUMNS,
    MOVEMENT_CLASSES,
    MOVEMENT_COLUMNS,
    UNUSUAL_DISALLOWED_MOVEMENT,
    UNUSUAL_U_TURN,
    UNUSUAL_WRONG_WAY_ENTRY,
    UNUSUAL_WRONG_WAY_HEADING,
)
from .visualization import draw_spatial_zones, render_annotated_video

__all__ = [
    "AllowedMovement",
    "ANNOTATED_TRACK_EXTRA_COLUMNS",
    "COUNT_COLUMNS",
    "CameraSpatialConfig",
    "MOVEMENT_CLASSES",
    "MOVEMENT_COLUMNS",
    "MovementAnalysisResult",
    "PolygonRegion",
    "SpatialMovementAnalyzer",
    "SpatialRulesConfig",
    "UNUSUAL_DISALLOWED_MOVEMENT",
    "UNUSUAL_U_TURN",
    "UNUSUAL_WRONG_WAY_ENTRY",
    "UNUSUAL_WRONG_WAY_HEADING",
    "classify_turn_from_angle",
    "draw_spatial_zones",
    "estimate_heading_vector",
    "path_length",
    "point_distance_to_polygon",
    "point_in_polygon",
    "render_annotated_video",
    "signed_turn_angle_deg",
    "vector_angle_diff_deg",
]
