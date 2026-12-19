"""OpenCV-based geometry and trajectory helpers for intersection analysis."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np

Point2D = tuple[float, float]
Vector2D = tuple[float, float]


def to_contour(polygon: Sequence[Point2D]) -> np.ndarray:
    """Convert a sequence of (x, y) vertices into an OpenCV contour array."""
    pts = np.asarray(polygon, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("Polygon must contain at least 3 (x, y) points.")
    return pts.reshape((-1, 1, 2))


def point_in_polygon(
    point: Point2D,
    polygon: Sequence[Point2D],
    include_boundary: bool = True,
) -> bool:
    """Check whether (x, y) lies inside a polygon using cv2.pointPolygonTest."""
    contour = to_contour(polygon)
    dist = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
    return dist >= 0 if include_boundary else dist > 0


def point_distance_to_polygon(point: Point2D, polygon: Sequence[Point2D]) -> float:
    """Signed distance from (x, y) to polygon edge (positive inside, negative outside)."""
    contour = to_contour(polygon)
    return float(cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), True))


def vector_norm(vec: Vector2D) -> float:
    """Euclidean magnitude of a 2D vector."""
    return math.hypot(vec[0], vec[1])


def path_length(points: Sequence[Point2D]) -> float:
    """Cumulative Euclidean length along an ordered sequence of (x, y) points."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def estimate_heading_vector(
    points: Sequence[Point2D],
    side: str = "start",
    window: int = 5,
    min_magnitude: float = 1e-3,
) -> Optional[Vector2D]:
    """Estimate a smoothed heading vector near the start or end of a track.

    Uses the displacement between two points up to ``window`` steps apart to
    suppress single-frame bounding box jitter from the detector/tracker.
    """
    n = len(points)
    if n < 2:
        return None

    # Cap window to half the track so start and end headings stay distinct on short tracks.
    max_segment = max(1, (n - 1) // 2)
    k = max(1, min(window, max_segment))
    if side == "start":
        p0, p1 = points[0], points[k]
    elif side == "end":
        p0, p1 = points[n - 1 - k], points[n - 1]
    else:
        raise ValueError(f"Unsupported side '{side}'. Expected 'start' or 'end'.")

    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if math.hypot(dx, dy) < min_magnitude:
        return None
    return (dx, dy)


def signed_turn_angle_deg(entry_vec: Vector2D, exit_vec: Vector2D) -> Optional[float]:
    """Compute signed turn angle in degrees in image coordinates (+x right, +y down).

    In OpenCV image coordinates (origin at top-left, +y pointing downward):
    - ~0 deg   -> straight
    - > 0 deg  -> right turn (clockwise from driver's perspective)
    - < 0 deg  -> left turn (counter-clockwise from driver's perspective)
    """
    n1 = vector_norm(entry_vec)
    n2 = vector_norm(exit_vec)
    if n1 < 1e-6 or n2 < 1e-6:
        return None

    dot = entry_vec[0] * exit_vec[0] + entry_vec[1] * exit_vec[1]
    cross = entry_vec[0] * exit_vec[1] - entry_vec[1] * exit_vec[0]
    return math.degrees(math.atan2(cross, dot))


def vector_angle_diff_deg(v1: Vector2D, v2: Vector2D) -> Optional[float]:
    """Unsigned angle difference in degrees [0, 180] between two 2D vectors."""
    n1 = vector_norm(v1)
    n2 = vector_norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None

    cos_theta = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def classify_turn_from_angle(
    turn_angle_deg: Optional[float],
    straight_threshold_deg: float = 30.0,
) -> str:
    """Classify a movement as 'left', 'right', 'straight', or 'unknown' from angle."""
    if turn_angle_deg is None:
        return "unknown"
    if abs(turn_angle_deg) <= straight_threshold_deg:
        return "straight"
    return "right" if turn_angle_deg > 0 else "left"
