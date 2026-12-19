"""OpenCV overlay rendering helpers for verifying camera polygons and movements."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from .config import CameraSpatialConfig, PolygonRegion

COLOR_ROI = (255, 255, 0)       # Cyan
COLOR_ENTRY = (0, 200, 0)       # Green
COLOR_EXIT = (255, 128, 0)      # Blue-orange (BGR)
COLOR_LANE = (200, 200, 200)    # Light gray
COLOR_NORMAL = (0, 255, 0)      # Green
COLOR_UNUSUAL = (0, 0, 255)     # Red


def _draw_region(
    canvas: np.ndarray,
    region: PolygonRegion,
    color: tuple[int, int, int],
    alpha: float = 0.18,
) -> None:
    pts = np.asarray(region.points, dtype=np.int32).reshape((-1, 1, 2))
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
    cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

    cx = int(np.mean(pts[:, 0, 0]))
    cy = int(np.mean(pts[:, 0, 1]))
    cv2.putText(
        canvas,
        region.id,
        (cx - 20, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )

    if region.expected_direction is not None:
        dx, dy = region.expected_direction
        norm = float(np.hypot(dx, dy))
        if norm > 1e-6:
            arrow_len = 40.0
            end_x = int(cx + (dx / norm) * arrow_len)
            end_y = int(cy + (dy / norm) * arrow_len)
            cv2.arrowedLine(canvas, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)


def draw_spatial_zones(frame: np.ndarray, config: CameraSpatialConfig) -> np.ndarray:
    """Draw ROI, lane, entry, and exit polygons onto a copy of ``frame``."""
    canvas = frame.copy()

    if config.roi_polygon is not None and len(config.roi_polygon) >= 3:
        roi_pts = np.asarray(config.roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [roi_pts], isClosed=True, color=COLOR_ROI, thickness=2)

    for region in config.lane_regions:
        _draw_region(canvas, region, COLOR_LANE, alpha=0.10)
    for region in config.entry_zones:
        _draw_region(canvas, region, COLOR_ENTRY, alpha=0.20)
    for region in config.exit_zones:
        _draw_region(canvas, region, COLOR_EXIT, alpha=0.20)

    return canvas


def render_annotated_video(
    video_path: str | Path,
    annotated_tracks_df: pd.DataFrame,
    config: CameraSpatialConfig,
    output_video_path: str | Path,
    max_frames: Optional[int] = None,
) -> Path:
    """Render a debug video showing polygons, track IDs, movements, and unusual alerts."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frames_by_id = {
        int(fid): grp for fid, grp in annotated_tracks_df.groupby("frame_id", sort=False)
    }

    frame_id = 0
    try:
        while True:
            if max_frames is not None and frame_id >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            canvas = draw_spatial_zones(frame, config)
            frame_rows = frames_by_id.get(frame_id)
            if frame_rows is not None:
                for row in frame_rows.itertuples(index=False):
                    is_unusual = bool(getattr(row, "is_unusual", False))
                    color = COLOR_UNUSUAL if is_unusual else COLOR_NORMAL
                    if all(hasattr(row, col) for col in ("x1", "y1", "x2", "y2")):
                        cv2.rectangle(
                            canvas,
                            (int(row.x1), int(row.y1)),
                            (int(row.x2), int(row.y2)),
                            color,
                            2,
                        )
                    mov_label = getattr(row, "movement_type", "unknown")
                    label = f"ID:{row.track_id} {mov_label}"
                    if is_unusual:
                        label += " [!]"
                    tx = int(getattr(row, "x1", getattr(row, "cx", 0)))
                    ty = max(18, int(getattr(row, "y1", getattr(row, "cy", 20))) - 6)
                    cv2.putText(
                        canvas,
                        label,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                    if hasattr(row, "bx") and hasattr(row, "by"):
                        cv2.circle(canvas, (int(row.bx), int(row.by)), 4, color, -1)

            writer.write(canvas)
            frame_id += 1
    finally:
        cap.release()
        writer.release()

    return output_path
