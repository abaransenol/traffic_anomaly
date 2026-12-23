"""Spatial region association, movement classification, and unusual-trajectory rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from .config import CameraSpatialConfig, PolygonRegion
from .geometry import (
    Point2D,
    classify_turn_from_angle,
    estimate_heading_vector,
    path_length,
    point_in_polygon,
    signed_turn_angle_deg,
    to_contour,
    vector_angle_diff_deg,
    vector_norm,
)
from .schemas import (
    COUNT_COLUMNS,
    MOVEMENT_COLUMNS,
    UNUSUAL_DISALLOWED_MOVEMENT,
    UNUSUAL_U_TURN,
    UNUSUAL_WRONG_WAY_ENTRY,
    UNUSUAL_WRONG_WAY_HEADING,
)

REQUIRED_TRACK_COLUMNS = {"frame_id", "timestamp_sec", "track_id"}


@dataclass
class MovementAnalysisResult:
    """Outputs of running spatial region and movement analysis on vehicle tracks."""

    camera_id: str
    movements_df: pd.DataFrame
    counts_df: pd.DataFrame
    annotated_tracks_df: pd.DataFrame
    summary: dict


def _find_matching_region(
    point: Point2D, regions: list[PolygonRegion]
) -> Optional[PolygonRegion]:
    """Return the first polygon region containing ``point``, or None."""
    for region in regions:
        if point_in_polygon(point, region.points):
            return region
    return None


def _find_matching_precomputed(
    pt: tuple[float, float],
    compiled: list[tuple[PolygonRegion, np.ndarray, tuple[float, float, float, float]]],
) -> Optional[PolygonRegion]:
    """Fast point-in-polygon check with AABB reject and precomputed OpenCV contours."""
    x, y = pt
    for region, contour, (min_x, min_y, max_x, max_y) in compiled:
        if x < min_x or x > max_x or y < min_y or y > max_y:
            continue
        if cv2.pointPolygonTest(contour, pt, False) >= 0:
            return region
    return None


def _compile_regions(
    regions: list[PolygonRegion],
) -> list[tuple[PolygonRegion, np.ndarray, tuple[float, float, float, float]]]:
    compiled = []
    for r in regions:
        contour = to_contour(r.points)
        xs = [p[0] for p in r.points]
        ys = [p[1] for p in r.points]
        compiled.append((r, contour, (min(xs), min(ys), max(xs), max(ys))))
    return compiled


def _first_persistent_hit(
    zone_ids: list[Optional[str]], min_hits: int
) -> tuple[Optional[str], Optional[int]]:
    """Return the first zone ID reaching ``min_hits`` total detections and its first index."""
    counts: dict[str, int] = defaultdict(int)
    first_idx: dict[str, int] = {}
    for idx, zone_id in enumerate(zone_ids):
        if zone_id is None or pd.isna(zone_id):
            continue
        zone_str = str(zone_id)
        if zone_str not in first_idx:
            first_idx[zone_str] = idx
        counts[zone_str] += 1
        if counts[zone_str] >= min_hits:
            return zone_str, first_idx[zone_str]
    return None, None


def _last_persistent_hit(
    zone_ids: list[Optional[str]],
    min_hits: int,
    start_after_idx: Optional[int] = None,
    exclude_zone: Optional[str] = None,
) -> tuple[Optional[str], Optional[int]]:
    """Return the last zone ID reaching ``min_hits`` detections (optionally after an index)."""
    counts: dict[str, int] = defaultdict(int)
    last_idx: dict[str, int] = {}
    start_idx = 0 if start_after_idx is None else start_after_idx
    for idx in range(start_idx, len(zone_ids)):
        zone_id = zone_ids[idx]
        if zone_id is None or pd.isna(zone_id):
            continue
        zone_str = str(zone_id)
        counts[zone_str] += 1
        last_idx[zone_str] = idx

    candidates = [
        (last_idx[z], z)
        for z, c in counts.items()
        if c >= min_hits and (exclude_zone is None or z != exclude_zone)
    ]
    if not candidates:
        return None, None
    best_idx, best_zone = max(candidates, key=lambda pair: pair[0])
    return best_zone, best_idx


class SpatialMovementAnalyzer:
    """Associates ByteTrack trajectories with camera zones and classifies movements."""

    def __init__(self, config: CameraSpatialConfig) -> None:
        config.validate()
        self.config = config
        self._entry_by_id = {r.id: r for r in config.entry_zones}
        self._exit_by_id = {r.id: r for r in config.exit_zones}
        self._lane_by_id = {r.id: r for r in config.lane_regions}
        self._roi_contour = (
            to_contour(config.roi_polygon) if config.roi_polygon is not None else None
        )
        self._compiled_lanes = _compile_regions(config.lane_regions)
        self._compiled_entries = _compile_regions(config.entry_zones)
        self._compiled_exits = _compile_regions(config.exit_zones)
        self._compiled_directed = [
            item
            for item in (*self._compiled_entries, *self._compiled_exits, *self._compiled_lanes)
            if item[0].expected_direction is not None
        ]

    def analyze_csv(self, tracks_csv: str | Path) -> MovementAnalysisResult:
        """Load a tracking CSV produced by run_tracking.py and analyze all tracks."""
        tracks_df = pd.read_csv(tracks_csv)
        return self.analyze_tracks(tracks_df)

    def analyze_tracks(self, tracks_df: pd.DataFrame) -> MovementAnalysisResult:
        """Run lane/zone association, movement classification, and unusual-trajectory rules."""
        missing = REQUIRED_TRACK_COLUMNS - set(tracks_df.columns)
        if missing:
            raise ValueError(f"tracks_df is missing required columns: {sorted(missing)}")

        rules = self.config.rules
        x_col, y_col = ("bx", "by") if rules.use_bottom_center else ("cx", "cy")
        if x_col not in tracks_df.columns or y_col not in tracks_df.columns:
            fallback_cols = ("cx", "cy") if (x_col, y_col) == ("bx", "by") else ("bx", "by")
            if fallback_cols[0] in tracks_df.columns and fallback_cols[1] in tracks_df.columns:
                x_col, y_col = fallback_cols
            else:
                raise ValueError(
                    f"tracks_df must contain coordinate columns ('{x_col}', '{y_col}')."
                )

        if tracks_df.empty:
            empty_movements = pd.DataFrame(columns=MOVEMENT_COLUMNS)
            empty_counts = pd.DataFrame(columns=COUNT_COLUMNS)
            empty_annotated = tracks_df.copy()
            for col in (
                "in_roi",
                "lane_id",
                "entry_zone",
                "exit_zone",
                "movement_type",
                "is_unusual",
                "unusual_reasons",
            ):
                empty_annotated[col] = []
            return MovementAnalysisResult(
                camera_id=self.config.camera_id,
                movements_df=empty_movements,
                counts_df=empty_counts,
                annotated_tracks_df=empty_annotated,
                summary=self._build_summary(empty_movements),
            )

        sorted_df = tracks_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)

        # Point-level polygon membership
        in_roi_col: list[bool] = []
        lane_id_col: list[Optional[str]] = []
        entry_zone_col: list[Optional[str]] = []
        exit_zone_col: list[Optional[str]] = []

        points_xs = sorted_df[x_col].to_numpy(dtype=float)
        points_ys = sorted_df[y_col].to_numpy(dtype=float)

        for x, y in zip(points_xs, points_ys):
            pt = (float(x), float(y))
            in_roi = (
                True
                if self._roi_contour is None
                else cv2.pointPolygonTest(self._roi_contour, pt, False) >= 0
            )
            in_roi_col.append(in_roi)

            lane_region = _find_matching_precomputed(pt, self._compiled_lanes)
            lane_id_col.append(lane_region.effective_lane_id if lane_region else None)

            entry_region = _find_matching_precomputed(pt, self._compiled_entries)
            entry_zone_col.append(entry_region.id if entry_region else None)

            exit_region = _find_matching_precomputed(pt, self._compiled_exits)
            exit_zone_col.append(exit_region.id if exit_region else None)

        annotated_df = sorted_df.copy()
        annotated_df["in_roi"] = in_roi_col
        annotated_df["lane_id"] = lane_id_col
        annotated_df["entry_zone"] = entry_zone_col
        annotated_df["exit_zone"] = exit_zone_col

        movement_records: list[dict] = []
        track_meta_map: dict[int, tuple[str, bool, str]] = {}

        for track_id, group in annotated_df.groupby("track_id", sort=True):
            record = self._analyze_single_track(int(track_id), group, x_col, y_col)
            movement_records.append(record)
            track_meta_map[int(track_id)] = (
                record["movement_type"],
                bool(record["is_unusual"]),
                record["unusual_reasons"],
            )

        movements_df = pd.DataFrame.from_records(movement_records, columns=MOVEMENT_COLUMNS)
        counts_df = self._aggregate_counts(movements_df)

        annotated_df["movement_type"] = annotated_df["track_id"].map(
            lambda tid: track_meta_map[int(tid)][0]
        )
        annotated_df["is_unusual"] = annotated_df["track_id"].map(
            lambda tid: track_meta_map[int(tid)][1]
        )
        annotated_df["unusual_reasons"] = annotated_df["track_id"].map(
            lambda tid: track_meta_map[int(tid)][2]
        )

        return MovementAnalysisResult(
            camera_id=self.config.camera_id,
            movements_df=movements_df,
            counts_df=counts_df,
            annotated_tracks_df=annotated_df,
            summary=self._build_summary(movements_df),
        )

    def _analyze_single_track(
        self,
        track_id: int,
        group: pd.DataFrame,
        x_col: str,
        y_col: str,
    ) -> dict:
        rules = self.config.rules
        points: list[Point2D] = [
            (float(x), float(y)) for x, y in zip(group[x_col], group[y_col])
        ]
        entry_zones_seq: list[Optional[str]] = group["entry_zone"].tolist()
        exit_zones_seq: list[Optional[str]] = group["exit_zone"].tolist()
        lane_ids_seq: list[Optional[str]] = group["lane_id"].tolist()

        # Use majority class across the track for robustness against occasional flicker
        if "class_id" in group.columns and not group["class_id"].isna().all():
            class_id = int(group["class_id"].mode().iloc[0])
        else:
            class_id = -1

        if "class_name" in group.columns and not group["class_name"].isna().all():
            class_name = str(group["class_name"].mode().iloc[0])
        else:
            class_name = str(class_id)

        avg_conf = (
            round(float(group["confidence"].mean()), 4)
            if "confidence" in group.columns and not group["confidence"].isna().all()
            else None
        )

        first_frame = int(group["frame_id"].iloc[0])
        last_frame = int(group["frame_id"].iloc[-1])
        entry_time = float(group["timestamp_sec"].iloc[0])
        exit_time = float(group["timestamp_sec"].iloc[-1])
        num_points = len(points)

        start_x, start_y = points[0]
        end_x, end_y = points[-1]
        displacement = float(np.hypot(end_x - start_x, end_y - start_y))
        total_path_len = path_length(points)

        # Zone association with hit debouncing
        entry_zone, entry_idx = _first_persistent_hit(entry_zones_seq, rules.min_zone_hits)
        exit_zone, exit_idx = _last_persistent_hit(
            exit_zones_seq,
            rules.min_zone_hits,
            start_after_idx=entry_idx,
        )

        # Detect wrong-way entry: track enters via an exit zone and moves into an entry zone
        first_exit_zone, first_exit_idx = _first_persistent_hit(
            exit_zones_seq, rules.min_zone_hits
        )
        wrong_way_entry = False
        if (
            rules.flag_wrong_way
            and first_exit_zone is not None
            and first_exit_idx is not None
            and entry_zone is not None
            and entry_idx is not None
            and first_exit_idx < entry_idx
            and exit_zone is None
        ):
            wrong_way_entry = True

        # Derive entry_lane / exit_lane from explicit zones first, else lane_regions
        if entry_zone is not None and entry_zone in self._entry_by_id:
            entry_lane = self._entry_by_id[entry_zone].effective_lane_id
        else:
            entry_lane, _ = _first_persistent_hit(lane_ids_seq, rules.min_zone_hits)

        if exit_zone is not None and exit_zone in self._exit_by_id:
            exit_lane = self._exit_by_id[exit_zone].effective_lane_id
        else:
            exit_lane, _ = _last_persistent_hit(
                lane_ids_seq,
                rules.min_zone_hits,
                start_after_idx=entry_idx,
                exclude_zone=entry_lane,
            )

        # Turn angle estimation from start/end heading vectors
        entry_vec = estimate_heading_vector(points, side="start", window=rules.heading_window)
        exit_vec = estimate_heading_vector(points, side="end", window=rules.heading_window)
        turn_angle = (
            signed_turn_angle_deg(entry_vec, exit_vec)
            if entry_vec is not None and exit_vec is not None
            else None
        )

        # Movement classification: configured mapping first, geometric angle fallback second
        configured_mov = self.config.lookup_movement(entry_lane, exit_lane)
        if configured_mov is not None:
            movement_type = configured_mov.movement_type
            movement_id = configured_mov.id
            classification_source = "config"
        elif num_points >= rules.min_track_points and displacement >= rules.min_displacement_px:
            movement_type = classify_turn_from_angle(
                turn_angle, straight_threshold_deg=rules.straight_angle_threshold_deg
            )
            movement_id = (
                f"{entry_lane}_to_{exit_lane}" if entry_lane and exit_lane else None
            )
            classification_source = "geometry"
        else:
            movement_type = "unknown"
            movement_id = None
            classification_source = "insufficient_track"

        # Unusual-trajectory rules
        reasons: list[str] = []

        if wrong_way_entry:
            reasons.append(UNUSUAL_WRONG_WAY_ENTRY)

        if entry_lane is not None and exit_lane is not None:
            is_u_turn = entry_lane == exit_lane
            if not is_u_turn and entry_zone is not None and exit_zone is not None:
                entry_approach = self.config.get_region_approach(entry_zone)
                exit_approach = self.config.get_region_approach(exit_zone)
                if entry_approach and exit_approach and entry_approach == exit_approach:
                    is_u_turn = True

            if configured_mov is not None:
                if not configured_mov.allowed and rules.flag_disallowed_movements:
                    reasons.append(UNUSUAL_DISALLOWED_MOVEMENT)
            else:
                if is_u_turn and rules.flag_u_turn:
                    reasons.append(UNUSUAL_U_TURN)
                if rules.flag_disallowed_movements and self.config.allowed_movements:
                    reasons.append(UNUSUAL_DISALLOWED_MOVEMENT)

        if rules.flag_wrong_way and self._has_wrong_way_heading(points):
            reasons.append(UNUSUAL_WRONG_WAY_HEADING)

        unique_reasons = list(dict.fromkeys(reasons))

        return {
            "track_id": track_id,
            "class_id": class_id,
            "class_name": class_name,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "entry_time_sec": round(entry_time, 4),
            "exit_time_sec": round(exit_time, 4),
            "duration_sec": round(max(0.0, exit_time - entry_time), 4),
            "num_points": num_points,
            "entry_lane": entry_lane,
            "exit_lane": exit_lane,
            "entry_zone": entry_zone,
            "exit_zone": exit_zone,
            "movement_type": movement_type,
            "movement_id": movement_id,
            "classification_source": classification_source,
            "is_unusual": bool(unique_reasons),
            "unusual_reasons": ";".join(unique_reasons),
            "start_x": round(start_x, 2),
            "start_y": round(start_y, 2),
            "end_x": round(end_x, 2),
            "end_y": round(end_y, 2),
            "displacement_px": round(displacement, 2),
            "path_length_px": round(total_path_len, 2),
            "turn_angle_deg": round(turn_angle, 2) if turn_angle is not None else None,
            "avg_confidence": avg_conf,
        }

    def _has_wrong_way_heading(self, points: list[Point2D]) -> bool:
        """Check whether a vehicle moves opposite to a region's expected_direction."""
        rules = self.config.rules
        min_pts = max(2, rules.min_heading_points_for_wrong_way)
        min_region_disp = max(15.0, rules.min_displacement_px * 0.4)

        if not self._compiled_directed:
            return False

        for region, contour, (min_x, min_y, max_x, max_y) in self._compiled_directed:
            inside_pts = [
                pt
                for pt in points
                if (min_x <= pt[0] <= max_x and min_y <= pt[1] <= max_y)
                and cv2.pointPolygonTest(contour, pt, False) >= 0
            ]
            if len(inside_pts) < min_pts:
                continue

            vec = (
                inside_pts[-1][0] - inside_pts[0][0],
                inside_pts[-1][1] - inside_pts[0][1],
            )
            if vector_norm(vec) < min_region_disp:
                continue

            angle_diff = vector_angle_diff_deg(vec, region.expected_direction)  # type: ignore[arg-type]
            if angle_diff is not None and angle_diff >= rules.wrong_way_angle_threshold_deg:
                return True

        return False

    @staticmethod
    def _aggregate_counts(movements_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate vehicle counts by movement and class."""
        if movements_df.empty:
            return pd.DataFrame(columns=COUNT_COLUMNS)

        grouped_input = movements_df.copy()
        for col in ("movement_id", "entry_lane", "exit_lane"):
            grouped_input[col] = grouped_input[col].fillna("unassigned")

        counts = (
            grouped_input.groupby(
                ["movement_id", "entry_lane", "exit_lane", "movement_type", "class_name"],
                dropna=False,
            )
            .size()
            .reset_index(name="count")
            .sort_values(["movement_type", "movement_id", "class_name"])
            .reset_index(drop=True)
        )
        return counts[COUNT_COLUMNS]

    def _build_summary(self, movements_df: pd.DataFrame) -> dict:
        """Produce a compact JSON-serializable summary for logging and dashboard cards."""
        if movements_df.empty:
            return {
                "camera_id": self.config.camera_id,
                "total_tracks": 0,
                "movement_counts": {"left": 0, "right": 0, "straight": 0, "unknown": 0},
                "unusual_count": 0,
                "unusual_by_reason": {},
            }

        mov_counts = movements_df["movement_type"].value_counts().to_dict()
        unusual_by_reason: dict[str, int] = defaultdict(int)
        for raw_reasons in movements_df.loc[movements_df["is_unusual"], "unusual_reasons"]:
            if not raw_reasons:
                continue
            for reason in str(raw_reasons).split(";"):
                if reason:
                    unusual_by_reason[reason] += 1

        return {
            "camera_id": self.config.camera_id,
            "total_tracks": int(len(movements_df)),
            "movement_counts": {
                k: int(mov_counts.get(k, 0))
                for k in ("left", "right", "straight", "unknown")
            },
            "unusual_count": int(movements_df["is_unusual"].sum()),
            "unusual_by_reason": dict(sorted(unusual_by_reason.items())),
        }
