"""Camera-specific spatial region and movement rule configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from .geometry import Point2D, Vector2D
from .schemas import MOVEMENT_CLASSES


@dataclass
class PolygonRegion:
    """Named polygonal region for a fixed camera view."""

    id: str
    role: str  # "entry", "exit", "lane", or "roi"
    points: list[Point2D]
    lane_id: Optional[str] = None
    approach: Optional[str] = None
    expected_direction: Optional[Vector2D] = None

    @property
    def effective_lane_id(self) -> str:
        """Return lane_id when explicitly set, otherwise fall back to region id."""
        return self.lane_id or self.id

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_role: str) -> "PolygonRegion":
        raw_points = data.get("points", [])
        points: list[Point2D] = [(float(p[0]), float(p[1])) for p in raw_points]
        raw_dir = data.get("expected_direction")
        expected_dir: Optional[Vector2D] = (
            (float(raw_dir[0]), float(raw_dir[1])) if raw_dir is not None else None
        )
        return cls(
            id=str(data["id"]),
            role=str(data.get("role", default_role)),
            points=points,
            lane_id=str(data["lane_id"]) if data.get("lane_id") is not None else None,
            approach=str(data["approach"]) if data.get("approach") is not None else None,
            expected_direction=expected_dir,
        )


@dataclass
class AllowedMovement:
    """Camera-specific lane-to-lane movement definition."""

    id: str
    entry_lane: str
    exit_lane: str
    movement_type: str  # "left", "right", or "straight"
    allowed: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AllowedMovement":
        movement_type = str(data["movement_type"]).lower()
        return cls(
            id=str(data["id"]),
            entry_lane=str(data["entry_lane"]),
            exit_lane=str(data["exit_lane"]),
            movement_type=movement_type,
            allowed=bool(data.get("allowed", True)),
        )


@dataclass
class SpatialRulesConfig:
    """Thresholds and toggles controlling movement classification and unusual alerts."""

    min_track_points: int = 5
    min_displacement_px: float = 30.0
    min_zone_hits: int = 2
    heading_window: int = 5
    use_bottom_center: bool = True
    straight_angle_threshold_deg: float = 30.0
    wrong_way_angle_threshold_deg: float = 120.0
    min_heading_points_for_wrong_way: int = 4
    flag_disallowed_movements: bool = True
    flag_u_turn: bool = True
    flag_wrong_way: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpatialRulesConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CameraSpatialConfig:
    """Complete geometric configuration for a single fixed CCTV camera."""

    camera_id: str
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    roi_polygon: Optional[list[Point2D]] = None
    entry_zones: list[PolygonRegion] = field(default_factory=list)
    exit_zones: list[PolygonRegion] = field(default_factory=list)
    lane_regions: list[PolygonRegion] = field(default_factory=list)
    allowed_movements: list[AllowedMovement] = field(default_factory=list)
    rules: SpatialRulesConfig = field(default_factory=SpatialRulesConfig)

    def validate(self) -> None:
        """Validate polygon counts, unique region IDs, and movement labels."""
        if self.roi_polygon is not None and len(self.roi_polygon) < 3:
            raise ValueError("roi_polygon must have at least 3 points.")

        seen_ids: dict[str, str] = {}
        for group_name, regions in (
            ("entry_zones", self.entry_zones),
            ("exit_zones", self.exit_zones),
            ("lane_regions", self.lane_regions),
        ):
            for region in regions:
                if len(region.points) < 3:
                    raise ValueError(
                        f"Region '{region.id}' in {group_name} must have at least 3 points."
                    )
                if region.expected_direction is not None:
                    dx, dy = region.expected_direction
                    if dx == 0.0 and dy == 0.0:
                        raise ValueError(
                            f"Region '{region.id}' expected_direction cannot be [0, 0]."
                        )
                key = f"{group_name}:{region.id}"
                if key in seen_ids:
                    raise ValueError(f"Duplicate region id '{region.id}' in {group_name}.")
                seen_ids[key] = group_name

        valid_types = set(MOVEMENT_CLASSES) - {"unknown"}
        for mov in self.allowed_movements:
            if mov.movement_type not in valid_types:
                raise ValueError(
                    f"Movement '{mov.id}' has invalid movement_type '{mov.movement_type}'. "
                    f"Expected one of {sorted(valid_types)}."
                )

    def lookup_movement(
        self, entry_lane: Optional[str], exit_lane: Optional[str]
    ) -> Optional[AllowedMovement]:
        """Find configured movement definition matching (entry_lane, exit_lane)."""
        if not entry_lane or not exit_lane:
            return None
        for mov in self.allowed_movements:
            if mov.entry_lane == entry_lane and mov.exit_lane == exit_lane:
                return mov
        return None

    def get_region_approach(self, zone_id: Optional[str]) -> Optional[str]:
        """Return the approach label for a given entry or exit zone ID, if configured."""
        if not zone_id:
            return None
        for region in (*self.entry_zones, *self.exit_zones, *self.lane_regions):
            if region.id == zone_id:
                return region.approach
        return None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraSpatialConfig":
        """Load and validate a camera spatial configuration from YAML."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        raw_roi = raw.get("roi_polygon")
        roi_polygon = (
            [(float(p[0]), float(p[1])) for p in raw_roi] if raw_roi is not None else None
        )

        config = cls(
            camera_id=str(raw.get("camera_id", Path(path).stem)),
            frame_width=int(raw["frame_width"]) if raw.get("frame_width") is not None else None,
            frame_height=int(raw["frame_height"]) if raw.get("frame_height") is not None else None,
            roi_polygon=roi_polygon,
            entry_zones=[
                PolygonRegion.from_dict(r, default_role="entry")
                for r in raw.get("entry_zones", [])
            ],
            exit_zones=[
                PolygonRegion.from_dict(r, default_role="exit")
                for r in raw.get("exit_zones", [])
            ],
            lane_regions=[
                PolygonRegion.from_dict(r, default_role="lane")
                for r in raw.get("lane_regions", [])
            ],
            allowed_movements=[
                AllowedMovement.from_dict(m) for m in raw.get("allowed_movements", [])
            ],
            rules=SpatialRulesConfig.from_dict(raw.get("rules", {}) or {}),
        )
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a YAML-friendly dict."""
        def _serialize_region(region: PolygonRegion) -> dict[str, Any]:
            item: dict[str, Any] = {
                "id": region.id,
                "role": region.role,
                "points": [[round(x, 1), round(y, 1)] for x, y in region.points],
            }
            if region.lane_id is not None:
                item["lane_id"] = region.lane_id
            if region.approach is not None:
                item["approach"] = region.approach
            if region.expected_direction is not None:
                item["expected_direction"] = [
                    round(region.expected_direction[0], 3),
                    round(region.expected_direction[1], 3),
                ]
            return item

        data: dict[str, Any] = {
            "camera_id": self.camera_id,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "roi_polygon": (
                [[round(x, 1), round(y, 1)] for x, y in self.roi_polygon]
                if self.roi_polygon is not None
                else None
            ),
            "entry_zones": [_serialize_region(r) for r in self.entry_zones],
            "exit_zones": [_serialize_region(r) for r in self.exit_zones],
            "lane_regions": [_serialize_region(r) for r in self.lane_regions],
            "allowed_movements": [asdict(m) for m in self.allowed_movements],
            "rules": asdict(self.rules),
        }
        return data

    def to_yaml(self, path: str | Path) -> None:
        """Write configuration to a YAML file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
