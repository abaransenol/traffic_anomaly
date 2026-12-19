"""Detection and tracking module exports."""

from .schemas import COCO_VEHICLE_CLASSES, TRACK_COLUMNS
from .tracker import TrackingConfig, TrackingResult, VehicleTracker

__all__ = [
    "COCO_VEHICLE_CLASSES",
    "TRACK_COLUMNS",
    "TrackingConfig",
    "TrackingResult",
    "VehicleTracker",
]
