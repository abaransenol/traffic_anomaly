"""Shared data contract and constants for the detection and tracking pipeline."""

COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

TRACK_COLUMNS: list[str] = [
    "frame_id",
    "timestamp_sec",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "bx",
    "by",
]
