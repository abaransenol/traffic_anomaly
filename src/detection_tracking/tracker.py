"""Vehicle detection and tracking pipeline using YOLO11n and ByteTrack."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd
import yaml
from ultralytics import YOLO

from .schemas import COCO_VEHICLE_CLASSES, TRACK_COLUMNS


@dataclass
class TrackingConfig:
    """Configuration for YOLO11n + ByteTrack vehicle tracking."""

    model_weights: str = "yolo11n.pt"
    tracker_config: str = "bytetrack.yaml"
    vehicle_class_ids: list[int] = field(default_factory=lambda: [2, 3, 5, 7])
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: Optional[str] = None
    min_track_length: int = 1
    save_annotated_video: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrackingConfig":
        """Load tracking configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class TrackingResult:
    """Container for tracking outputs and runtime performance metrics."""

    tracks_df: pd.DataFrame
    processing_fps: float
    total_frames: int
    video_fps: float
    width: int = 0
    height: int = 0
    raw_track_count: int = 0
    output_video_path: Optional[Path] = None

    def to_metadata_dict(self, video_path: str | Path) -> dict:
        """Build a JSON-serializable metadata summary for downstream modules."""
        vpath = Path(video_path)
        filtered_tracks = (
            int(self.tracks_df["track_id"].nunique()) if not self.tracks_df.empty else 0
        )
        duration_sec = self.total_frames / self.video_fps if self.video_fps > 0 else 0.0
        return {
            "video_name": vpath.name,
            "video_path": str(vpath),
            "width": int(self.width),
            "height": int(self.height),
            "video_fps": round(float(self.video_fps), 3),
            "total_frames": int(self.total_frames),
            "duration_sec": round(float(duration_sec), 3),
            "processing_fps": round(float(self.processing_fps), 2),
            "detections": int(len(self.tracks_df)),
            "raw_tracks": int(self.raw_track_count),
            "filtered_tracks": filtered_tracks,
        }


def filter_short_tracks(tracks_df: pd.DataFrame, min_track_length: int) -> pd.DataFrame:
    """Drop tracks that appear in fewer than min_track_length frames."""
    if tracks_df.empty or min_track_length <= 1:
        return tracks_df

    track_counts = tracks_df.groupby("track_id")["frame_id"].transform("count")
    return tracks_df[track_counts >= min_track_length].reset_index(drop=True)


class VehicleTracker:
    """Runs YOLO11n detection and ByteTrack multi-object tracking on traffic videos."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.model = YOLO(config.model_weights)

    def _resolve_tracker_config(self) -> str:
        tracker_path = Path(self.config.tracker_config)
        if tracker_path.exists():
            return str(tracker_path.resolve())
        return self.config.tracker_config

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
    ) -> TrackingResult:
        """Process a video file and return vehicle tracks and processing FPS."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        # Reset Ultralytics predictor/tracker state so each video starts cleanly
        self.model.predictor = None
        tracker_cfg = self._resolve_tracker_config()

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer: Optional[cv2.VideoWriter] = None
        resolved_out_video: Optional[Path] = None
        if self.config.save_annotated_video or output_video_path is not None:
            resolved_out_video = (
                Path(output_video_path)
                if output_video_path is not None
                else Path("outputs/videos") / f"{video_path.stem}_tracked.mp4"
            )
            resolved_out_video.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(resolved_out_video), fourcc, video_fps, (width, height))

        records: list[dict] = []
        frame_id = 0
        start_time = time.perf_counter()

        try:
            while True:
                if max_frames is not None and frame_id >= max_frames:
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker=tracker_cfg,
                    classes=self.config.vehicle_class_ids,
                    conf=self.config.conf_threshold,
                    iou=self.config.iou_threshold,
                    imgsz=self.config.imgsz,
                    device=self.config.device,
                    verbose=False,
                )

                result = results[0]
                timestamp_sec = frame_id / video_fps

                if result.boxes is not None and result.boxes.id is not None:
                    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.int().cpu().tolist()
                    class_ids = result.boxes.cls.int().cpu().tolist()
                    confs = result.boxes.conf.cpu().tolist()

                    for box, track_id, cls_id, conf in zip(boxes_xyxy, track_ids, class_ids, confs):
                        x1, y1, x2, y2 = (float(v) for v in box)
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        bx = cx
                        by = y2  # Bottom-center aligns better with road lane polygons

                        records.append(
                            {
                                "frame_id": frame_id,
                                "timestamp_sec": round(timestamp_sec, 4),
                                "track_id": int(track_id),
                                "class_id": int(cls_id),
                                "class_name": COCO_VEHICLE_CLASSES.get(int(cls_id), str(cls_id)),
                                "confidence": round(float(conf), 4),
                                "x1": round(x1, 2),
                                "y1": round(y1, 2),
                                "x2": round(x2, 2),
                                "y2": round(y2, 2),
                                "cx": round(cx, 2),
                                "cy": round(cy, 2),
                                "bx": round(bx, 2),
                                "by": round(by, 2),
                            }
                        )

                if writer is not None:
                    annotated = result.plot()
                    writer.write(annotated)

                frame_id += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        processing_fps = frame_id / elapsed
        raw_df = pd.DataFrame.from_records(records, columns=TRACK_COLUMNS)
        raw_track_count = int(raw_df["track_id"].nunique()) if not raw_df.empty else 0
        tracks_df = filter_short_tracks(raw_df, self.config.min_track_length)

        return TrackingResult(
            tracks_df=tracks_df,
            processing_fps=processing_fps,
            total_frames=frame_id,
            video_fps=video_fps,
            width=width,
            height=height,
            raw_track_count=raw_track_count,
            output_video_path=resolved_out_video,
        )
