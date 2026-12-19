"""Interactive OpenCV tool to draw camera-specific ROI, entry, exit, and lane polygons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spatial_analysis import (
    CameraSpatialConfig,
    PolygonRegion,
    draw_spatial_zones,
)

ROLE_KEYS = {
    ord("1"): "entry",
    ord("2"): "exit",
    ord("3"): "lane",
    ord("4"): "roi",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively define camera-specific polygons on a video frame."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input traffic video file.")
    parser.add_argument("--camera-id", type=str, default=None, help="Camera ID (defaults to video stem).")
    parser.add_argument(
        "--output-yaml",
        type=Path,
        default=None,
        help="Destination YAML path (defaults to configs/cameras/<camera_id>.yaml).",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Video frame index to display for polygon annotation.",
    )
    return parser.parse_args()


def load_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    return frame


def main() -> None:
    args = parse_args()
    camera_id = args.camera_id or args.video.stem
    output_yaml = (
        args.output_yaml
        if args.output_yaml is not None
        else PROJECT_ROOT / "configs" / "cameras" / f"{camera_id}.yaml"
    )

    frame = load_frame(args.video, args.frame_index)
    height, width = frame.shape[:2]

    config = CameraSpatialConfig(
        camera_id=camera_id,
        frame_width=width,
        frame_height=height,
    )
    current_role = "entry"
    current_points: list[tuple[float, float]] = []
    counters = {"entry": 1, "exit": 1, "lane": 1}

    window_name = "Define Zones (1:entry 2:exit 3:lane 4:roi | Enter:close | u:undo | s:save | q:quit)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            current_points.append((float(x), float(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Controls:")
    print("  Left click : Add polygon vertex")
    print("  1/2/3/4    : Switch active role (1=entry, 2=exit, 3=lane, 4=roi)")
    print("  Enter / c  : Close and add current polygon (min 3 vertices)")
    print("  u          : Undo last vertex")
    print("  s          : Save camera YAML and exit")
    print("  q / Esc    : Quit without saving")

    try:
        while True:
            canvas = draw_spatial_zones(frame, config)
            if current_points:
                pts = np.asarray(current_points, dtype=np.int32)
                for px, py in pts:
                    cv2.circle(canvas, (int(px), int(py)), 5, (0, 255, 255), -1)
                if len(pts) >= 2:
                    cv2.polylines(canvas, [pts.reshape((-1, 1, 2))], False, (0, 255, 255), 2)

            status = f"role={current_role} | pts={len(current_points)}"
            cv2.putText(
                canvas,
                status,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(30) & 0xFF
            if key in ROLE_KEYS:
                current_role = ROLE_KEYS[key]
                print(f"Active role: {current_role}")
            elif key == ord("u") and current_points:
                current_points.pop()
            elif key in (13, ord("c")):  # Enter or 'c'
                if len(current_points) < 3:
                    print("Need at least 3 points to close a polygon.")
                    continue
                if current_role == "roi":
                    config.roi_polygon = list(current_points)
                    print("Updated roi_polygon.")
                else:
                    region_id = f"{current_role}_{counters[current_role]}"
                    counters[current_role] += 1
                    region = PolygonRegion(
                        id=region_id,
                        role=current_role,
                        points=list(current_points),
                        lane_id=region_id,
                    )
                    if current_role == "entry":
                        config.entry_zones.append(region)
                    elif current_role == "exit":
                        config.exit_zones.append(region)
                    else:
                        config.lane_regions.append(region)
                    print(f"Added {current_role} polygon '{region_id}'.")
                current_points.clear()
            elif key == ord("s"):
                config.to_yaml(output_yaml)
                print(f"Saved camera spatial config to: {output_yaml}")
                print("Remember to fill in allowed_movements and expected_direction vectors in the YAML.")
                break
            elif key in (ord("q"), 27):
                print("Exited without saving.")
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
