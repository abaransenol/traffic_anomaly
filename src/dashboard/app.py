"""Streamlit dashboard for Intersection Traffic & Anomaly Monitoring System."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOVEMENTS_DIR = PROJECT_ROOT / "outputs" / "movements"
ANOMALIES_DIR = PROJECT_ROOT / "outputs" / "anomalies"
VIDEOS_DIR = PROJECT_ROOT / "outputs" / "videos"

st.set_page_config(
    page_title="Intersection Traffic & Anomaly Monitor",
    page_icon="🚦",
    layout="wide",
)


def _discover_stems() -> list[str]:
    """Find available processed video stems across movements and anomalies outputs."""
    stems: set[str] = set()
    if MOVEMENTS_DIR.exists():
        for p in MOVEMENTS_DIR.glob("*_summary.json"):
            stems.add(p.name.replace("_summary.json", ""))
    if ANOMALIES_DIR.exists():
        for p in ANOMALIES_DIR.glob("*_anomaly_summary.json"):
            stems.add(p.name.replace("_anomaly_summary.json", ""))
    return sorted(stems)


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _find_video(stem: str) -> Optional[Path]:
    if not VIDEOS_DIR.exists():
        return None
    for candidate in (
        VIDEOS_DIR / f"{stem}_spatial.mp4",
        VIDEOS_DIR / f"{stem}_tracked.mp4",
        VIDEOS_DIR / f"{stem}.mp4",
    ):
        if candidate.exists():
            return candidate
    return None


def _find_ffmpeg() -> str | None:
    """Finds ffmpeg in PATH or WinGet installation directory."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    local_app_data = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet"
    if local_app_data.exists():
        matches = list(local_app_data.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])
    return None


def ensure_browser_playable_video(video_path: str | Path) -> str:
    """Converts any video to a lightweight browser-friendly H.264 MP4 once."""
    src = Path(video_path)
    if not src.exists():
        return str(src)

    h264_path = src.with_name(f"{src.stem}_h264.mp4")
    if h264_path.exists() and h264_path.stat().st_mtime >= src.stat().st_mtime:
        return str(h264_path)

    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return str(src)

    with st.spinner("Video tarayıcı için optimize ediliyor (sadece ilk seferde)..."):
        try:
            subprocess.run(
                [
                    ffmpeg, "-y", "-i", str(src),
                    "-vcodec", "libx264", "-preset", "fast",
                    "-crf", "28",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(h264_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            return str(h264_path)
        except Exception:
            return str(src)


def main() -> None:
    st.title("Intersection Traffic & Anomaly Monitoring System")
    st.caption("YOLO11n + ByteTrack + Spatial Movement Analysis + Anomaly Alerts")

    stems = _discover_stems()
    with st.sidebar:
        st.header("Select Run / Video")
        if stems:
            selected_stem = st.selectbox("Processed videos", options=stems)
        else:
            st.info(
                "No outputs found under outputs/movements or outputs/anomalies yet. "
                "Enter a stem name below or run the pipeline scripts first."
            )
            selected_stem = st.text_input("Video stem", value="sample")

        st.divider()
        st.markdown("**Expected output paths**")
        st.code(
            f"outputs/movements/{selected_stem}_summary.json\n"
            f"outputs/movements/{selected_stem}_counts.csv\n"
            f"outputs/anomalies/{selected_stem}_alerts.csv\n"
            f"outputs/anomalies/{selected_stem}_anomaly_summary.json\n"
            f"outputs/videos/{selected_stem}_spatial.mp4",
            language="text",
        )

    mov_summary = _load_json(MOVEMENTS_DIR / f"{selected_stem}_summary.json")
    counts_df = _load_csv(MOVEMENTS_DIR / f"{selected_stem}_counts.csv")
    anom_summary = _load_json(ANOMALIES_DIR / f"{selected_stem}_anomaly_summary.json")
    alerts_df = _load_csv(ANOMALIES_DIR / f"{selected_stem}_alerts.csv")
    video_path = _find_video(selected_stem)

    # Top KPI cards
    st.subheader("Overview")
    col1, col2, col3, col4, col5 = st.columns(5)

    total_tracks = mov_summary.get("total_tracks", 0) if mov_summary else 0
    mov_counts = mov_summary.get("movement_counts", {}) if mov_summary else {}
    total_alerts = anom_summary.get("total_alerts", 0) if anom_summary else 0
    by_type = anom_summary.get("by_type", {}) if anom_summary else {}

    col1.metric("Total Vehicles", total_tracks)
    col2.metric("Straight", mov_counts.get("straight", 0))
    col3.metric("Left / Right", f"{mov_counts.get('left', 0)} / {mov_counts.get('right', 0)}")
    col4.metric("Total Alerts", total_alerts)
    col5.metric(
        "Crashes / Stalled",
        f"{by_type.get('crash', 0)} / {by_type.get('stalled_vehicle', 0)}",
    )

    st.divider()

    # Main content: Video playback & Movement counts
    left_col, right_col = st.columns([1.3, 1])

    with left_col:
        st.subheader("Processed Video")
        if video_path is not None:
            playable_video = ensure_browser_playable_video(video_path)
            st.video(playable_video)
            st.caption(f"Source: `{video_path.relative_to(PROJECT_ROOT)}`")
        else:
            st.warning(
                "No annotated video found for this selection. "
                "Run tracking or spatial analysis with `--save-video`."
            )

    with right_col:
        st.subheader("Movement Counts")
        if mov_summary is not None:
            chart_data = pd.DataFrame(
                {
                    "Movement": ["left", "right", "straight", "unknown"],
                    "Count": [
                        mov_counts.get("left", 0),
                        mov_counts.get("right", 0),
                        mov_counts.get("straight", 0),
                        mov_counts.get("unknown", 0),
                    ],
                }
            ).set_index("Movement")
            st.bar_chart(chart_data)

        if counts_df is not None and not counts_df.empty:
            st.dataframe(counts_df, width="stretch", height=220)
        else:
            st.info("No movement counts CSV available.")

    st.divider()

    # Anomaly alerts section
    st.subheader("Anomaly Alerts")
    if alerts_df is not None and not alerts_df.empty:
        alert_types = sorted(alerts_df["alert_type"].dropna().unique().tolist())
        chosen_types = st.multiselect(
            "Filter by alert type",
            options=alert_types,
            default=alert_types,
        )
        filtered = alerts_df[alerts_df["alert_type"].isin(chosen_types)]
        st.dataframe(filtered, width="stretch")

        if by_type.get("crash", 0) > 0:
            st.error(f"Crash alert detected ({by_type['crash']} event(s)).")
        if by_type.get("stalled_vehicle", 0) > 0:
            st.warning(f"Stalled vehicle detected ({by_type['stalled_vehicle']} event(s)).")
    else:
        st.success("No anomaly alerts found for this video.")


if __name__ == "__main__":
    main()