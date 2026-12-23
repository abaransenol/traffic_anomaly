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
TRACK1_EVAL_PATH = PROJECT_ROOT / "outputs" / "track1_evaluation.json"
TRACK4_EVAL_PATH = PROJECT_ROOT / "outputs" / "track4_eval.json"
TRACK4_VIDEOS_DIR = (
    PROJECT_ROOT
    / "data"
    / "track4"
    / "AICity21-Track4-Anomaly-Detection"
    / "AIC21-Track4-Anomaly-Detection"
    / "aic21-track4-train-data"
)

st.set_page_config(
    page_title="Intersection Traffic & Anomaly Monitor",
    page_icon="🚦",
    layout="wide",
)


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


def _discover_stems() -> tuple[list[str], list[str]]:
    """Return sorted (track1_stems, track4_stems) across movement and anomaly outputs."""
    t1: set[str] = set()
    t4: set[str] = set()

    if MOVEMENTS_DIR.exists():
        for p in MOVEMENTS_DIR.glob("*_summary.json"):
            stem = p.name.replace("_summary.json", "")
            if stem == "cam_5_1min":
                continue
            t1.add(stem)

    if ANOMALIES_DIR.exists():
        for p in ANOMALIES_DIR.glob("*_anomaly_summary.json"):
            stem = p.name.replace("_anomaly_summary.json", "")
            if stem.isdigit():
                t4.add(stem)
            else:
                t1.add(stem)

    return sorted(t1), sorted(t4, key=lambda s: int(s))


def _find_video(stem: str, dataset_mode: str) -> Optional[Path]:
    if dataset_mode == "Track 4" and TRACK4_VIDEOS_DIR.exists():
        t4_vid = TRACK4_VIDEOS_DIR / f"{stem}.mp4"
        if t4_vid.exists():
            return t4_vid

    if VIDEOS_DIR.exists():
        for candidate in (
            VIDEOS_DIR / f"{stem}_spatial.mp4",
            VIDEOS_DIR / f"{stem}_tracked.mp4",
            VIDEOS_DIR / f"{stem}.mp4",
        ):
            if candidate.exists():
                return candidate
    return None


def _find_tool(name: str) -> str | None:
    """Finds ffmpeg/ffprobe in PATH or WinGet installation directory."""
    exe = shutil.which(name)
    if exe:
        return exe
    local_app_data = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet"
    if local_app_data.exists():
        matches = list(local_app_data.rglob(f"{name}.exe"))
        if matches:
            return str(matches[0])
    return None


def _is_valid_h264_mp4(path: Path) -> bool:
    """Return True if path is a valid, playable H.264 yuv420p video."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    ffprobe = _find_tool("ffprobe")
    if not ffprobe:
        return True
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return False
        info = proc.stdout.strip().lower()
        return info.startswith("h264") and "yuv420p" in info
    except Exception:
        return False


def ensure_browser_playable_video(video_path: str | Path) -> str:
    """Return a browser-playable H.264 MP4, transcoding atomically only when needed."""
    src = Path(video_path)
    if not src.exists():
        return str(src)

    # Fast path: source is already valid browser-compatible H.264 yuv420p
    if _is_valid_h264_mp4(src):
        return str(src)

    h264_path = src.with_name(f"{src.stem}_h264.mp4")
    if (
        h264_path.exists()
        and h264_path.stat().st_mtime >= src.stat().st_mtime
        and _is_valid_h264_mp4(h264_path)
    ):
        return str(h264_path)

    ffmpeg = _find_tool("ffmpeg")
    if not ffmpeg:
        return str(src)

    tmp_path = src.with_name(f"{src.stem}_h264.tmp.mp4")
    with st.spinner("Video tarayıcı için optimize ediliyor (sadece ilk seferde)..."):
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(src),
                    "-vcodec",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "28",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=180,
            )
            tmp_path.replace(h264_path)
            return str(h264_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return str(src)


def _render_evaluation_tab() -> None:
    st.subheader("Quantitative Evaluation vs. Proposal Baselines")
    t1_eval = _load_json(TRACK1_EVAL_PATH)
    t4_eval = _load_json(TRACK4_EVAL_PATH)

    col_t1, col_t4 = st.columns(2)
    with col_t1:
        st.markdown("### AI City 2021 — Track 1 (Movement & Counting)")
        if t1_eval:
            fps = t1_eval.get("fps", {})
            mc = t1_eval.get("movement_classification", {})
            cnt = t1_eval.get("counting", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean FPS", f"{fps.get('mean_processing_fps', 0):.2f}")
            c2.metric("Movement Macro-F1", f"{mc.get('macro_f1', 0):.4f}")
            c3.metric("Counting nwRMSE", f"{cnt.get('effectiveness_nwrmse', 0):.4f}")
            st.caption(
                f"Evaluated on {fps.get('num_videos', 0)} clips (FPS), "
                f"{mc.get('total_annotated', 0)} manually annotated tracks (Accuracy: {mc.get('accuracy', 0):.4f}), "
                f"and {cnt.get('num_video_movements', 0)} GT movement series (cam_5 1-min sample). "
                "Reference baseline: Kocur & Ftacnik (CVPRW 2021) effectiveness = 0.8882."
            )
            if mc.get("per_class"):
                st.dataframe(pd.DataFrame(mc["per_class"]).T, width="stretch")
        else:
            st.info("Run `scripts/evaluate_track1.py` to generate `outputs/track1_evaluation.json`.")

    with col_t4:
        st.markdown("### AI City 2021 — Track 4 (Traffic Anomaly Detection)")
        if t4_eval:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{t4_eval.get('precision', 0):.4f}")
            c2.metric("Recall", f"{t4_eval.get('recall', 0):.4f}")
            c3.metric("F1 Score", f"{t4_eval.get('f1', 0):.4f}")
            c4.metric("S4 Score", f"{t4_eval.get('s4_score', 0):.4f}")
            st.caption(
                f"N={t4_eval.get('num_videos', 0)} videos | "
                f"TP={t4_eval.get('tp', 0)}, FP={t4_eval.get('fp', 0)}, "
                f"FN={t4_eval.get('fn', 0)}, TN={t4_eval.get('tn', 0)} | "
                f"Onset RMSE: {t4_eval.get('rmse_sec', 0):.2f} s. "
                "Reference baseline: Doshi & Yilmaz (CVPRW 2021) F1 = 0.9157, RMSE = 8.40 s."
            )
            details = t4_eval.get("details", [])
            flagged = [d for d in details if d.get("gt_has_anomaly") or d.get("pred_has_anomaly")]
            if flagged:
                st.dataframe(pd.DataFrame(flagged), width="stretch", height=240)
        else:
            st.info("Run `scripts/evaluate_track4.py` to generate `outputs/track4_eval.json`.")


def main() -> None:
    st.title("Intersection Traffic & Anomaly Monitoring System")
    st.caption("YOLO11n + ByteTrack + Spatial Movement Analysis + Temporal Anomaly Alerts")

    t1_stems, t4_stems = _discover_stems()

    with st.sidebar:
        st.header("Dataset & Video Selection")
        dataset_mode = st.radio(
            "Dataset",
            options=["Track 1", "Track 4"],
            index=0 if t1_stems else 1,
            horizontal=True,
        )

        if dataset_mode == "Track 1":
            stems = t1_stems
        else:
            only_flagged = st.checkbox("Show flagged anomaly videos only", value=True)
            if only_flagged:
                stems = [
                    s
                    for s in t4_stems
                    if (_load_json(ANOMALIES_DIR / f"{s}_anomaly_summary.json") or {}).get(
                        "total_alerts", 0
                    )
                    > 0
                ]
            else:
                stems = t4_stems

        if stems:
            selected_stem = st.selectbox("Processed videos", options=stems)
        else:
            st.info("No outputs found for this selection yet.")
            selected_stem = st.text_input("Video stem", value="cam_1")

        st.divider()
        st.markdown("**Expected output paths**")
        st.code(
            f"outputs/movements/{selected_stem}_summary.json\n"
            f"outputs/movements/{selected_stem}_counts.csv\n"
            f"outputs/anomalies/{selected_stem}_alerts.csv\n"
            f"outputs/anomalies/{selected_stem}_anomaly_summary.json",
            language="text",
        )

    tab_monitor, tab_eval = st.tabs(["Video & Alerts Monitor", "Evaluation Benchmarks"])

    with tab_monitor:
        mov_summary = _load_json(MOVEMENTS_DIR / f"{selected_stem}_summary.json")
        counts_df = _load_csv(MOVEMENTS_DIR / f"{selected_stem}_counts.csv")
        anom_summary = _load_json(ANOMALIES_DIR / f"{selected_stem}_anomaly_summary.json")
        alerts_df = _load_csv(ANOMALIES_DIR / f"{selected_stem}_alerts.csv")
        video_path = _find_video(selected_stem, dataset_mode)

        st.subheader(f"Overview — {selected_stem} ({dataset_mode})")
        col1, col2, col3, col4, col5 = st.columns(5)

        total_tracks = mov_summary.get("total_tracks", 0) if mov_summary else 0
        mov_counts = mov_summary.get("movement_counts", {}) if mov_summary else {}
        total_alerts = anom_summary.get("total_alerts", 0) if anom_summary else 0
        by_type = anom_summary.get("by_type", {}) if anom_summary else {}

        if dataset_mode == "Track 1":
            col1.metric("Total Vehicles", total_tracks)
            col2.metric("Straight", mov_counts.get("straight", 0))
            col3.metric(
                "Left / Right", f"{mov_counts.get('left', 0)} / {mov_counts.get('right', 0)}"
            )
            col4.metric("Unusual Trajectories", by_type.get("unusual_trajectory", 0))
            col5.metric(
                "Crashes / Stalled",
                f"{by_type.get('crash', 0)} / {by_type.get('stalled_vehicle', 0)}",
            )
        else:
            first_t = anom_summary.get("first_anomaly_time_sec") if anom_summary else None
            col1.metric("Anomaly Detected", "Yes" if total_alerts > 0 else "No")
            col2.metric("Total Alerts", total_alerts)
            col3.metric("Stalled Vehicles", by_type.get("stalled_vehicle", 0))
            col4.metric("Crash Events", by_type.get("crash", 0))
            col5.metric("First Onset", f"{first_t:.1f} s" if first_t is not None else "—")

        st.divider()

        left_col, right_col = st.columns([1.3, 1])

        with left_col:
            st.subheader("Processed Video")
            if video_path is not None:
                playable_video = (
                    str(video_path)
                    if dataset_mode == "Track 4"
                    else ensure_browser_playable_video(video_path)
                )
                st.video(playable_video)
                st.caption(f"Source: `{video_path.relative_to(PROJECT_ROOT)}`")
            else:
                st.warning(
                    "No video file found for this selection. "
                    "Run tracking or spatial analysis with `--save-video`."
                )

        with right_col:
            if dataset_mode == "Track 1":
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
            else:
                st.subheader("Anomaly Summary")
                if anom_summary is not None:
                    st.json(anom_summary)
                else:
                    st.info("No anomaly summary available.")

        st.divider()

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
            if by_type.get("unusual_trajectory", 0) > 0:
                st.info(
                    f"Unusual trajectory flagged ({by_type['unusual_trajectory']} event(s))."
                )
        else:
            st.success("No anomaly alerts found for this video.")

    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
