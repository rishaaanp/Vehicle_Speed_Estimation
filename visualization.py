"""Stage F: Frame annotation, CSV export (Pandas), and speed graph plotting (Matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from speed_estimation import SpeedEstimate
from vehicle_tracking import TrackedVehicle

CSV_COLUMNS = [
    "Frame",
    "Timestamp",
    "Track_ID",
    "Vehicle_Class",
    "X_Metres",
    "Y_Metres",
    "Speed_MPS",
    "Speed_KMPH",
    "Detection_Confidence",
]


def get_track_color(track_id: int) -> TupleColor:
    """Return a deterministic high-contrast BGR color for a given tracking ID."""
    hue = int((track_id * 47) % 180)
    hsv = np.uint8([[[hue, 230, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


TupleColor = tuple[int, int, int]


def draw_calibrated_region(
    frame: np.ndarray,
    calibration_meta: Optional[Dict[str, Any]],
) -> None:
    """Draw the calibrated 4-point road lane polygon on the video frame."""
    if not calibration_meta or "image_points" not in calibration_meta:
        return
    pts = np.round(np.array(calibration_meta["image_points"], dtype=np.float32)).astype(
        np.int32
    )
    if pts.shape != (4, 2):
        return
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=3, lineType=cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    tracked_vehicles: Sequence[TrackedVehicle],
    speed_estimates: Sequence[SpeedEstimate],
    frame_number: int,
    total_frames: int,
    fps: float,
    calibration_meta: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render bounding boxes, bottom-centre points, speeds, and info HUD on frame."""
    annotated = frame.copy()
    draw_calibrated_region(annotated, calibration_meta)

    active_ids = set()
    for vehicle, estimate in zip(tracked_vehicles, speed_estimates):
        active_ids.add(vehicle.track_id)
        color = get_track_color(vehicle.track_id)

        x1, y1, x2, y2 = [int(round(v)) for v in vehicle.bbox_xyxy]
        cx, cy = [int(round(v)) for v in vehicle.bottom_center_px]

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        # Bottom-centre road contact point
        cv2.circle(annotated, (cx, cy), 8, color, -1)
        cv2.circle(annotated, (cx, cy), 10, (255, 255, 255), 2)

        cls_label = vehicle.class_name.upper()
        if estimate.is_valid and estimate.speed_kmph is not None:
            label = f"{cls_label} | ID: {vehicle.track_id} | SPEED: {estimate.speed_kmph:.1f} km/h"
        elif estimate.status == "warming_up":
            label = (
                f"{cls_label} | ID: {vehicle.track_id} | "
                f"WINDOW {estimate.window_fill}/{config.SMOOTHING_WINDOW}"
            )
        elif estimate.status == "outside_calibrated_region":
            label = f"{cls_label} | ID: {vehicle.track_id} | OUTSIDE ROI"
        else:
            label = f"{cls_label} | ID: {vehicle.track_id} | SPEED: N/A"

        # Draw label background above bounding box (clamped inside top of frame)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.85
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y = max(y1 - 12, text_h + 14)
        label_x = max(0, min(x1, annotated.shape[1] - text_w - 12))

        cv2.rectangle(
            annotated,
            (label_x, label_y - text_h - 8),
            (label_x + text_w + 10, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (label_x + 5, label_y - 2),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    # Top-left HUD information panel
    is_assumed = (
        calibration_meta.get("is_road_length_assumed", config.IS_ROAD_LENGTH_ASSUMED)
        if calibration_meta
        else config.IS_ROAD_LENGTH_ASSUMED
    )
    road_len = (
        calibration_meta.get("road_length_metres", config.ROAD_LENGTH_METRES)
        if calibration_meta
        else config.ROAD_LENGTH_METRES
    )

    hud_lines = [
        f"FPS: {fps:.2f} | Frame: {frame_number}/{total_frames}",
        f"Detected Vehicles: {len(tracked_vehicles)} | Active Tracks: {len(active_ids)}",
        f"Smoothing Window: {config.SMOOTHING_WINDOW} frames (K={config.EXPERIMENT_K})",
    ]
    if is_assumed:
        hud_lines.append(
            f"WARNING: Calibration uses ASSUMED length ({road_len:.1f} m)"
        )

    panel_w = 880
    panel_h = 36 + len(hud_lines) * 42
    overlay = annotated.copy()
    cv2.rectangle(overlay, (20, 20), (20 + panel_w, 20 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)

    for idx, line in enumerate(hud_lines):
        text_color = (0, 200, 255) if line.startswith("WARNING:") else (255, 255, 255)
        cv2.putText(
            annotated,
            line,
            (38, 62 + idx * 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            text_color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def export_speeds_to_csv(
    records: List[Dict[str, Any]],
    output_csv_path: Path = config.OUTPUT_CSV_PATH,
) -> pd.DataFrame:
    """Export valid tracked vehicle observations to CSV using Pandas."""
    path = Path(output_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records, columns=CSV_COLUMNS)
    if not df.empty:
        df = df.sort_values(by=["Frame", "Track_ID"]).reset_index(drop=True)
    df.to_csv(path, index=False, float_format="%.4f")
    return df


def generate_speed_graph(
    df: pd.DataFrame,
    output_graph_path: Path = config.OUTPUT_GRAPH_PATH,
    is_road_length_assumed: bool = config.IS_ROAD_LENGTH_ASSUMED,
    road_length_metres: float = config.ROAD_LENGTH_METRES,
    max_legend_tracks: int = 15,
) -> Path:
    """Generate and save a Matplotlib speed-vs-time graph for tracked vehicles."""
    path = Path(output_graph_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)

    if df.empty or df["Speed_KMPH"].dropna().empty:
        ax.text(
            0.5,
            0.5,
            "No valid vehicle speed estimates recorded.",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax.transAxes,
        )
    else:
        valid_df = df.dropna(subset=["Speed_KMPH"])
        track_counts = (
            valid_df.groupby("Track_ID").size().sort_values(ascending=False)
        )
        selected_ids = list(track_counts.index[:max_legend_tracks])

        for track_id in track_counts.index:
            sub = valid_df[valid_df["Track_ID"] == track_id].sort_values("Timestamp")
            cls_name = str(sub["Vehicle_Class"].iloc[0]).upper()
            if track_id in selected_ids:
                ax.plot(
                    sub["Timestamp"],
                    sub["Speed_KMPH"],
                    linewidth=1.8,
                    label=f"ID {track_id} ({cls_name})",
                )
            else:
                ax.plot(
                    sub["Timestamp"],
                    sub["Speed_KMPH"],
                    linewidth=0.9,
                    alpha=0.35,
                )

        ax.legend(
            loc="upper right",
            fontsize=8,
            ncol=2,
            framealpha=0.9,
            title="Longest Tracked Vehicles",
        )

    title = (
        f"Estimated Vehicle Speeds Over Time "
        f"({config.SMOOTHING_WINDOW}-Frame Regression Window)"
    )
    if is_road_length_assumed:
        title += f"\n[Note: Calibration uses ASSUMED {road_length_metres:.1f} m length]"
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Video Timestamp (seconds)", fontsize=11)
    ax.set_ylabel("Estimated Speed (km/h)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
