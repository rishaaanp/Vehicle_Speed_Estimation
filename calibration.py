"""Stage A: Interactive and programmatic homography calibration module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from utils.video_utils import has_gui_display, open_video_capture, resize_for_display

POINT_LABELS = [
    "1: Near-left lane boundary",
    "2: Near-right lane boundary",
    "3: Far-right lane boundary",
    "4: Far-left lane boundary",
]


def calibration_exists(
    homography_path: Path = config.HOMOGRAPHY_PATH,
    points_path: Path = config.CALIBRATION_POINTS_PATH,
) -> bool:
    """Return True if both homography matrix and calibration metadata files exist."""
    return Path(homography_path).is_file() and Path(points_path).is_file()


def get_destination_points(
    lane_width: float = config.LANE_WIDTH_METRES,
    road_length: float = config.ROAD_LENGTH_METRES,
) -> np.ndarray:
    """Return the 4 real-world road-plane points in metres matching point order 1..4."""
    return np.array(
        [
            [0.0, 0.0],
            [lane_width, 0.0],
            [lane_width, road_length],
            [0.0, road_length],
        ],
        dtype=np.float32,
    )


def validate_calibration_quad(
    points: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> Tuple[bool, List[str]]:
    """Validate selected image points and return (is_valid, warnings_list)."""
    warnings: List[str] = []
    if points.shape != (4, 2):
        return False, ["Exactly four (x, y) image points are required."]

    pts_int = np.round(points).astype(np.int32)
    area = float(cv2.contourArea(pts_int))
    if area < config.MIN_QUAD_AREA_PX:
        return False, [
            f"Selected quadrilateral area ({area:.1f} px^2) is too small/degenerate."
        ]

    if not cv2.isContourConvex(pts_int):
        return False, [
            "Selected quadrilateral is non-convex or self-intersecting. "
            "Follow order: Near-left -> Near-right -> Far-right -> Far-left."
        ]

    # Check expected perspective ordering in image coordinates (y increases downward)
    near_left, near_right, far_right, far_left = points
    if near_left[0] >= near_right[0]:
        warnings.append(
            "Near-left point is not to the left of near-right point; verify point order."
        )
    if far_left[0] >= far_right[0]:
        warnings.append(
            "Far-left point is not to the left of far-right point; verify point order."
        )
    if min(near_left[1], near_right[1]) <= max(far_left[1], far_right[1]):
        warnings.append(
            "Near points should lie below far points in the image (larger y coordinate)."
        )

    # Warn if calibration reaches into the distant curved section of highway.mp4
    if min(far_left[1], far_right[1]) < 0.32 * frame_height:
        warnings.append(
            "Far calibration points extend into the upper curved/distant region of the "
            "highway. Planar homography accuracy degrades on curved road sections; prefer "
            "a shorter planar foreground section."
        )

    return True, warnings


def build_birds_eye_view(
    frame: np.ndarray,
    homography: np.ndarray,
    lane_width: float = config.LANE_WIDTH_METRES,
    road_length: float = config.ROAD_LENGTH_METRES,
    pixels_per_metre: int = config.BIRDS_EYE_PIXELS_PER_METRE,
    margin_metres: float = config.BIRDS_EYE_MARGIN_METRES,
) -> np.ndarray:
    """Warp the road frame into a scaled bird's-eye view patch using cv2.warpPerspective."""
    # Map road metres (X, Y) to bird's-eye image pixels with a margin around the lane.
    # Flip Y so near edge (Y=0) is at the bottom and far edge (Y=road_length) is at top.
    total_width_m = lane_width + 2.0 * margin_metres
    total_height_m = road_length + 2.0 * margin_metres
    out_w = max(1, int(round(total_width_m * pixels_per_metre)))
    out_h = max(1, int(round(total_height_m * pixels_per_metre)))

    scale_shift = np.array(
        [
            [pixels_per_metre, 0.0, margin_metres * pixels_per_metre],
            [0.0, -pixels_per_metre, (road_length + margin_metres) * pixels_per_metre],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    bev_matrix = scale_shift @ homography.astype(np.float64)
    warped = cv2.warpPerspective(frame, bev_matrix, (out_w, out_h))

    # Draw the calibrated [0, lane_width] x [0, road_length] lane rectangle overlay
    rect_pts = np.array(
        [
            [margin_metres * pixels_per_metre, (road_length + margin_metres) * pixels_per_metre],
            [(lane_width + margin_metres) * pixels_per_metre, (road_length + margin_metres) * pixels_per_metre],
            [(lane_width + margin_metres) * pixels_per_metre, margin_metres * pixels_per_metre],
            [margin_metres * pixels_per_metre, margin_metres * pixels_per_metre],
        ],
        dtype=np.int32,
    )
    cv2.polylines(warped, [rect_pts], isClosed=True, color=(0, 255, 0), thickness=2)
    return warped


def compute_and_save_calibration(
    frame: np.ndarray,
    source_points: np.ndarray,
    lane_width: float = config.LANE_WIDTH_METRES,
    road_length: float = config.ROAD_LENGTH_METRES,
    is_road_length_assumed: bool = config.IS_ROAD_LENGTH_ASSUMED,
    homography_path: Path = config.HOMOGRAPHY_PATH,
    points_path: Path = config.CALIBRATION_POINTS_PATH,
    bev_preview_path: Path = config.BIRDS_EYE_PREVIEW_PATH,
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    """Validate points, compute 3x3 homography, save files, and return (H, metadata, bev)."""
    frame_height, frame_width = frame.shape[:2]
    src = np.asarray(source_points, dtype=np.float32)

    is_valid, warnings = validate_calibration_quad(src, frame_width, frame_height)
    if not is_valid:
        raise ValueError("Invalid calibration quadrilateral: " + " ".join(warnings))

    dst = get_destination_points(lane_width=lane_width, road_length=road_length)
    homography = cv2.getPerspectiveTransform(src, dst)

    # Normalize homography sign so the calibrated road centroid has positive w > 0.
    centroid = np.mean(src, axis=0)
    w_centroid = (
        homography[2, 0] * centroid[0]
        + homography[2, 1] * centroid[1]
        + homography[2, 2]
    )
    if w_centroid < 0:
        homography = -homography

    cond = float(np.linalg.cond(homography))
    if not np.isfinite(cond) or cond > config.MAX_HOMOGRAPHY_COND:
        warnings.append(
            f"Homography matrix is poorly conditioned (cond={cond:.2e}). "
            "Check point spacing and avoid near-collinear selections."
        )

    if is_road_length_assumed:
        warnings.append(
            f"ROAD_LENGTH = {road_length:.1f} m is an ASSUMED longitudinal distance. "
            "Estimated speeds scale linearly with this distance and are NOT ground-truth "
            "accurate until a measured physical distance is supplied."
        )

    Path(homography_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(str(homography_path), homography)

    metadata: Dict[str, Any] = {
        "image_width": int(frame_width),
        "image_height": int(frame_height),
        "point_order": POINT_LABELS,
        "image_points": [[float(x), float(y)] for x, y in src],
        "world_points_metres": [[float(x), float(y)] for x, y in dst],
        "lane_width_metres": float(lane_width),
        "road_length_metres": float(road_length),
        "road_length_status": "ASSUMED" if is_road_length_assumed else "MEASURED",
        "is_road_length_assumed": bool(is_road_length_assumed),
        "homography_condition_number": cond,
        "warnings": warnings,
        "limitations": (
            "Do not judge calibration solely by rectangular bird's-eye appearance. "
            "Homography assumes a planar road surface and applies only to the local "
            "straight/planar section of this curved highway."
        ),
    }

    with open(points_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    bev = build_birds_eye_view(
        frame,
        homography,
        lane_width=lane_width,
        road_length=road_length,
    )
    cv2.imwrite(str(bev_preview_path), bev)

    return homography, metadata, bev


def load_calibration(
    homography_path: Path = config.HOMOGRAPHY_PATH,
    points_path: Path = config.CALIBRATION_POINTS_PATH,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load the saved 3x3 homography matrix and calibration metadata."""
    h_path = Path(homography_path)
    p_path = Path(points_path)
    if not h_path.is_file() or not p_path.is_file():
        raise FileNotFoundError(
            f"Calibration files missing ({h_path}, {p_path}). Run calibration first."
        )

    homography = np.load(str(h_path)).astype(np.float64)
    if homography.shape != (3, 3) or not np.all(np.isfinite(homography)):
        raise ValueError(f"Invalid homography matrix stored in {h_path}")

    with open(p_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return homography, metadata


def _draw_calibration_overlay(
    display_base: np.ndarray,
    selected_points: List[List[int]],
    scale: float,
    status_note: str = "",
) -> np.ndarray:
    """Render selected points, numbers, coordinates, and controls onto the display frame."""
    canvas = display_base.copy()
    h, w = canvas.shape[:2]

    # Instruction banner
    cv2.rectangle(canvas, (0, 0), (w, 92), (20, 20, 20), -1)
    if len(selected_points) < 4:
        next_label = POINT_LABELS[len(selected_points)]
        prompt = f"Click {next_label} ({len(selected_points)}/4)"
    else:
        prompt = "4 points selected! Press ENTER/SPACE to confirm, Z to undo, R to restart"

    cv2.putText(
        canvas,
        prompt,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Controls: Left-Click=Add | Z/Backspace=Undo | R=Restart | Q=Quit",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    if status_note:
        cv2.putText(
            canvas,
            status_note,
            (12, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (80, 140, 255),
            1,
            cv2.LINE_AA,
        )

    # Convert original coordinates back to display coordinates for drawing
    disp_pts = []
    for idx, (ox, oy) in enumerate(selected_points, start=1):
        dx = int(round(ox * scale))
        dy = int(round(oy * scale))
        disp_pts.append((dx, dy))

        cv2.circle(canvas, (dx, dy), 7, (0, 0, 255), -1)
        cv2.circle(canvas, (dx, dy), 9, (255, 255, 255), 2)
        label = f"P{idx} ({ox}, {oy})"
        text_x = min(dx + 12, max(10, w - 210))
        text_y = max(dy - 10, 110)
        cv2.putText(
            canvas,
            label,
            (text_x + 1, text_y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if len(disp_pts) >= 2:
        pts_arr = np.array(disp_pts, dtype=np.int32)
        cv2.polylines(
            canvas,
            [pts_arr],
            isClosed=(len(disp_pts) == 4),
            color=(0, 255, 0),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    return canvas


def run_interactive_calibration(
    video_path: Path = config.VIDEO_PATH,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Launch interactive GUI calibration on the first frame of highway.mp4."""
    if not has_gui_display():
        raise RuntimeError(
            "No graphical display detected (DISPLAY/WAYLAND_DISPLAY unset). "
            "Interactive mouse calibration requires a desktop GUI session."
        )

    cap, metadata = open_video_capture(video_path)
    try:
        ret, frame = cap.read()
    finally:
        cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"Could not read the first frame from {video_path}")

    orig_h, orig_w = frame.shape[:2]
    display_base, scale = resize_for_display(
        frame, config.MAX_DISPLAY_WIDTH, config.MAX_DISPLAY_HEIGHT
    )

    print("\n========== STAGE A: HOMOGRAPHY CALIBRATION ==========")
    print(f"Original frame resolution: {orig_w} x {orig_h}")
    print(f"Display scale factor: {scale:.4f}")
    print("Select four points in order:")
    for label in POINT_LABELS:
        print(f"  {label}")
    print(
        f"Real-world mapping: {config.LANE_WIDTH_METRES} m wide x "
        f"{config.ROAD_LENGTH_METRES} m long "
        f"({'ASSUMED' if config.IS_ROAD_LENGTH_ASSUMED else 'MEASURED'})"
    )
    print("Controls: Left-click to select, Z/Backspace to undo, R to restart, "
          "Enter/Space to confirm, Q to quit.")

    selected_points: List[List[int]] = []
    status_note = ""
    window_name = "Stage A: Homography Calibration (Select 4 Road Points)"

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal status_note
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(selected_points) >= 4:
            status_note = "4 points already selected. Press ENTER to confirm or Z to undo."
            return
        orig_x = int(np.clip(round(x / scale), 0, orig_w - 1))
        orig_y = int(np.clip(round(y / scale), 0, orig_h - 1))
        selected_points.append([orig_x, orig_y])
        status_note = ""
        print(f"Selected {POINT_LABELS[len(selected_points) - 1]} -> ({orig_x}, {orig_y})")

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            overlay = _draw_calibration_overlay(
                display_base, selected_points, scale, status_note=status_note
            )
            cv2.imshow(window_name, overlay)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("Calibration cancelled by user.")
            if key in (ord("z"), ord("Z"), ord("u"), ord("U"), 8):  # undo / backspace
                if selected_points:
                    removed = selected_points.pop()
                    status_note = f"Undid point ({removed[0]}, {removed[1]})"
                    print(f"Undid point: {removed}")
            elif key in (ord("r"), ord("R")):
                selected_points.clear()
                status_note = "Calibration restarted."
                print("Restarted point selection.")
            elif key in (13, 10, 32, ord("c"), ord("C")):  # Enter, Space, C
                if len(selected_points) != 4:
                    status_note = f"Need 4 points before confirming (currently {len(selected_points)})."
                    continue
                try:
                    homography, cal_meta, bev = compute_and_save_calibration(
                        frame, np.array(selected_points, dtype=np.float32)
                    )
                    break
                except ValueError as exc:
                    status_note = str(exc)
                    print(f"[CALIBRATION WARNING] {exc}")
    finally:
        cv2.destroyWindow(window_name)

    print("\nHomography matrix H saved to:", config.HOMOGRAPHY_PATH)
    print("Calibration metadata saved to:", config.CALIBRATION_POINTS_PATH)
    for w_msg in cal_meta.get("warnings", []):
        print(f"[WARNING] {w_msg}")
    print("[NOTE]", cal_meta["limitations"])

    # Display bird's-eye view preview for verification
    bev_disp, _ = resize_for_display(
        bev, config.MAX_DISPLAY_WIDTH, config.MAX_DISPLAY_HEIGHT
    )
    bev_window = "Bird's-Eye View Preview (Press any key to continue)"
    cv2.namedWindow(bev_window, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(bev_window, bev_disp)
    cv2.waitKey(0)
    cv2.destroyWindow(bev_window)

    return homography, cal_meta


if __name__ == "__main__":
    run_interactive_calibration()
