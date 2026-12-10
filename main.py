"""Main pipeline for vehicle detection, tracking, speed estimation, and visualization."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import cv2

import config
from calibration import (
    calibration_exists,
    load_calibration,
    run_interactive_calibration,
)
from speed_estimation import SpeedEstimator
from utils.video_utils import (
    create_video_writer,
    get_compute_device,
    has_gui_display,
    open_video_capture,
    resize_for_display,
)
from vehicle_detection import VehicleDetector
from vehicle_tracking import VehicleTracker
from visualization import (
    annotate_frame,
    export_speeds_to_csv,
    generate_speed_graph,
)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags while keeping 'python main.py' zero-argument."""
    parser = argparse.ArgumentParser(
        description="Highway Vehicle Detection, Tracking, and Speed Estimation"
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Force interactive homography calibration even if saved files exist.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV display window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of frames to process (default: full video).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complete computer vision pipeline end-to-end."""
    args = parse_args()

    print("============================================================")
    print("  REAL-TIME VEHICLE DETECTION, TRACKING & SPEED ESTIMATION  ")
    print("============================================================")

    # 1. Check whether the input video exists and inspect properties
    print(f"[Stage 1] Checking input video: {config.VIDEO_PATH}")
    cap, video_meta = open_video_capture(config.VIDEO_PATH)
    fps = video_meta["fps"]
    total_frames = video_meta["frame_count"]
    width = int(video_meta["width"])
    height = int(video_meta["height"])
    print(
        f"  Video opened: {width}x{height}, {fps:.2f} FPS, "
        f"{total_frames} frames ({video_meta['duration']:.2f} s)"
    )

    # 2 & 3. Check calibration; launch interactive calibration if missing
    if args.recalibrate or not calibration_exists():
        print("[Stage 2] Calibration missing or recalibration requested.")
        cap.release()
        run_interactive_calibration(config.VIDEO_PATH)
        cap, video_meta = open_video_capture(config.VIDEO_PATH)
    else:
        print(f"[Stage 2] Found existing calibration in {config.CALIBRATION_DIR}")

    # 4. Load homography matrix and metadata
    print("[Stage 3] Loading homography matrix and calibration metadata...")
    homography, cal_meta = load_calibration()
    is_assumed = cal_meta.get("is_road_length_assumed", config.IS_ROAD_LENGTH_ASSUMED)
    road_len = cal_meta.get("road_length_metres", config.ROAD_LENGTH_METRES)
    lane_w = cal_meta.get("lane_width_metres", config.LANE_WIDTH_METRES)
    print(
        f"  Calibration loaded: {lane_w:.2f} m width x {road_len:.2f} m length "
        f"({'ASSUMED' if is_assumed else 'MEASURED'})"
    )
    if is_assumed:
        print(
            "  [CALIBRATION NOTE] Longitudinal distance is ASSUMED; speeds are "
            "demonstrative until calibrated with a measured physical road distance."
        )

    # 5. Initialize YOLOv8n detector
    device = get_compute_device()
    print(
        f"[Stage 4] Initializing YOLOv8n ({config.YOLO_MODEL_NAME}) on device='{device}' "
        f"(imgsz={config.INFERENCE_IMG_SIZE}, conf={config.CONFIDENCE_THRESHOLD})..."
    )
    detector = VehicleDetector(device=device)

    # 6. Initialize ByteTrack tracker and 7-frame speed estimator
    print(f"[Stage 5] Initializing ByteTrack ({config.TRACKER_CONFIG})...")
    ref_pt = None
    if "image_points" in cal_meta and len(cal_meta["image_points"]) == 4:
        xs = [p[0] for p in cal_meta["image_points"]]
        ys = [p[1] for p in cal_meta["image_points"]]
        ref_pt = (sum(xs) / 4.0, sum(ys) / 4.0)
    tracker = VehicleTracker(
        detector=detector,
        homography=homography,
        reference_road_point_px=ref_pt,
    )
    speed_estimator = SpeedEstimator(
        fps=fps,
        window_size=config.SMOOTHING_WINDOW,
    )
    print(
        f"  Speed smoothing window: {config.SMOOTHING_WINDOW} frames "
        f"(K={config.EXPERIMENT_K}, 5 + (K mod 6) = {config.SMOOTHING_WINDOW})"
    )

    # Determine whether live OpenCV display is possible
    display_enabled = config.DISPLAY_VIDEO and not args.no_display
    if display_enabled and not has_gui_display():
        print(
            "  [INFO] No GUI display detected (DISPLAY/WAYLAND_DISPLAY unset). "
            "Running in headless mode while still saving annotated video, CSV, and graph."
        )
        display_enabled = False

    # Prepare video writer
    writer = create_video_writer(
        config.OUTPUT_VIDEO_PATH,
        fps=fps,
        frame_size=(width, height),
        codec=config.OUTPUT_VIDEO_CODEC,
    )

    window_name = "Vehicle Speed Estimation (Press Q to Quit)"
    if display_enabled:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    csv_records: List[Dict[str, Any]] = []
    frame_number = 0
    unique_track_ids = set()

    print("[Stage 6] Processing video frames...")
    try:
        while True:
            if args.max_frames is not None and frame_number >= args.max_frames:
                print(f"  Reached --max-frames limit ({args.max_frames}). Stopping.")
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Detect + Track + Transform bottom-centre points to road coordinates
            tracked_vehicles = tracker.update(frame)

            # Estimate speed for each tracked vehicle
            estimates = []
            for vehicle in tracked_vehicles:
                unique_track_ids.add(vehicle.track_id)
                est = speed_estimator.update(vehicle, frame_number=frame_number)
                estimates.append(est)

                # Export one row per valid tracked observation (never replace invalid with 0)
                if est.is_valid and est.speed_mps is not None and est.speed_kmph is not None:
                    csv_records.append(
                        {
                            "Frame": est.frame_number,
                            "Timestamp": est.timestamp,
                            "Track_ID": est.track_id,
                            "Vehicle_Class": vehicle.class_name,
                            "X_Metres": est.x_m,
                            "Y_Metres": est.y_m,
                            "Speed_MPS": est.speed_mps,
                            "Speed_KMPH": est.speed_kmph,
                            "Detection_Confidence": vehicle.confidence,
                        }
                    )

            # Render annotations and write to output video
            annotated = annotate_frame(
                frame=frame,
                tracked_vehicles=tracked_vehicles,
                speed_estimates=estimates,
                frame_number=frame_number,
                total_frames=total_frames,
                fps=fps,
                calibration_meta=cal_meta,
            )
            writer.write(annotated)

            if display_enabled:
                disp_frame, _ = resize_for_display(
                    annotated, config.MAX_DISPLAY_WIDTH, config.MAX_DISPLAY_HEIGHT
                )
                cv2.imshow(window_name, disp_frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    print("  Playback stopped early by user (Q pressed).")
                    break

            frame_number += 1
            if frame_number % config.PROGRESS_LOG_INTERVAL == 0:
                print(
                    f"  Processed {frame_number}/{total_frames} frames | "
                    f"Valid speed rows: {len(csv_records)} | "
                    f"Unique IDs seen: {len(unique_track_ids)}"
                )
    finally:
        cap.release()
        writer.release()
        if display_enabled:
            cv2.destroyAllWindows()

    print(
        f"[Stage 7] Finished processing {frame_number} frames. "
        f"Annotated video saved to: {config.OUTPUT_VIDEO_PATH}"
    )

    # 10. Export CSV with Pandas
    print(f"[Stage 8] Exporting speed measurements to: {config.OUTPUT_CSV_PATH}")
    df = export_speeds_to_csv(csv_records, config.OUTPUT_CSV_PATH)
    print(f"  Exported {len(df)} valid speed observations.")

    # 11. Generate Matplotlib speed graph
    print(f"[Stage 9] Generating speed graph: {config.OUTPUT_GRAPH_PATH}")
    generate_speed_graph(
        df,
        output_graph_path=config.OUTPUT_GRAPH_PATH,
        is_road_length_assumed=is_assumed,
        road_length_metres=road_len,
    )
    print("  Pipeline completed successfully.")


if __name__ == "__main__":
    main()
