"""Configuration settings for real-time vehicle detection, tracking, and speed estimation."""

from pathlib import Path

# Project root resolved dynamically without hardcoded absolute paths
PROJECT_ROOT = Path(__file__).resolve().parent

# Input and output paths (relative to project root)
VIDEO_PATH = PROJECT_ROOT / "highway.mp4"
CALIBRATION_DIR = PROJECT_ROOT / "calibration"
HOMOGRAPHY_PATH = CALIBRATION_DIR / "homography.npy"
CALIBRATION_POINTS_PATH = CALIBRATION_DIR / "calibration_points.json"
BIRDS_EYE_PREVIEW_PATH = CALIBRATION_DIR / "birds_eye_view.png"

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "annotated_video.mp4"
OUTPUT_CSV_PATH = OUTPUT_DIR / "vehicle_speeds.csv"
OUTPUT_GRAPH_PATH = OUTPUT_DIR / "speed_graph.png"

# Stage A: Homography calibration parameters
# Approximate standard highway lane width (metres)
LANE_WIDTH_METRES = 3.5
# ASSUMED longitudinal road length for demonstration until physically measured on-site
ROAD_LENGTH_METRES = 20.0
IS_ROAD_LENGTH_ASSUMED = True

# Display sizing for interactive calibration and live preview (preserves aspect ratio)
MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 860

# Bird's-eye view rendering scale (pixels per metre)
BIRDS_EYE_PIXELS_PER_METRE = 40
BIRDS_EYE_MARGIN_METRES = 2.0

# Geometric validation thresholds for selected calibration quadrilateral
MIN_QUAD_AREA_PX = 10000.0
MAX_HOMOGRAPHY_COND = 1e6

# Stage B: YOLOv8 vehicle detection settings
YOLO_MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
# Inference size (higher improves detection of distant vehicles on 2160x3840 video)
INFERENCE_IMG_SIZE = 1280

# COCO class IDs to detect
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Stage C: ByteTrack multi-object tracking settings
TRACKER_CONFIG = "bytetrack.yaml"

# Stage E: Speed estimation & smoothing requirements
# Smoothing window = 5 + (K mod 6), with K = 2 => 7 frames
EXPERIMENT_K = 2
SMOOTHING_WINDOW = 5 + (EXPERIMENT_K % 6)
MIN_OBSERVATIONS_FOR_SPEED = SMOOTHING_WINDOW

# Safeguards for speed estimation (do not silently replace invalid speeds with 0)
MAX_VALID_SPEED_KMPH = 220.0
MAX_SPEED_JUMP_KMPH = 45.0
MAX_POSITION_JUMP_METRES = 12.0
MAX_FRAME_GAP = 10
MIN_TIME_SPAN_SECONDS = 1e-4

# Calibrated planar road region bounds in transformed road coordinates (metres).
# Keep longitudinal bounds conservative because the highway curves further away.
VALID_ROAD_X_MIN_METRES = -12.0
VALID_ROAD_X_MAX_METRES = 20.0
VALID_ROAD_Y_MIN_METRES = -15.0
VALID_ROAD_Y_MAX_METRES = 55.0

# Stage F: Visualization and output video settings
DISPLAY_VIDEO = True
OUTPUT_VIDEO_CODEC = "mp4v"
SAVE_EVERY_FRAME_TO_VIDEO = True
PROGRESS_LOG_INTERVAL = 50
