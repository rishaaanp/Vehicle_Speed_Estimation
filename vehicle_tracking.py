"""Stages C & D: ByteTrack multi-object tracking and road-plane coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from vehicle_detection import VehicleDetector


@dataclass
class TrackedVehicle:
    """Tracked vehicle with image-space box, bottom-centre point, and road-plane (X, Y)."""

    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    bottom_center_px: Tuple[float, float]
    road_x_m: Optional[float]
    road_y_m: Optional[float]
    is_valid_projection: bool


def transform_point_to_road(
    point_px: Tuple[float, float],
    homography: np.ndarray,
    expected_w_sign: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Project an image pixel (x, y) onto the road plane (X, Y in metres)."""
    px, py = float(point_px[0]), float(point_px[1])
    if not (np.isfinite(px) and np.isfinite(py)):
        return None, None, False

    # Check homogeneous scale factor w before perspective division to avoid
    # horizon singularities where w passes through zero and flips sign.
    w = (
        homography[2, 0] * px
        + homography[2, 1] * py
        + homography[2, 2]
    )
    if not np.isfinite(w) or abs(w) <= 1e-6:
        return None, None, False
    if expected_w_sign is not None and (w * expected_w_sign) <= 0:
        return None, None, False

    pts = np.array([[[px, py]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pts, homography.astype(np.float64))
    road_x = float(transformed[0, 0, 0])
    road_y = float(transformed[0, 0, 1])

    if not (np.isfinite(road_x) and np.isfinite(road_y)):
        return None, None, False

    return road_x, road_y, True


class VehicleTracker:
    """Multi-object tracker using Ultralytics ByteTrack and homography projection."""

    def __init__(
        self,
        detector: VehicleDetector,
        homography: np.ndarray,
        tracker_config: str = config.TRACKER_CONFIG,
        reference_road_point_px: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.detector = detector
        self.homography = homography.astype(np.float64)
        self.tracker_config = tracker_config
        self.expected_w_sign: Optional[float] = None
        if reference_road_point_px is not None:
            rx, ry = reference_road_point_px
            w_ref = (
                self.homography[2, 0] * rx
                + self.homography[2, 1] * ry
                + self.homography[2, 2]
            )
            if abs(w_ref) > 1e-6:
                self.expected_w_sign = 1.0 if w_ref > 0 else -1.0

    def update(self, frame: np.ndarray) -> List[TrackedVehicle]:
        """Detect and track vehicles in the frame, returning road-projected tracks."""
        frame_h, frame_w = frame.shape[:2]

        results = self.detector.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=self.detector.class_ids,
            conf=self.detector.conf_threshold,
            iou=self.detector.iou_threshold,
            imgsz=self.detector.imgsz,
            device=self.detector.device,
            agnostic_nms=True,
            verbose=False,
        )

        tracked_vehicles: List[TrackedVehicle] = []
        if not results:
            return tracked_vehicles

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return tracked_vehicles

        xyxy_arr = boxes.xyxy.cpu().numpy()
        ids_arr = boxes.id.cpu().numpy().astype(int)
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()

        for bbox, track_id, cls_id, conf in zip(xyxy_arr, ids_arr, cls_arr, conf_arr):
            if cls_id not in self.detector.vehicle_classes:
                continue

            x1 = float(np.clip(bbox[0], 0.0, frame_w - 1.0))
            y1 = float(np.clip(bbox[1], 0.0, frame_h - 1.0))
            x2 = float(np.clip(bbox[2], 0.0, frame_w - 1.0))
            y2 = float(np.clip(bbox[3], 0.0, frame_h - 1.0))
            if x2 <= x1 or y2 <= y1:
                continue

            # Stage D: Bottom-centre point approximates road contact location
            center_x = (x1 + x2) / 2.0
            center_y = y2
            road_x, road_y, is_valid_proj = transform_point_to_road(
                (center_x, center_y),
                self.homography,
                expected_w_sign=self.expected_w_sign,
            )

            tracked_vehicles.append(
                TrackedVehicle(
                    track_id=int(track_id),
                    bbox_xyxy=(x1, y1, x2, y2),
                    class_id=int(cls_id),
                    class_name=self.detector.vehicle_classes[int(cls_id)],
                    confidence=float(conf),
                    bottom_center_px=(center_x, center_y),
                    road_x_m=road_x,
                    road_y_m=road_y,
                    is_valid_projection=is_valid_proj,
                )
            )

        return tracked_vehicles
