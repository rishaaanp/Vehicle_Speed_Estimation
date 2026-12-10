"""Stage B: YOLOv8 vehicle detection module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

import config
from utils.video_utils import get_compute_device


@dataclass
class VehicleDetection:
    """Single detected vehicle in original frame pixel coordinates."""

    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    bottom_center_px: Tuple[float, float]


class VehicleDetector:
    """Wrapper around Ultralytics YOLOv8n configured for highway vehicle classes."""

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL_NAME,
        vehicle_classes: Optional[Dict[int, str]] = None,
        conf_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.IOU_THRESHOLD,
        imgsz: int = config.INFERENCE_IMG_SIZE,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.vehicle_classes = (
            dict(vehicle_classes)
            if vehicle_classes is not None
            else dict(config.VEHICLE_CLASSES)
        )
        self.class_ids = sorted(self.vehicle_classes.keys())
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device or get_compute_device()

        # Ultralytics automatically downloads yolov8n.pt if not locally cached
        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> List[VehicleDetection]:
        """Run YOLOv8n detection on a full-resolution frame and return vehicle detections."""
        frame_h, frame_w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            classes=self.class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            agnostic_nms=True,
            verbose=False,
        )

        detections: List[VehicleDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()

        for bbox, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
            if cls_id not in self.vehicle_classes:
                continue
            x1 = float(np.clip(bbox[0], 0.0, frame_w - 1.0))
            y1 = float(np.clip(bbox[1], 0.0, frame_h - 1.0))
            x2 = float(np.clip(bbox[2], 0.0, frame_w - 1.0))
            y2 = float(np.clip(bbox[3], 0.0, frame_h - 1.0))
            if x2 <= x1 or y2 <= y1:
                continue

            cx = (x1 + x2) / 2.0
            cy = y2
            detections.append(
                VehicleDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    class_id=int(cls_id),
                    class_name=self.vehicle_classes[int(cls_id)],
                    confidence=float(conf),
                    bottom_center_px=(cx, cy),
                )
            )

        return detections
