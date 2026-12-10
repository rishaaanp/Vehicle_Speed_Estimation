"""Stage E: Vehicle speed estimation using 7-frame least-squares regression."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import numpy as np

import config
from vehicle_tracking import TrackedVehicle


@dataclass
class Observation:
    """Single valid road-plane observation for a tracked vehicle."""

    frame_number: int
    timestamp: float
    x_m: float
    y_m: float


@dataclass
class SpeedEstimate:
    """Result of speed estimation for one tracked vehicle in the current frame."""

    track_id: int
    frame_number: int
    timestamp: float
    x_m: Optional[float]
    y_m: Optional[float]
    speed_mps: Optional[float]
    speed_kmph: Optional[float]
    is_valid: bool
    status: str
    window_fill: int


@dataclass
class _TrackState:
    """Per-track rolling observation buffer and last valid state."""

    history: Deque[Observation] = field(
        default_factory=lambda: deque(maxlen=config.SMOOTHING_WINDOW)
    )
    last_frame_seen: Optional[int] = None
    last_valid_speed_kmph: Optional[float] = None


class SpeedEstimator:
    """Estimate vehicle speeds via rolling 7-frame least-squares linear regression."""

    def __init__(
        self,
        fps: float,
        window_size: int = config.SMOOTHING_WINDOW,
        x_bounds: Tuple[float, float] = (
            config.VALID_ROAD_X_MIN_METRES,
            config.VALID_ROAD_X_MAX_METRES,
        ),
        y_bounds: Tuple[float, float] = (
            config.VALID_ROAD_Y_MIN_METRES,
            config.VALID_ROAD_Y_MAX_METRES,
        ),
        max_valid_speed_kmph: float = config.MAX_VALID_SPEED_KMPH,
        max_speed_jump_kmph: float = config.MAX_SPEED_JUMP_KMPH,
        max_position_jump_m: float = config.MAX_POSITION_JUMP_METRES,
        max_frame_gap: int = config.MAX_FRAME_GAP,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}")
        if window_size < 2:
            raise ValueError(f"Smoothing window must be >= 2, got {window_size}")

        self.fps = float(fps)
        self.window_size = int(window_size)
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.max_valid_speed_kmph = float(max_valid_speed_kmph)
        self.max_speed_jump_kmph = float(max_speed_jump_kmph)
        self.max_position_jump_m = float(max_position_jump_m)
        self.max_frame_gap = int(max_frame_gap)
        self._tracks: Dict[int, _TrackState] = {}

    def _is_in_calibrated_region(self, x_m: float, y_m: float) -> bool:
        return (self.x_min <= x_m <= self.x_max) and (self.y_min <= y_m <= self.y_max)

    def _fit_velocity(self, history: Deque[Observation]) -> Tuple[float, float]:
        """Fit X(t) = vx*t + cx and Y(t) = vy*t + cy over the rolling window."""
        times = np.array([obs.timestamp for obs in history], dtype=np.float64)
        xs = np.array([obs.x_m for obs in history], dtype=np.float64)
        ys = np.array([obs.y_m for obs in history], dtype=np.float64)

        # Shift t relative to window start for numerical stability in polyfit
        dt = times - times[0]
        if dt[-1] <= config.MIN_TIME_SPAN_SECONDS:
            raise ValueError("Insufficient timestamp span in observation window.")

        vx, _ = np.polyfit(dt, xs, 1)
        vy, _ = np.polyfit(dt, ys, 1)
        return float(vx), float(vy)

    def update(self, vehicle: TrackedVehicle, frame_number: int) -> SpeedEstimate:
        """Record an observation for a tracked vehicle and compute its smoothed speed."""
        # Use video timestamp strictly (never wall-clock inference time)
        timestamp = float(frame_number) / self.fps
        track_id = vehicle.track_id

        state = self._tracks.get(track_id)
        if state is None:
            state = _TrackState(history=deque(maxlen=self.window_size))
            self._tracks[track_id] = state

        # Safeguard 1: Invalid homography projection
        if (
            not vehicle.is_valid_projection
            or vehicle.road_x_m is None
            or vehicle.road_y_m is None
        ):
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=None,
                y_m=None,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="invalid_coordinates",
                window_fill=len(state.history),
            )

        x_m = float(vehicle.road_x_m)
        y_m = float(vehicle.road_y_m)

        # Safeguard 2: Vehicle outside calibrated planar road region
        if not self._is_in_calibrated_region(x_m, y_m):
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=x_m,
                y_m=y_m,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="outside_calibrated_region",
                window_fill=len(state.history),
            )

        # Safeguard 3: Reset history if track disappeared for too many frames
        if (
            state.last_frame_seen is not None
            and (frame_number - state.last_frame_seen) > self.max_frame_gap
        ):
            state.history.clear()
            state.last_valid_speed_kmph = None

        # Safeguard 4: Detect sudden implausible position jump (likely ID switch)
        if state.history:
            prev = state.history[-1]
            frame_delta = max(1, frame_number - prev.frame_number)
            step_dist = float(np.hypot(x_m - prev.x_m, y_m - prev.y_m))
            if step_dist > self.max_position_jump_m * frame_delta:
                state.history.clear()
                state.last_valid_speed_kmph = None
                state.history.append(Observation(frame_number, timestamp, x_m, y_m))
                state.last_frame_seen = frame_number
                return SpeedEstimate(
                    track_id=track_id,
                    frame_number=frame_number,
                    timestamp=timestamp,
                    x_m=x_m,
                    y_m=y_m,
                    speed_mps=None,
                    speed_kmph=None,
                    is_valid=False,
                    status="track_reset_position_jump",
                    window_fill=len(state.history),
                )

        state.history.append(Observation(frame_number, timestamp, x_m, y_m))
        state.last_frame_seen = frame_number

        # Do not compute speed until full 7-observation window is populated
        if len(state.history) < self.window_size:
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=x_m,
                y_m=y_m,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="warming_up",
                window_fill=len(state.history),
            )

        try:
            vx, vy = self._fit_velocity(state.history)
        except ValueError:
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=x_m,
                y_m=y_m,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="regression_failed",
                window_fill=len(state.history),
            )

        speed_mps = float(np.hypot(vx, vy))
        speed_kmph = speed_mps * 3.6

        # Safeguard 5: Unrealistic absolute speed
        if not np.isfinite(speed_kmph) or speed_kmph > self.max_valid_speed_kmph:
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=x_m,
                y_m=y_m,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="rejected_unrealistic_speed",
                window_fill=len(state.history),
            )

        # Safeguard 6: Sudden unrealistic speed jump between consecutive estimates
        if (
            state.last_valid_speed_kmph is not None
            and abs(speed_kmph - state.last_valid_speed_kmph) > self.max_speed_jump_kmph
        ):
            return SpeedEstimate(
                track_id=track_id,
                frame_number=frame_number,
                timestamp=timestamp,
                x_m=x_m,
                y_m=y_m,
                speed_mps=None,
                speed_kmph=None,
                is_valid=False,
                status="rejected_speed_jump",
                window_fill=len(state.history),
            )

        state.last_valid_speed_kmph = speed_kmph
        return SpeedEstimate(
            track_id=track_id,
            frame_number=frame_number,
            timestamp=timestamp,
            x_m=x_m,
            y_m=y_m,
            speed_mps=speed_mps,
            speed_kmph=speed_kmph,
            is_valid=True,
            status="valid",
            window_fill=len(state.history),
        )
