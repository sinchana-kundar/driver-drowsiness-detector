"""Facial geometry calculations, smoothing, calibration, and fatigue metric trackers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

import cv2
import numpy as np


# Approximate 3D face model in face-local coordinates (mm):
# +X = image right (subject's left), +Y = down, +Z = into the scene (away from camera).
_FACE_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),        # Nose tip (1)
        (0.0, 65.0, 22.0),      # Chin (152)
        (-45.0, -32.0, 28.0),   # Left eye outer corner (33)
        (45.0, -32.0, 28.0),    # Right eye outer corner (263)
        (-28.0, 28.0, 22.0),    # Left mouth corner (61)
        (28.0, 28.0, 22.0),     # Right mouth corner (291)
    ],
    dtype=np.float64,
)


def eye_aspect_ratio(eye_pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmarks [outer, top1, top2, inner, bot2, bot1]."""
    pts = np.asarray(eye_pts, dtype=np.float64)
    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= 1e-6:
        return 0.0
    vert_a = float(np.linalg.norm(pts[1] - pts[5]))
    vert_b = float(np.linalg.norm(pts[2] - pts[4]))
    return (vert_a + vert_b) / (2.0 * horiz)


def mouth_aspect_ratio(mouth_pts: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (MAR) from 8 inner-lip landmarks."""
    pts = np.asarray(mouth_pts, dtype=np.float64)
    horiz = float(np.linalg.norm(pts[0] - pts[4]))
    if horiz <= 1e-6:
        return 0.0
    vert_left = float(np.linalg.norm(pts[1] - pts[7]))
    vert_mid = float(np.linalg.norm(pts[2] - pts[6]))
    vert_right = float(np.linalg.norm(pts[3] - pts[5]))
    return (vert_left + vert_mid + vert_right) / (3.0 * horiz)


def estimate_head_pose(
    pose_points_2d: np.ndarray,
    frame_shape: tuple[int, int],
) -> tuple[float, float, float] | None:
    """Estimate (pitch, yaw, roll) in degrees via solvePnP.

    Sign conventions:
      - pitch > 0: head nodding forward / chin down
      - yaw > 0: turning toward image-left; yaw < 0: turning toward image-right
      - roll > 0: tilting clockwise in image
    """
    pts_2d = np.asarray(pose_points_2d, dtype=np.float64)
    if pts_2d.shape != (6, 2):
        return None

    h, w = frame_shape[:2]
    focal_length = float(w)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, w / 2.0],
            [0.0, focal_length, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        _FACE_MODEL_3D,
        pts_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or tvec[2, 0] <= 0:
        return None

    rot_mat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])
    return pitch, yaw, roll


class ExponentialSmoother:
    """Simple exponential moving average filter for noisy frame-by-frame metrics."""

    def __init__(self, alpha: float = 0.45) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: float | None = None

    def update(self, raw: float) -> float:
        if self.value is None:
            self.value = raw
        else:
            self.value = self.alpha * raw + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class PerclosTracker:
    """Sliding time-window PERCLOS (% of time eyes are closed)."""

    def __init__(self, window_sec: float = 60.0, min_history_sec: float = 10.0) -> None:
        self.window_sec = window_sec
        self.min_history_sec = min_history_sec
        self._samples: Deque[tuple[float, bool]] = deque()

    def update(self, timestamp: float, eyes_closed: bool) -> float:
        self._samples.append((timestamp, eyes_closed))
        cutoff = timestamp - self.window_sec
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return self.percentage()

    def percentage(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        span = self._samples[-1][0] - self._samples[0][0]
        if span < self.min_history_sec:
            return 0.0
        closed_count = sum(1 for _, closed in self._samples if closed)
        return 100.0 * closed_count / len(self._samples)

    def has_sufficient_history(self) -> bool:
        if len(self._samples) < 2:
            return False
        return (self._samples[-1][0] - self._samples[0][0]) >= self.min_history_sec

    def reset(self) -> None:
        self._samples.clear()


@dataclass
class BlinkAndYawnTracker:
    """Debounced blink detector and rolling-window yawn tracker."""

    min_blink_frames: int = 2
    open_confirm_frames: int = 2
    max_blink_sec: float = 0.6
    yawn_min_sec: float = 1.0
    yawn_window_sec: float = 180.0

    blink_count: int = 0
    yawn_count: int = 0
    is_yawning: bool = False
    eye_closed_duration: float = 0.0
    last_blink_duration: float = 0.0

    _closed_frames: int = 0
    _open_streak: int = 0
    _eye_close_start: float | None = None
    _last_closed_ts: float | None = None
    _yawn_start: float | None = None
    _yawn_counted_in_current: bool = False
    _yawn_timestamps: Deque[float] = field(default_factory=deque)

    def update(self, timestamp: float, eyes_closed: bool, mouth_open: bool) -> tuple[bool, bool]:
        """Update trackers for one frame. Returns (blink_completed, yawn_completed)."""
        blink_completed = False
        yawn_completed = False

        # Eye / blink state (require open_confirm_frames to reset so 1-frame jitter doesn't wipe closure timer)
        if eyes_closed:
            if self._eye_close_start is None:
                self._eye_close_start = timestamp
            self._closed_frames += 1
            self._open_streak = 0
            self._last_closed_ts = timestamp
            self.eye_closed_duration = timestamp - self._eye_close_start
        else:
            if self._eye_close_start is not None:
                self._open_streak += 1
                gap_from_closed = (
                    timestamp - self._last_closed_ts if self._last_closed_ts is not None else 0.0
                )
                if self._open_streak >= self.open_confirm_frames or gap_from_closed >= 0.25:
                    end_ts = self._last_closed_ts if self._last_closed_ts is not None else timestamp
                    duration = max(0.0, end_ts - self._eye_close_start)
                    if self._closed_frames >= self.min_blink_frames and duration <= self.max_blink_sec:
                        self.blink_count += 1
                        self.last_blink_duration = duration
                        blink_completed = True
                    self._closed_frames = 0
                    self._open_streak = 0
                    self._eye_close_start = None
                    self._last_closed_ts = None
                    self.eye_closed_duration = 0.0
                else:
                    self.eye_closed_duration = timestamp - self._eye_close_start
            else:
                self._closed_frames = 0
                self._open_streak = 0
                self.eye_closed_duration = 0.0

        # Mouth / yawn state
        if mouth_open:
            if self._yawn_start is None:
                self._yawn_start = timestamp
                self._yawn_counted_in_current = False
            yawn_dur = timestamp - self._yawn_start
            if yawn_dur >= self.yawn_min_sec:
                self.is_yawning = True
                if not self._yawn_counted_in_current:
                    self.yawn_count += 1
                    self._yawn_timestamps.append(timestamp)
                    self._yawn_counted_in_current = True
                    yawn_completed = True
        else:
            self._yawn_start = None
            self._yawn_counted_in_current = False
            self.is_yawning = False

        # Prune rolling yawn window
        cutoff = timestamp - self.yawn_window_sec
        while self._yawn_timestamps and self._yawn_timestamps[0] < cutoff:
            self._yawn_timestamps.popleft()

        return blink_completed, yawn_completed

    @property
    def recent_yawn_count(self) -> int:
        return len(self._yawn_timestamps)

    def clear_active_closures(self) -> None:
        """Reset transient closure timers (e.g. when face tracking is lost)."""
        self._closed_frames = 0
        self._open_streak = 0
        self._eye_close_start = None
        self._last_closed_ts = None
        self.eye_closed_duration = 0.0
        self._yawn_start = None
        self._yawn_counted_in_current = False
        self.is_yawning = False


@dataclass
class EarCalibrator:
    """Startup baseline EAR calibrator resistant to blinks during calibration."""

    duration_sec: float = 4.0
    ear_ratio: float = 0.76
    min_clamp: float = 0.15
    max_clamp: float = 0.30
    fallback_threshold: float = 0.21

    enabled: bool = True
    is_done: bool = False
    baseline_ear: float | None = None
    threshold: float = 0.21

    _start_time: float | None = None
    _samples: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.threshold = self.fallback_threshold
        if not self.enabled:
            self.is_done = True

    def reset(self) -> None:
        self._start_time = None
        self._samples.clear()
        self.baseline_ear = None
        self.threshold = self.fallback_threshold
        self.is_done = not self.enabled

    def update(self, timestamp: float, ear: float, valid_pose: bool = True) -> float:
        """Collect EAR sample during calibration window and return progress in [0.0, 1.0]."""
        if self.is_done:
            return 1.0

        if self._start_time is None:
            self._start_time = timestamp

        if valid_pose and ear > 0.12:
            self._samples.append(ear)

        elapsed = timestamp - self._start_time
        progress = min(1.0, max(0.0, elapsed / max(self.duration_sec, 0.5)))

        if elapsed >= self.duration_sec:
            if len(self._samples) >= 10:
                # 75th percentile ignores involuntary blinks during calibration
                self.baseline_ear = float(np.percentile(self._samples, 75))
                raw_thresh = self.baseline_ear * self.ear_ratio
                self.threshold = float(np.clip(raw_thresh, self.min_clamp, self.max_clamp))
            else:
                self.threshold = self.fallback_threshold
            self.is_done = True
            return 1.0

        return progress

