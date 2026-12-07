"""Face Mesh extraction, low-light CLAHE enhancement, and HUD rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from alerts import AlertDecision, AlertLevel
from config import (
    HEAD_POSE_INDICES,
    LEFT_EYE_INDICES,
    MOUTH_INNER_INDICES,
    RIGHT_EYE_INDICES,
)


_CLAHE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


def enhance_low_light(frame: np.ndarray, brightness_threshold: float = 75.0) -> tuple[np.ndarray, float, bool]:
    """Apply CLAHE on the LAB luminance channel when frame brightness falls below threshold."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    if mean_brightness >= brightness_threshold:
        return frame, mean_brightness, False

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = _CLAHE.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced, mean_brightness, True


@dataclass
class ExtractedLandmarks:
    """Pixel coordinates extracted from a single detected face."""

    left_eye: np.ndarray
    right_eye: np.ndarray
    mouth_inner: np.ndarray
    pose_points: np.ndarray


@dataclass
class HudState:
    """Snapshot of all telemetry values drawn on the video frame."""

    face_detected: bool
    ear: float
    ear_threshold: float
    mar: float
    mar_threshold: float
    perclos_pct: float
    blink_count: int
    yawn_count: int
    recent_yawns: int
    pitch: Optional[float]
    yaw: Optional[float]
    roll: Optional[float]
    eye_closed_sec: float
    calibrating: bool
    calibration_progress: float
    alert: AlertDecision
    fps: float
    low_light_active: bool
    brightness: float
    muted: bool
    sleep_time_sec: float = 3.0


class FaceFeatureExtractor:
    """Wraps MediaPipe Face Mesh for eye, mouth, and head-pose landmark extraction."""

    def __init__(
        self,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract(self, frame_bgr: np.ndarray) -> Optional[ExtractedLandmarks]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None

        lms = results.multi_face_landmarks[0].landmark

        def pick(indices: list[int]) -> np.ndarray:
            return np.array([[int(lms[i].x * w), int(lms[i].y * h)] for i in indices], dtype=np.int32)

        return ExtractedLandmarks(
            left_eye=pick(LEFT_EYE_INDICES),
            right_eye=pick(RIGHT_EYE_INDICES),
            mouth_inner=pick(MOUTH_INNER_INDICES),
            pose_points=pick(HEAD_POSE_INDICES),
        )

    def close(self) -> None:
        self._face_mesh.close()


def _draw_metric_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    ratio: float,
    fill_color: tuple[int, int, int],
    marker_ratio: Optional[float] = None,
) -> None:
    clamped = max(0.0, min(1.0, ratio))
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    fill_w = int(width * clamped)
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), fill_color, -1)
    if marker_ratio is not None:
        mx = x + int(width * max(0.0, min(1.0, marker_ratio)))
        cv2.line(frame, (mx, y - 2), (mx, y + height + 2), (255, 255, 255), 1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (140, 140, 140), 1)


def render_hud(
    frame: np.ndarray,
    state: HudState,
    landmarks: Optional[ExtractedLandmarks] = None,
) -> np.ndarray:
    """Draw facial contours, semi-transparent telemetry panel, and alert banners."""
    h, w = frame.shape[:2]

    # Draw eye and mouth contours
    if landmarks is not None:
        eye_color = (0, 0, 255) if state.eye_closed_sec > 0.0 else (0, 220, 100)
        cv2.polylines(frame, [landmarks.left_eye], True, eye_color, 1, cv2.LINE_AA)
        cv2.polylines(frame, [landmarks.right_eye], True, eye_color, 1, cv2.LINE_AA)
        mouth_color = (0, 180, 255) if state.mar >= state.mar_threshold else (220, 220, 0)
        cv2.polylines(frame, [landmarks.mouth_inner], True, mouth_color, 1, cv2.LINE_AA)

    # Alert color palette
    if state.alert.level == AlertLevel.CRITICAL:
        banner_color = (0, 0, 210)
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
    elif state.alert.level == AlertLevel.WARNING:
        banner_color = (0, 140, 230)
    elif state.calibrating:
        banner_color = (180, 120, 20)
    else:
        banner_color = (40, 145, 60)

    # Semi-transparent top status banner & left telemetry card
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), banner_color, -1)
    cv2.rectangle(overlay, (10, 52), (255, 245), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 28), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Top banner text
    if state.calibrating:
        banner_text = f"CALIBRATING EAR ({int(state.calibration_progress * 100)}%) - Look straight ahead"
    else:
        banner_text = state.alert.primary_message
    cv2.putText(frame, banner_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    # Calibration bar under banner
    if state.calibrating:
        _draw_metric_bar(frame, 14, 36, w - 28, 4, state.calibration_progress, (255, 230, 100))

    # Left telemetry card
    ear_color = (0, 80, 255) if state.ear < state.ear_threshold else (80, 230, 120)
    cv2.putText(
        frame,
        f"EAR: {state.ear:.2f} (thr {state.ear_threshold:.2f})",
        (20, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    _draw_metric_bar(
        frame,
        20,
        82,
        220,
        9,
        state.ear / 0.40,
        ear_color,
        marker_ratio=state.ear_threshold / 0.40,
    )

    mar_color = (0, 165, 255) if state.mar >= state.mar_threshold else (220, 220, 90)
    cv2.putText(
        frame,
        f"MAR: {state.mar:.2f} (thr {state.mar_threshold:.2f})",
        (20, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    _draw_metric_bar(
        frame,
        20,
        120,
        220,
        9,
        state.mar / 0.90,
        mar_color,
        marker_ratio=state.mar_threshold / 0.90,
    )

    perclos_color = (0, 0, 240) if state.perclos_pct >= 35 else (0, 180, 255) if state.perclos_pct >= 20 else (90, 220, 130)
    cv2.putText(
        frame,
        f"PERCLOS (60s): {state.perclos_pct:.1f}%",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    _draw_metric_bar(frame, 20, 158, 220, 9, state.perclos_pct / 50.0, perclos_color)

    cv2.putText(
        frame,
        f"Blinks: {state.blink_count}   Yawns: {state.yawn_count} ({state.recent_yawns} recent)",
        (20, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    if state.pitch is not None and state.yaw is not None and state.roll is not None:
        pose_str = f"Pose P:{state.pitch:+.0f} Y:{state.yaw:+.0f} R:{state.roll:+.0f}"
    else:
        pose_str = "Pose: --"
    cv2.putText(frame, pose_str, (20, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 225, 255), 1, cv2.LINE_AA)

    closed_txt = (
        f"Eye Closed: {state.eye_closed_sec:.1f}s / {state.sleep_time_sec:.1f}s"
        if state.eye_closed_sec > 0
        else "Eyes Open"
    )
    cv2.putText(frame, closed_txt, (20, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ear_color, 1, cv2.LINE_AA)

    # Bottom status / shortcuts bar
    mode_flags = [
        f"FPS:{state.fps:.0f}",
        f"Light:{'CLAHE' if state.low_light_active else 'Normal'}({state.brightness:.0f})",
        f"Audio:{'MUTED' if state.muted else 'ON'}",
    ]
    right_text = " | ".join(mode_flags)
    cv2.putText(frame, "[Q] Quit  [R] Recalibrate  [M] Mute  [L] Low-Light", (12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, right_text, (max(330, w - 285), h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 230, 255), 1, cv2.LINE_AA)

    return frame

