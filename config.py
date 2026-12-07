"""Configuration, landmark indices, and CLI/JSON settings for driver drowsiness detection."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# MediaPipe Face Mesh landmark indices
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Inner mouth landmarks for Mouth Aspect Ratio (MAR):
# [left_corner, top_left, top_center, top_right, right_corner, bottom_right, bottom_center, bottom_left]
MOUTH_INNER_INDICES = [78, 81, 13, 311, 308, 402, 14, 178]

# 6 canonical facial landmarks for PnP head pose estimation:
# [nose_tip, chin, left_eye_outer, right_eye_outer, left_mouth_corner, right_mouth_corner]
HEAD_POSE_INDICES = [1, 152, 33, 263, 61, 291]


@dataclass
class DrowsinessConfig:
    """Runtime thresholds and feature settings."""

    # Camera / input
    camera_indices: tuple[int, ...] = (0, 1, 2)
    frame_width: int = 640
    frame_height: int = 480
    alarm_file: str = "alarm.wav"

    # Eye Aspect Ratio (EAR) & calibration
    ear_threshold: float = 0.21
    enable_calibration: bool = False
    calibration_seconds: float = 2.5
    calibration_ear_ratio: float = 0.80
    ear_min_clamp: float = 0.18
    ear_max_clamp: float = 0.30
    sleep_time_sec: float = 3.0

    # Blink & PERCLOS
    min_blink_frames: int = 2
    open_confirm_frames: int = 2
    max_blink_sec: float = 0.6
    perclos_window_sec: float = 60.0
    perclos_min_history_sec: float = 10.0
    perclos_warning_pct: float = 22.0
    perclos_critical_pct: float = 38.0

    # Yawn (MAR)
    mar_threshold: float = 0.55
    yawn_min_sec: float = 1.0
    yawn_window_sec: float = 180.0
    yawn_warning_count: int = 3

    # Head pose (degrees)
    head_pitch_nod_deg: float = 25.0
    head_nod_time_sec: float = 2.0
    head_yaw_distraction_deg: float = 30.0
    distraction_time_sec: float = 2.5

    # Face tracking loss
    no_face_warning_sec: float = 2.0

    # Signal smoothing & image enhancement
    ema_alpha: float = 0.70
    auto_low_light: bool = True
    low_light_brightness_threshold: float = 75.0

    # Logging & alerts
    log_dir: str = "logs"
    save_snapshots: bool = False
    mute_audio: bool = False
    warning_audio: bool = False
    head_nod_triggers_alarm: bool = False
    warning_cooldown_sec: float = 6.0

    @classmethod
    def from_json(cls, path: str | Path) -> DrowsinessConfig:
        """Load configuration from a JSON file, falling back to defaults for omitted keys."""
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {}
        for key, value in raw.items():
            if key in valid_fields:
                if key == "camera_indices" and isinstance(value, list):
                    value = tuple(int(v) for v in value)
                filtered[key] = value
        return cls(**filtered)

    def to_json(self, path: str | Path) -> None:
        """Persist configuration to JSON."""
        data = asdict(self)
        data["camera_indices"] = list(self.camera_indices)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

