"""Graduated fatigue alert evaluation and multi-level audio alert playback."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Optional

import numpy as np
import pygame

from config import DrowsinessConfig


class AlertLevel(IntEnum):
    """Severity levels for driver fatigue and distraction."""

    NORMAL = 0
    WARNING = 1
    CRITICAL = 2


@dataclass
class AlertDecision:
    """Evaluated alert level and human-readable triggers."""

    level: AlertLevel
    reasons: list[str]
    primary_message: str


class AlertEvaluator:
    """Combines eye closure, PERCLOS, yawning, head pose, and face loss into alert levels."""

    def __init__(self, config: DrowsinessConfig) -> None:
        self.config = config
        self._nod_start: float | None = None
        self._distraction_start: float | None = None
        self._no_face_start: float | None = None

    def reset(self) -> None:
        self._nod_start = None
        self._distraction_start = None
        self._no_face_start = None

    def evaluate(
        self,
        timestamp: float,
        face_detected: bool,
        eye_closed_duration: float,
        perclos_pct: float,
        perclos_ready: bool,
        recent_yawn_count: int,
        is_yawning: bool,
        pitch: float | None,
        yaw: float | None,
    ) -> AlertDecision:
        """Compute current AlertDecision from smoothed driver metrics."""
        reasons: list[str] = []
        level = AlertLevel.NORMAL

        if not face_detected:
            self._nod_start = None
            self._distraction_start = None
            if self._no_face_start is None:
                self._no_face_start = timestamp
            no_face_sec = timestamp - self._no_face_start
            if no_face_sec >= self.config.no_face_warning_sec:
                level = AlertLevel.WARNING
                reasons.append(f"No face detected ({no_face_sec:.1f}s)")
            return AlertDecision(
                level=level,
                reasons=reasons,
                primary_message=reasons[0] if reasons else "Searching for face...",
            )

        self._no_face_start = None

        # 1. Critical: prolonged eye closure (microsleep)
        if eye_closed_duration >= self.config.sleep_time_sec:
            level = AlertLevel.CRITICAL
            reasons.append(f"Eyes closed {eye_closed_duration:.1f}s")

        # 2. Head nodding forward
        if pitch is not None and pitch >= self.config.head_pitch_nod_deg:
            if self._nod_start is None:
                self._nod_start = timestamp
            nod_dur = timestamp - self._nod_start
            if nod_dur >= self.config.head_nod_time_sec:
                nod_level = AlertLevel.CRITICAL if self.config.head_nod_triggers_alarm else AlertLevel.WARNING
                level = max(level, nod_level)
                reasons.append(f"Head nod ({pitch:.0f} deg, {nod_dur:.1f}s)")
        else:
            self._nod_start = None

        # 3. PERCLOS thresholds (warning only so opening eyes immediately stops critical alarm)
        if perclos_ready:
            if perclos_pct >= self.config.perclos_critical_pct:
                level = max(level, AlertLevel.WARNING)
                reasons.append(f"High PERCLOS ({perclos_pct:.0f}%)")
            elif perclos_pct >= self.config.perclos_warning_pct:
                level = max(level, AlertLevel.WARNING)
                reasons.append(f"Elevated PERCLOS ({perclos_pct:.0f}%)")

        # 4. Head distraction (looking away)
        if yaw is not None and abs(yaw) >= self.config.head_yaw_distraction_deg:
            if self._distraction_start is None:
                self._distraction_start = timestamp
            dist_dur = timestamp - self._distraction_start
            if dist_dur >= self.config.distraction_time_sec:
                level = max(level, AlertLevel.WARNING)
                reasons.append(f"Looking away ({dist_dur:.1f}s)")
        else:
            self._distraction_start = None

        # 5. Frequent yawns
        if recent_yawn_count >= self.config.yawn_warning_count:
            level = max(level, AlertLevel.WARNING)
            reasons.append(f"Frequent yawns ({recent_yawn_count})")
        elif is_yawning and level == AlertLevel.NORMAL:
            reasons.append("Yawning")

        if level == AlertLevel.CRITICAL:
            primary = "DROWSINESS ALERT! WAKE UP!"
        elif level == AlertLevel.WARNING:
            primary = f"WARNING: {reasons[0]}" if reasons else "FATIGUE WARNING"
        else:
            primary = "Alert & Focused"

        return AlertDecision(level=level, reasons=reasons, primary_message=primary)


def _synthesize_chime_sound() -> Optional[pygame.mixer.Sound]:
    """Generate a soft 880Hz double-beep warning sound in memory for pygame."""
    init_info = pygame.mixer.get_init()
    if not init_info:
        return None
    freq, _fmt, channels = init_info
    duration = 0.28
    t = np.linspace(0.0, duration, int(freq * duration), endpoint=False)
    # Two brief pulses with smooth fade envelope
    envelope = np.zeros_like(t)
    pulse1 = (t >= 0.0) & (t < 0.10)
    pulse2 = (t >= 0.14) & (t < 0.24)
    envelope[pulse1] = np.sin(np.pi * t[pulse1] / 0.10)
    envelope[pulse2] = np.sin(np.pi * (t[pulse2] - 0.14) / 0.10)
    wave = (0.35 * 32767.0 * envelope * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.int16)

    if channels > 1:
        wave = np.column_stack([wave] * channels)
    return pygame.mixer.Sound(buffer=wave.tobytes())


class AudioAlertManager:
    """Manages two-tier audio playback with mute toggle and graceful audio fallback."""

    def __init__(
        self,
        alarm_file: str | Path,
        mute: bool = False,
        warning_cooldown_sec: float = 6.0,
        warning_audio: bool = False,
    ) -> None:
        self.muted = mute
        self.warning_cooldown_sec = warning_cooldown_sec
        self.warning_audio = warning_audio
        self._last_warning_time: float = -1e9
        self._audio_ready = False
        self._alarm_loaded = False
        self._warning_sound: Optional[pygame.mixer.Sound] = None

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._audio_ready = True
            alarm_path = Path(alarm_file)
            if alarm_path.exists() and alarm_path.stat().st_size > 0:
                pygame.mixer.music.load(str(alarm_path))
                self._alarm_loaded = True
            self._warning_sound = _synthesize_chime_sound()
        except pygame.error:
            self._audio_ready = False

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.stop_all()
        return self.muted

    def update(self, level: AlertLevel, timestamp: float) -> None:
        if not self._audio_ready or self.muted:
            return

        if level == AlertLevel.CRITICAL:
            if self._alarm_loaded and not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)
            elif not self._alarm_loaded and self._warning_sound is not None:
                if timestamp - self._last_warning_time >= 0.8:
                    self._warning_sound.play()
                    self._last_warning_time = timestamp
        elif level == AlertLevel.WARNING:
            if self._alarm_loaded and pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
            if (
                self.warning_audio
                and self._warning_sound is not None
                and (timestamp - self._last_warning_time >= self.warning_cooldown_sec)
            ):
                self._warning_sound.play()
                self._last_warning_time = timestamp
        else:
            if self._alarm_loaded and pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

    def stop_all(self) -> None:
        if not self._audio_ready:
            return
        try:
            if self._alarm_loaded and pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
            if self._warning_sound is not None:
                self._warning_sound.stop()
        except pygame.error:
            pass

    def close(self) -> None:
        self.stop_all()
        if self._audio_ready:
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass

