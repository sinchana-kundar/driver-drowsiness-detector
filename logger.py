"""Session CSV event logger and optional critical-alert snapshot capture."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from alerts import AlertLevel


class EventLogger:
    """Logs fatigue events, calibration results, and optional snapshots to disk."""

    HEADERS = [
        "timestamp",
        "session_elapsed_sec",
        "event_type",
        "alert_level",
        "ear",
        "mar",
        "perclos_pct",
        "pitch_deg",
        "yaw_deg",
        "roll_deg",
        "detail",
    ]

    def __init__(
        self,
        log_dir: str | Path = "logs",
        save_snapshots: bool = False,
        snapshot_cooldown_sec: float = 10.0,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.save_snapshots = save_snapshots
        self.snapshot_cooldown_sec = snapshot_cooldown_sec
        self._last_snapshot_ts: float = -1e9

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.log_dir / f"session_{stamp}.csv"
        self.snapshot_dir = self.log_dir / f"snapshots_{stamp}"

        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADERS)
        self._file.flush()

    def log_event(
        self,
        session_elapsed_sec: float,
        event_type: str,
        alert_level: AlertLevel,
        ear: Optional[float] = None,
        mar: Optional[float] = None,
        perclos_pct: float = 0.0,
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
        detail: str = "",
    ) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        self._writer.writerow(
            [
                now_iso,
                f"{session_elapsed_sec:.2f}",
                event_type,
                alert_level.name,
                f"{ear:.3f}" if ear is not None else "",
                f"{mar:.3f}" if mar is not None else "",
                f"{perclos_pct:.1f}",
                f"{pitch_deg:.1f}" if pitch_deg is not None else "",
                f"{yaw_deg:.1f}" if yaw_deg is not None else "",
                f"{roll_deg:.1f}" if roll_deg is not None else "",
                detail,
            ]
        )
        self._file.flush()

    def maybe_save_snapshot(self, frame: np.ndarray, timestamp: float, tag: str = "critical") -> Optional[Path]:
        if not self.save_snapshots:
            return None
        if timestamp - self._last_snapshot_ts < self.snapshot_cooldown_sec:
            return None
        self._last_snapshot_ts = timestamp
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.snapshot_dir / f"{stamp}_{tag}.jpg"
        cv2.imwrite(str(out_path), frame)
        return out_path

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

