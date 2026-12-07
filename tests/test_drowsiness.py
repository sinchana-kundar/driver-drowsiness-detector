"""Unit tests for driver drowsiness metrics, calibration, alerts, HUD, and logging."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from alerts import AlertDecision, AlertEvaluator, AlertLevel, AudioAlertManager
from config import DrowsinessConfig
from detector import HudState, enhance_low_light, render_hud
from driver_drowsiness import open_video_source, parse_args, run
from logger import EventLogger
from metrics import (
    BlinkAndYawnTracker,
    EarCalibrator,
    ExponentialSmoother,
    PerclosTracker,
    _FACE_MODEL_3D,
    estimate_head_pose,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)


class GeometryAndPoseTests(unittest.TestCase):
    def test_eye_aspect_ratio_open_vs_closed(self) -> None:
        open_eye = np.array([[0, 0], [2, 3], [4, 3], [6, 0], [4, -3], [2, -3]])
        closed_eye = np.array([[0, 0], [2, 0.3], [4, 0.3], [6, 0], [4, -0.3], [2, -0.3]])
        self.assertGreater(eye_aspect_ratio(open_eye), 0.8)
        self.assertLess(eye_aspect_ratio(closed_eye), 0.15)

    def test_mouth_aspect_ratio_closed_vs_yawn(self) -> None:
        closed = np.array([[0, 0], [2, 1], [5, 1], [8, 1], [10, 0], [8, -1], [5, -1], [2, -1]])
        yawn = np.array([[0, 0], [2, 4], [5, 4.5], [8, 4], [10, 0], [8, -4], [5, -4.5], [2, -4]])
        self.assertLess(mouth_aspect_ratio(closed), 0.25)
        self.assertGreater(mouth_aspect_ratio(yawn), 0.70)

    def test_head_pose_signs_and_angles(self) -> None:
        w, h = 640, 480
        cam = np.array([[float(w), 0.0, w / 2.0], [0.0, float(w), h / 2.0], [0.0, 0.0, 1.0]])
        dist = np.zeros((4, 1))
        tvec = np.array([[0.0], [0.0], [500.0]])

        def project_euler(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
            rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
            cx, sx = np.cos(rx), np.sin(rx)
            cy, sy = np.cos(ry), np.sin(ry)
            cz, sz = np.cos(rz), np.sin(rz)
            rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            rot = rot_z @ rot_y @ rot_x
            rvec, _ = cv2.Rodrigues(rot)
            pts_2d, _ = cv2.projectPoints(_FACE_MODEL_3D, rvec, tvec, cam, dist)
            return pts_2d.reshape(-1, 2)

        neutral = estimate_head_pose(project_euler(0.0, 0.0, 0.0), (h, w))
        self.assertIsNotNone(neutral)
        assert neutral is not None
        self.assertAlmostEqual(neutral[0], 0.0, delta=1.5)
        self.assertAlmostEqual(neutral[1], 0.0, delta=1.5)

        nod_down = estimate_head_pose(project_euler(25.0, 0.0, 0.0), (h, w))
        self.assertIsNotNone(nod_down)
        assert nod_down is not None
        self.assertGreater(nod_down[0], 20.0)

        turn_away = estimate_head_pose(project_euler(0.0, 32.0, 0.0), (h, w))
        self.assertIsNotNone(turn_away)
        assert turn_away is not None
        self.assertGreater(abs(turn_away[1]), 25.0)


class TrackerAndCalibrationTests(unittest.TestCase):
    def test_perclos_window_and_min_history(self) -> None:
        tracker = PerclosTracker(window_sec=10.0, min_history_sec=4.0)
        # Before min_history_sec, returns 0.0
        self.assertEqual(tracker.update(0.0, True), 0.0)
        self.assertEqual(tracker.update(2.0, True), 0.0)
        # At 4.0s -> 3/3 closed = 100%
        self.assertAlmostEqual(tracker.update(4.0, True), 100.0)
        # Slide past first sample (0.0s dropped at 11.0s)
        pct = tracker.update(11.0, False)
        # Remaining samples: (2.0, True), (4.0, True), (11.0, False) => 2/3
        self.assertAlmostEqual(pct, 200.0 / 3.0, delta=0.1)

    def test_blink_debounce_and_yawn_window(self) -> None:
        tracker = BlinkAndYawnTracker(min_blink_frames=2, max_blink_sec=0.5, yawn_min_sec=1.0, yawn_window_sec=10.0)
        # Single-frame noise should not count as a blink
        tracker.update(0.0, True, False)
        tracker.update(0.03, False, False)
        blink_done, _ = tracker.update(0.06, False, False)
        self.assertFalse(blink_done)
        self.assertEqual(tracker.blink_count, 0)

        # Valid 3-frame blink (requires 2 open frames to confirm open)
        tracker.update(1.00, True, False)
        tracker.update(1.04, True, False)
        tracker.update(1.08, True, False)
        tracker.update(1.12, False, False)
        blink_done, _ = tracker.update(1.16, False, False)
        self.assertTrue(blink_done)
        self.assertEqual(tracker.blink_count, 1)

        # Yawn lasting >= 1.0s
        tracker.update(2.0, False, True)
        _, yawn_done = tracker.update(3.1, False, True)
        self.assertTrue(yawn_done)
        self.assertEqual(tracker.yawn_count, 1)
        self.assertEqual(tracker.recent_yawn_count, 1)

        # Yawn expires from rolling window after 10s
        tracker.update(14.0, False, False)
        self.assertEqual(tracker.recent_yawn_count, 0)

    def test_3s_closure_jitter_and_reset(self) -> None:
        tracker = BlinkAndYawnTracker(open_confirm_frames=2)
        tracker.update(2.0, True, False)
        tracker.update(3.5, True, False)
        tracker.update(3.54, False, False)  # 1 noisy open frame (<0.25s)
        tracker.update(5.1, True, False)    # back to closed
        self.assertGreaterEqual(tracker.eye_closed_duration, 3.0)

        # Opening eyes for 2 frames resets closure immediately
        tracker.update(5.15, False, False)
        tracker.update(5.20, False, False)
        self.assertEqual(tracker.eye_closed_duration, 0.0)

    def test_calibrator_ignores_brief_blinks(self) -> None:
        cal = EarCalibrator(duration_sec=2.0, ear_ratio=0.75, fallback_threshold=0.20)
        t = 0.0
        for i in range(20):
            # 17 open frames around 0.30, 3 blink frames at 0.14
            ear = 0.14 if i in (5, 6, 12) else 0.30
            cal.update(t, ear, valid_pose=True)
            t += 0.11
        self.assertTrue(cal.is_done)
        self.assertIsNotNone(cal.baseline_ear)
        self.assertAlmostEqual(cal.threshold, 0.30 * 0.75, delta=0.01)

    def test_smoother(self) -> None:
        s = ExponentialSmoother(alpha=0.5)
        self.assertEqual(s.update(1.0), 1.0)
        self.assertEqual(s.update(0.0), 0.5)


class AlertAndSystemTests(unittest.TestCase):
    def test_alert_evaluator_levels(self) -> None:
        cfg = DrowsinessConfig(
            sleep_time_sec=1.5,
            head_pitch_nod_deg=18.0,
            head_nod_time_sec=1.0,
            head_yaw_distraction_deg=25.0,
            distraction_time_sec=1.5,
            perclos_warning_pct=20.0,
            perclos_critical_pct=35.0,
            yawn_warning_count=3,
            no_face_warning_sec=2.0,
        )
        ev = AlertEvaluator(cfg)

        # Normal state
        dec = ev.evaluate(0.0, True, 0.0, 5.0, True, 0, False, 0.0, 0.0)
        self.assertEqual(dec.level, AlertLevel.NORMAL)

        # Frequent yawns -> WARNING
        dec = ev.evaluate(1.0, True, 0.0, 5.0, True, 3, False, 0.0, 0.0)
        self.assertEqual(dec.level, AlertLevel.WARNING)

        # Sustained eye closure -> CRITICAL
        dec = ev.evaluate(2.0, True, 3.1, 45.0, True, 0, False, 0.0, 0.0)
        self.assertEqual(dec.level, AlertLevel.CRITICAL)

        # Opening eyes stops CRITICAL immediately even if PERCLOS remains high
        dec = ev.evaluate(2.2, True, 0.0, 45.0, True, 0, False, 0.0, 0.0)
        self.assertEqual(dec.level, AlertLevel.WARNING)

        # Sustained head nod -> WARNING by default (so only 3s eye closure triggers alarm beep)
        ev.evaluate(3.0, True, 0.0, 5.0, True, 0, False, 26.0, 0.0)
        dec = ev.evaluate(5.2, True, 0.0, 5.0, True, 0, False, 26.0, 0.0)
        self.assertEqual(dec.level, AlertLevel.WARNING)

        # Lost face -> WARNING after threshold
        ev.evaluate(6.0, False, 0.0, 0.0, False, 0, False, None, None)
        dec = ev.evaluate(8.5, False, 0.0, 0.0, False, 0, False, None, None)
        self.assertEqual(dec.level, AlertLevel.WARNING)

    def test_low_light_enhancement_and_hud(self) -> None:
        dark = np.full((480, 640, 3), 25, dtype=np.uint8)
        dark[100:200, 100:200] = 45
        enhanced, brightness, active = enhance_low_light(dark, brightness_threshold=75.0)
        self.assertTrue(active)
        self.assertLess(brightness, 75.0)
        self.assertGreater(float(enhanced.mean()), float(dark.mean()))

        state = HudState(
            face_detected=True,
            ear=0.28,
            ear_threshold=0.21,
            mar=0.20,
            mar_threshold=0.55,
            perclos_pct=8.5,
            blink_count=4,
            yawn_count=1,
            recent_yawns=1,
            pitch=2.0,
            yaw=-3.0,
            roll=1.0,
            eye_closed_sec=0.0,
            calibrating=False,
            calibration_progress=1.0,
            alert=AlertDecision(AlertLevel.NORMAL, [], "Alert & Focused"),
            fps=30.0,
            low_light_active=True,
            brightness=brightness,
            muted=False,
        )
        out = render_hud(enhanced.copy(), state)
        self.assertEqual(out.shape, (480, 640, 3))

    def test_config_roundtrip_and_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg = DrowsinessConfig(ear_threshold=0.23, sleep_time_sec=2.2)
            cfg.to_json(cfg_path)
            loaded = DrowsinessConfig.from_json(cfg_path)
            self.assertEqual(loaded.ear_threshold, 0.23)
            self.assertEqual(loaded.sleep_time_sec, 2.2)

            logger = EventLogger(log_dir=tmp)
            logger.log_event(1.5, "TEST_EVENT", AlertLevel.WARNING, ear=0.19, mar=0.60, perclos_pct=24.0, detail="ok")
            logger.close()
            with logger.csv_path.open(encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][2], "TEST_EVENT")

    def test_audio_manager_and_headless_video_run(self) -> None:
        audio = AudioAlertManager("alarm.wav", mute=False)
        try:
            audio.update(AlertLevel.WARNING, 10.0)
            audio.update(AlertLevel.NORMAL, 10.5)
            self.assertTrue(audio.toggle_mute())
        finally:
            audio.close()

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "test.avi"
            cfg_path = Path(tmp) / "cfg.json"
            log_dir = Path(tmp) / "logs"

            fourcc = cv2.VideoWriter.fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (320, 240))
            self.assertTrue(writer.isOpened())
            blank = np.full((240, 320, 3), 40, dtype=np.uint8)
            for _ in range(5):
                writer.write(blank)
            writer.release()

            DrowsinessConfig(log_dir=str(log_dir), no_face_warning_sec=0.1).to_json(cfg_path)
            args = parse_args(["--config", str(cfg_path), "--video", str(video_path), "--headless", "--mute"])
            exit_code = run(args)
            self.assertEqual(exit_code, 0)
            csv_files = list(log_dir.glob("session_*.csv"))
            self.assertEqual(len(csv_files), 1)

    def test_open_video_source_skips_unreadable_camera(self) -> None:
        bad_cap = mock.MagicMock()
        bad_cap.isOpened.return_value = True
        bad_cap.read.return_value = (False, None)

        good_cap = mock.MagicMock()
        good_cap.isOpened.return_value = True
        good_cap.read.return_value = (True, np.zeros((10, 10, 3), dtype=np.uint8))

        with mock.patch("driver_drowsiness.cv2.VideoCapture", side_effect=[bad_cap, good_cap]):
            cfg = DrowsinessConfig(camera_indices=(0,))
            cap = open_video_source(cfg, camera_override=None, video_path=None)
            self.assertIs(cap, good_cap)
            bad_cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
