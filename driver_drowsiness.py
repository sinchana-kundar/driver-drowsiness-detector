"""Real-time Driver Drowsiness & Fatigue Detection System."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

from alerts import AlertDecision, AlertEvaluator, AlertLevel, AudioAlertManager
from config import DrowsinessConfig
from detector import FaceFeatureExtractor, HudState, enhance_low_light, render_hud
from logger import EventLogger
from metrics import (
    BlinkAndYawnTracker,
    EarCalibrator,
    ExponentialSmoother,
    PerclosTracker,
    estimate_head_pose,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced Driver Drowsiness Detection System")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--camera", type=int, default=None, help="Specific camera index to open")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path instead of webcam")
    parser.add_argument("--calibrate", action="store_true", help="Enable startup EAR baseline calibration")
    parser.add_argument("--no-calibration", action="store_true", help="Skip startup EAR baseline calibration")
    parser.add_argument("--save-snapshots", action="store_true", help="Save JPEG snapshots on critical alerts")
    parser.add_argument("--mute", action="store_true", help="Start with audio alerts muted")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV display window")
    return parser.parse_args(argv)


def _try_open_camera(
    idx: int,
    backend: Optional[int],
    width: int,
    height: int,
    warmup_reads: int = 5,
) -> Optional[cv2.VideoCapture]:
    """Open a camera index+backend and verify it actually delivers frames."""
    cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    for _ in range(warmup_reads):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return cap
        time.sleep(0.05)

    cap.release()
    return None


def open_video_source(config: DrowsinessConfig, camera_override: Optional[int], video_path: Optional[str]) -> cv2.VideoCapture:
    """Open either a video file or the first working webcam that delivers valid frames."""
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        return cap

    indices = (camera_override,) if camera_override is not None else config.camera_indices
    if sys.platform.startswith("win"):
        backends: tuple[tuple[Optional[int], str], ...] = (
            (None, "default"),
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "MediaFoundation"),
        )
    else:
        backends = ((None, "default"),)

    for idx in indices:
        for backend, label in backends:
            cap = _try_open_camera(idx, backend, config.frame_width, config.frame_height)
            if cap is not None:
                print(f"Camera opened at index {idx} ({label})")
                return cap

    raise RuntimeError(
        f"No working camera detected on indices {indices}. "
        "Close any other app using the webcam (Zoom, Teams, Camera app), "
        "check Windows Settings -> Privacy & security -> Camera, or pass --camera <index>."
    )


def run(args: argparse.Namespace) -> int:
    if args.config:
        config = DrowsinessConfig.from_json(args.config)
    else:
        default_cfg = Path("config.json")
        config = DrowsinessConfig.from_json(default_cfg) if default_cfg.exists() else DrowsinessConfig()

    if args.calibrate:
        config.enable_calibration = True
    if args.no_calibration:
        config.enable_calibration = False
    if args.save_snapshots:
        config.save_snapshots = True
    if args.mute:
        config.mute_audio = True

    cap = open_video_source(config, args.camera, args.video)
    extractor = FaceFeatureExtractor()
    audio = AudioAlertManager(
        alarm_file=config.alarm_file,
        mute=config.mute_audio,
        warning_cooldown_sec=config.warning_cooldown_sec,
        warning_audio=config.warning_audio,
    )
    logger = EventLogger(log_dir=config.log_dir, save_snapshots=config.save_snapshots)

    ear_smoother = ExponentialSmoother(alpha=config.ema_alpha)
    mar_smoother = ExponentialSmoother(alpha=config.ema_alpha)
    pitch_smoother = ExponentialSmoother(alpha=config.ema_alpha)
    yaw_smoother = ExponentialSmoother(alpha=config.ema_alpha)

    calibrator = EarCalibrator(
        duration_sec=config.calibration_seconds,
        ear_ratio=config.calibration_ear_ratio,
        min_clamp=config.ear_min_clamp,
        max_clamp=config.ear_max_clamp,
        fallback_threshold=config.ear_threshold,
        enabled=config.enable_calibration,
    )
    perclos = PerclosTracker(
        window_sec=config.perclos_window_sec,
        min_history_sec=config.perclos_min_history_sec,
    )
    blink_yawn = BlinkAndYawnTracker(
        min_blink_frames=config.min_blink_frames,
        open_confirm_frames=config.open_confirm_frames,
        max_blink_sec=config.max_blink_sec,
        yawn_min_sec=config.yawn_min_sec,
        yawn_window_sec=config.yawn_window_sec,
    )
    evaluator = AlertEvaluator(config)

    session_start = time.monotonic()
    prev_frame_ts = session_start
    fps_smoother = ExponentialSmoother(alpha=0.2)
    last_alert_level = AlertLevel.NORMAL
    logged_calibration = not config.enable_calibration
    low_light_enabled = config.auto_low_light
    is_webcam = args.video is None

    logger.log_event(
        session_elapsed_sec=0.0,
        event_type="SESSION_START",
        alert_level=AlertLevel.NORMAL,
        detail=f"calibration={config.enable_calibration}",
    )

    failed_reads = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                if not is_webcam:
                    break
                failed_reads += 1
                if failed_reads >= 15:
                    print("Camera stopped delivering frames. Exiting.")
                    break
                time.sleep(0.02)
                continue
            failed_reads = 0

            if is_webcam:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = max(now - prev_frame_ts, 1e-4)
            prev_frame_ts = now
            fps = fps_smoother.update(1.0 / dt)
            session_elapsed = now - session_start

            if low_light_enabled:
                proc_frame, brightness, low_light_active = enhance_low_light(
                    frame, config.low_light_brightness_threshold
                )
            else:
                proc_frame = frame
                brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
                low_light_active = False

            landmarks = extractor.extract(proc_frame)

            ear = 0.0
            mar = 0.0
            pitch: Optional[float] = None
            yaw: Optional[float] = None
            roll: Optional[float] = None
            cal_progress = 1.0 if calibrator.is_done else 0.0

            if landmarks is not None:
                raw_ear = (
                    eye_aspect_ratio(landmarks.left_eye) + eye_aspect_ratio(landmarks.right_eye)
                ) / 2.0
                raw_mar = mouth_aspect_ratio(landmarks.mouth_inner)
                ear = ear_smoother.update(raw_ear)
                mar = mar_smoother.update(raw_mar)

                pose = estimate_head_pose(landmarks.pose_points, proc_frame.shape[:2])
                if pose is not None:
                    raw_pitch, raw_yaw, roll = pose
                    pitch = pitch_smoother.update(raw_pitch)
                    yaw = yaw_smoother.update(raw_yaw)

                if not calibrator.is_done:
                    valid_pose = (
                        pitch is None
                        or (abs(pitch) < config.head_pitch_nod_deg and abs(yaw or 0.0) < config.head_yaw_distraction_deg)
                    )
                    cal_progress = calibrator.update(now, ear, valid_pose=valid_pose)
                    if calibrator.is_done and not logged_calibration:
                        logged_calibration = True
                        logger.log_event(
                            session_elapsed_sec=session_elapsed,
                            event_type="CALIBRATION_DONE",
                            alert_level=AlertLevel.NORMAL,
                            ear=calibrator.baseline_ear,
                            detail=f"threshold={calibrator.threshold:.3f}",
                        )
                    alert_decision = AlertDecision(
                        level=AlertLevel.NORMAL,
                        reasons=[],
                        primary_message="Calibrating...",
                    )
                    perclos_pct = 0.0
                else:
                    eyes_closed = raw_ear < calibrator.threshold
                    mouth_open = mar >= config.mar_threshold
                    _blink_done, yawn_done = blink_yawn.update(now, eyes_closed, mouth_open)
                    perclos_pct = perclos.update(now, eyes_closed)

                    alert_decision = evaluator.evaluate(
                        timestamp=now,
                        face_detected=True,
                        eye_closed_duration=blink_yawn.eye_closed_duration,
                        perclos_pct=perclos_pct,
                        perclos_ready=perclos.has_sufficient_history(),
                        recent_yawn_count=blink_yawn.recent_yawn_count,
                        is_yawning=blink_yawn.is_yawning,
                        pitch=pitch,
                        yaw=yaw,
                    )

                    if yawn_done:
                        logger.log_event(
                            session_elapsed_sec=session_elapsed,
                            event_type="YAWN",
                            alert_level=alert_decision.level,
                            ear=ear,
                            mar=mar,
                            perclos_pct=perclos_pct,
                            pitch_deg=pitch,
                            yaw_deg=yaw,
                            roll_deg=roll,
                            detail=f"total_yawns={blink_yawn.yawn_count}",
                        )
            else:
                blink_yawn.clear_active_closures()
                perclos_pct = perclos.percentage()
                alert_decision = evaluator.evaluate(
                    timestamp=now,
                    face_detected=False,
                    eye_closed_duration=0.0,
                    perclos_pct=perclos_pct,
                    perclos_ready=perclos.has_sufficient_history(),
                    recent_yawn_count=blink_yawn.recent_yawn_count,
                    is_yawning=False,
                    pitch=None,
                    yaw=None,
                )

            audio.update(alert_decision.level, now)

            if alert_decision.level != last_alert_level:
                logger.log_event(
                    session_elapsed_sec=session_elapsed,
                    event_type="ALERT_STATE_CHANGE",
                    alert_level=alert_decision.level,
                    ear=ear if landmarks is not None else None,
                    mar=mar if landmarks is not None else None,
                    perclos_pct=perclos_pct,
                    pitch_deg=pitch,
                    yaw_deg=yaw,
                    roll_deg=roll,
                    detail="; ".join(alert_decision.reasons) or alert_decision.primary_message,
                )
                last_alert_level = alert_decision.level

            if alert_decision.level == AlertLevel.CRITICAL:
                logger.maybe_save_snapshot(proc_frame, now)

            if not args.headless:
                hud_state = HudState(
                    face_detected=landmarks is not None,
                    ear=ear,
                    ear_threshold=calibrator.threshold,
                    mar=mar,
                    mar_threshold=config.mar_threshold,
                    perclos_pct=perclos_pct,
                    blink_count=blink_yawn.blink_count,
                    yawn_count=blink_yawn.yawn_count,
                    recent_yawns=blink_yawn.recent_yawn_count,
                    pitch=pitch,
                    yaw=yaw,
                    roll=roll,
                    eye_closed_sec=blink_yawn.eye_closed_duration,
                    calibrating=not calibrator.is_done,
                    calibration_progress=cal_progress,
                    alert=alert_decision,
                    fps=fps,
                    low_light_active=low_light_active,
                    brightness=brightness,
                    muted=audio.muted,
                    sleep_time_sec=config.sleep_time_sec,
                )
                display_frame = render_hud(proc_frame, hud_state, landmarks)
                cv2.imshow("Driver Drowsiness Detection System", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    calibrator.enabled = True
                    calibrator.reset()
                    logged_calibration = False
                    perclos.reset()
                    evaluator.reset()
                    audio.stop_all()
                elif key == ord("m"):
                    audio.toggle_mute()
                elif key == ord("l"):
                    low_light_enabled = not low_light_enabled
    finally:
        logger.log_event(
            session_elapsed_sec=time.monotonic() - session_start,
            event_type="SESSION_END",
            alert_level=AlertLevel.NORMAL,
            detail=f"blinks={blink_yawn.blink_count}; yawns={blink_yawn.yawn_count}",
        )
        audio.close()
        extractor.close()
        logger.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"Session log saved to {logger.csv_path}")
    return 0


def main() -> None:
    args = parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
