# Driver Drowsiness Detector

Real-time driver drowsiness and distraction detection using **OpenCV**, **MediaPipe Face Mesh**, **NumPy**, and **Pygame**.

## Features

- **3-Second Eye Closure Alarm:** Measures Eye Aspect Ratio (EAR) in real time, filters single-frame landmark jitter, triggers `alarm.wav` at 3.0 seconds of continuous eye closure, and stops immediately once eyes reopen.
- **Multi-Signal Fatigue Telemetry:**
  - **EAR** (Eye Aspect Ratio) & debounced blink counter
  - **MAR** (Mouth Aspect Ratio) & rolling-window yawn counter
  - **PERCLOS** (60-second sliding-window percentage of eye closure)
  - **3D Head Pose Estimation** (`cv2.solvePnP`) for pitch (nodding), yaw (looking away), and roll
- **Low-Light Enhancement:** Automatic LAB-channel CLAHE contrast enhancement when ambient brightness drops.
- **Optional Startup Calibration:** Press `R` (or pass `--calibrate`) to calibrate your personal open-eye EAR threshold.
- **Session Logging & Snapshots:** Records calibration, yawns, and alert transitions to `logs/session_*.csv` (and optional JPEG snapshots via `--save-snapshots`).

## Project Structure

- `driver_drowsiness.py` — Main CLI entrypoint and real-time detection loop
- `config.py` — `DrowsinessConfig` thresholds, landmark indices, and JSON config loader
- `metrics.py` — EAR, MAR, `solvePnP` head pose, PERCLOS, blink/yawn tracking, and calibration
- `alerts.py` — Alert level evaluation (`NORMAL`, `WARNING`, `CRITICAL`) and audio playback
- `detector.py` — MediaPipe Face Mesh wrapper, low-light CLAHE, and HUD renderer
- `logger.py` — CSV session logger and snapshot capture
- `camera_test.py` — Quick webcam index diagnostic script
- `tests/test_drowsiness.py` — Unit and headless integration tests

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run with default webcam:

```bash
python driver_drowsiness.py
```

Common options:

```bash
python driver_drowsiness.py --camera 1            # Use specific camera index
python driver_drowsiness.py --video clip.mp4      # Analyze a recorded video file
python driver_drowsiness.py --calibrate           # Enable startup EAR calibration
python driver_drowsiness.py --save-snapshots      # Save JPEG snapshots on critical alerts
python driver_drowsiness.py --mute                # Start muted
python driver_drowsiness.py --config config.json  # Load custom thresholds
```

### Live Controls

- `Q` — Quit
- `R` — Run / reset EAR calibration
- `M` — Mute / unmute audio
- `L` — Toggle low-light CLAHE enhancement

## Running Tests

```bash
python -m unittest discover -s tests -v
```
