# comvis-har — Real-Time 33-Landmark Full-Body Pose Tracking

Real-time full-body pose tracking pipeline built with **MediaPipe Tasks (`PoseLandmarker`)**, **One Euro Filter** smoothing, and **OpenCV** visualization. This serves as the pose-estimation foundation for a Human Activity Recognition (HAR) computer vision project, adapted from the 21-landmark hand tracking architecture in `mediapipe21`.

## Features

- **33-Landmark Full-Body Detection**: Uses MediaPipe Tasks `PoseLandmarker` in `RunningMode.VIDEO` (`pose_landmarker_full.task`) for temporally coherent full-body `(x, y, z)` coordinates and per-landmark `visibility` scores.
- **Adaptive One Euro Filter Smoothing**: Applies 99 independent scalar filters (`33 landmarks x 3 axes`) per tracked person to suppress rest jitter while staying responsive during fast movement.
- **Identity-Stable Track Matching**: Matches pose detections across frames by normalized center distance and resets filters when a person re-enters after a gap, preventing trajectory jumps.
- **Low-Latency Webcam Capture**: Runs camera capture on a dedicated thread, drops stale frames, and locks Linux UVC dynamic framerate (`exposure_dynamic_framerate=0`) when `v4l2-ctl` is available.
- **Interactive Visualization & HUD**: Supports `SMOOTHED`, `RAW`, and `BOTH` overlay modes, visibility-aware skeleton rendering, and a live debug timing HUD.
- **Automatic Model Download**: Downloads `pose_landmarker_full.task` (~9.4 MB) into `models/` on first run if missing.

## Project Structure

```text
comvis-har/
├── app.py                  # Entry point, threaded webcam capture, keyboard controls
├── config.py               # Camera, detector, smoothing, tracking, and visual config
├── pose_tracker.py         # PoseLandmarker wrapper, track matching, model downloader
├── visualization.py        # 33-landmark skeleton renderer and HUD
├── filters/
│   ├── __init__.py
│   ├── one_euro_filter.py  # Scalar adaptive One Euro Filter
│   └── landmark_smoother.py# 33x3 filter bank per track
├── models/                 # Auto-downloaded .task model directory
├── environment.yml         # Conda environment definition (har)
└── requirements.txt        # Verified package pins (Python 3.11)
```

## Setup

Using Conda (`Python 3.11`):

```bash
conda env create -f environment.yml
conda activate har
```

Or manually:

```bash
conda create -n har python=3.11 -y
conda activate har
python -m pip install -r requirements.txt
```

> **Note:** Verified with `mediapipe==0.10.21`, `opencv-python==4.11.0.86`, and `numpy==1.26.4`.

## Usage

Run live camera tracking:

```bash
conda activate har
python app.py
```

Useful CLI options:

```bash
# Higher resolution or alternate camera
python app.py --camera 1 --width 1280 --height 720 --fps 30

# Compare raw vs smoothed skeletons with debug HUD
python app.py --mode BOTH --debug

# Track multiple people
python app.py --max-poses 2

# Benchmark without GUI window
python app.py --headless --max-frames 30
```

### Keyboard Controls

| Key | Action |
|---|---|
| `S` | Toggle One Euro Filter smoothing on/off |
| `R` | Reset all active filter banks |
| `D` | Toggle debug bounding box, timings, and frame graph |
| `C` | Cycle view mode (`SMOOTHED` -> `RAW` -> `BOTH`) |
| `Q` / `Esc` | Quit |
