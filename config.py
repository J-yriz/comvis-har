"""Central configuration for the full-body pose tracking application.

All tuning knobs live here so they can be adjusted without touching the
detection, smoothing or rendering code. Command line flags in ``app.py``
override the values defined below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "pose_landmarker_full.task"

# Google-hosted MediaPipe pose landmarker bundle (float16, full-body 33 landmarks).
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_EXPECTED_MIN_BYTES = 1_000_000  # sanity check for a truncated download

NUM_LANDMARKS = 33


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True  # selfie view
    fourcc: str = "MJPG"  # many webcams only deliver high FPS with MJPG
    buffer_size: int = 4  # >1 avoids dropped frames on V4L2; latest frame wins
    lock_framerate: bool = True  # disable camera dynamic-framerate throttling
    warmup_frames: int = 5


@dataclass
class DetectorConfig:
    model_path: str = str(DEFAULT_MODEL_PATH)
    max_poses: int = 1
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class SmoothingConfig:
    """One Euro Filter parameters (normalized landmark coordinates, seconds)."""

    enabled: bool = True
    min_cutoff: float = 2.0
    beta: float = 2.5
    derivative_cutoff: float = 2.0
    # Ignore pathological timestamps (e.g. after the process was suspended).
    max_dt: float = 0.25
    # Freshly acquired pose after this much absence starts with clean filters.
    reset_gap: float = 0.20


@dataclass
class TrackingConfig:
    # Maximum normalized center distance for a detection to continue a track.
    max_match_distance: float = 0.45
    # Track is dropped (filters freed) after this long without a detection.
    track_timeout: float = 0.40


@dataclass
class VisualConfig:
    mode: str = "SMOOTHED"  # SMOOTHED | RAW | BOTH
    debug: bool = False
    window_name: str = "Real-Time Fullbody Pose Tracking - MediaPipe + One Euro Filter"
    min_visibility: float = 0.5


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)


# Display modes cycled with the "C" key.
VIEW_MODES = ("SMOOTHED", "RAW", "BOTH")

# Pose colors (BGR), cycled by track_id.
POSE_COLORS = (
    (80, 220, 120),
    (255, 150, 70),
    (90, 220, 255),
    (220, 130, 255),
)
