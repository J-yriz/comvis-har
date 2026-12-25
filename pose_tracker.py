"""MediaPipe Tasks pose landmarker wrapper with identity-stable tracking.

Detects 33 full-body landmarks per pose and applies a per-track One Euro Filter
bank so each tracked person keeps independent filter state without jumps when
reacquired.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (
    MODEL_EXPECTED_MIN_BYTES,
    MODEL_URL,
    NUM_LANDMARKS,
    DetectorConfig,
    SmoothingConfig,
    TrackingConfig,
)
from filters import LandmarkSmoother

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import RunningMode


def ensure_model(path: str | Path, url: str = MODEL_URL, quiet: bool = False) -> Path:
    """Download the MediaPipe task bundle if it is missing or truncated."""
    path = Path(path)
    if path.is_file() and path.stat().st_size >= MODEL_EXPECTED_MIN_BYTES:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".part")
    if not quiet:
        print(f"[model] downloading pose landmarker -> {path}")
    try:
        urllib.request.urlretrieve(url, tmp_path)
    except Exception as exc:  # noqa: BLE001 - surface a helpful message
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the model from {url}. Download it manually "
            f"and place it at {path}."
        ) from exc
    if tmp_path.stat().st_size < MODEL_EXPECTED_MIN_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded model looks truncated: {path}")
    tmp_path.replace(path)
    if not quiet:
        print(f"[model] saved {path.stat().st_size / 1e6:.1f} MB to {path}")
    return path


@dataclass(slots=True)
class Detection:
    """One pose as returned by MediaPipe for a single frame."""

    landmarks: np.ndarray  # (33, 3) normalized x, y, z
    visibility: np.ndarray  # (33,) visibility in [0, 1]
    score: float
    center: np.ndarray  # (2,) normalized
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 normalized


@dataclass(slots=True)
class TrackedPose:
    """A detection attached to a persistent track, with smoothed coordinates."""

    track_id: int
    score: float
    raw: np.ndarray
    smoothed: np.ndarray
    visibility: np.ndarray
    center: np.ndarray
    bbox: tuple[float, float, float, float]
    age: float = 0.0
    reacquired: bool = False


@dataclass
class _Track:
    track_id: int
    last_center: np.ndarray
    last_seen: float
    created_at: float
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def build_detection(landmarks: np.ndarray, visibility: np.ndarray) -> Detection:
    points = landmarks[:, :2]
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return Detection(
        landmarks=np.ascontiguousarray(landmarks, dtype=np.float64),
        visibility=np.ascontiguousarray(visibility, dtype=np.float64),
        score=float(visibility.mean()),
        center=points.mean(axis=0),
        bbox=(float(x0), float(y0), float(x1), float(y1)),
    )


def match_detections(
    tracks: dict[int, _Track],
    detections: list[Detection],
    max_distance: float,
) -> tuple[dict[int, int], list[int], list[int]]:
    """Greedy nearest-center matching between active tracks and detections."""
    candidates: list[tuple[float, int, int]] = []
    for track_id, track in tracks.items():
        for det_index, det in enumerate(detections):
            distance = float(np.linalg.norm(track.last_center - det.center))
            if distance <= max_distance:
                candidates.append((distance, track_id, det_index))

    candidates.sort(key=lambda item: item[0])
    assigned_tracks: dict[int, int] = {}
    used_detections: set[int] = set()
    for _distance, track_id, det_index in candidates:
        if track_id in assigned_tracks or det_index in used_detections:
            continue
        assigned_tracks[track_id] = det_index
        used_detections.add(det_index)

    unmatched_tracks = [tid for tid in tracks if tid not in assigned_tracks]
    unmatched_detections = [
        i for i in range(len(detections)) if i not in used_detections
    ]
    return assigned_tracks, unmatched_tracks, unmatched_detections


class PoseTracker:
    def __init__(
        self,
        detector: DetectorConfig | None = None,
        smoothing: SmoothingConfig | None = None,
        tracking: TrackingConfig | None = None,
        quiet: bool = False,
    ) -> None:
        self.detector_config = detector or DetectorConfig()
        self.smoothing_config = smoothing or SmoothingConfig()
        self.tracking_config = tracking or TrackingConfig()

        model_path = ensure_model(self.detector_config.model_path, quiet=quiet)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=self.detector_config.max_poses,
            min_pose_detection_confidence=(
                self.detector_config.min_detection_confidence
            ),
            min_pose_presence_confidence=(self.detector_config.min_presence_confidence),
            min_tracking_confidence=self.detector_config.min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._smoother = LandmarkSmoother(
            self.smoothing_config.min_cutoff,
            self.smoothing_config.beta,
            self.smoothing_config.derivative_cutoff,
            num_landmarks=NUM_LANDMARKS,
        )

        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._clock_origin = time.perf_counter()
        self._last_timestamp_ms = -1
        self._last_frame_time: float | None = None

        self.detection_ms = 0.0
        self.smoothing_ms = 0.0
        self.timestamp_ms = 0

    @property
    def smoother(self) -> LandmarkSmoother:
        return self._smoother

    @property
    def smoothing_enabled(self) -> bool:
        return self.smoothing_config.enabled

    def set_smoothing_enabled(self, enabled: bool) -> None:
        self.smoothing_config.enabled = bool(enabled)
        if enabled:
            self._smoother.reset()

    def set_smoothing_parameters(
        self, min_cutoff: float, beta: float, derivative_cutoff: float
    ) -> None:
        self.smoothing_config.min_cutoff = float(min_cutoff)
        self.smoothing_config.beta = float(beta)
        self.smoothing_config.derivative_cutoff = float(derivative_cutoff)
        self._smoother.set_parameters(min_cutoff, beta, derivative_cutoff)

    def reset_filters(self) -> None:
        self._smoother.reset()

    def close(self) -> None:
        self._smoother.clear()
        self._tracks.clear()
        self._landmarker.close()

    def process(
        self, frame_bgr: np.ndarray, timestamp_ms: int | None = None
    ) -> list[TrackedPose]:
        now = time.perf_counter()
        if timestamp_ms is None:
            timestamp_ms = int((now - self._clock_origin) * 1000.0)
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        self.timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        self.detection_ms = (time.perf_counter() - t0) * 1000.0

        detections = self._parse_result(result)
        frame_dt = (
            now - self._last_frame_time if self._last_frame_time is not None else 0.0
        )
        self._last_frame_time = now
        return self._update(detections, now, frame_dt)

    def _parse_result(self, result) -> list[Detection]:
        detections: list[Detection] = []
        if not result.pose_landmarks:
            return detections
        for pose in result.pose_landmarks:
            landmarks = np.array([(lm.x, lm.y, lm.z) for lm in pose], dtype=np.float64)
            visibility = np.array(
                [1.0 if lm.visibility is None else float(lm.visibility) for lm in pose],
                dtype=np.float64,
            )
            detections.append(build_detection(landmarks, visibility))
        return detections

    def _update(
        self, detections: list[Detection], now: float, frame_dt: float
    ) -> list[TrackedPose]:
        cfg = self.tracking_config
        assignments, unmatched_tracks, unmatched_detections = match_detections(
            self._tracks,
            detections,
            cfg.max_match_distance,
        )

        for track_id in unmatched_tracks:
            track = self._tracks[track_id]
            if now - track.last_seen > cfg.track_timeout:
                self._smoother.drop(track_id)
                del self._tracks[track_id]

        smoothed_cache: dict[int, np.ndarray] = {}
        reset_ids: set[int] = set()

        t0 = time.perf_counter()
        for track_id, det_index in assignments.items():
            track = self._tracks[track_id]
            det = detections[det_index]
            gap = now - track.last_seen
            reset = gap > max(self.smoothing_config.reset_gap, 1.5 * frame_dt)
            if reset:
                reset_ids.add(track_id)

            track.last_center = det.center
            track.last_bbox = det.bbox
            track.last_seen = now

            dt = gap if gap > 0.0 else frame_dt
            dt = min(max(dt, 1.0 / 240.0), self.smoothing_config.max_dt)
            if self.smoothing_config.enabled:
                smoothed = self._smoother.smooth(track_id, det.landmarks, dt, reset)
            else:
                smoothed = det.landmarks.copy()
            smoothed_cache[track_id] = smoothed
        self.smoothing_ms = (time.perf_counter() - t0) * 1000.0

        for det_index in unmatched_detections:
            det = detections[det_index]
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = _Track(
                track_id=track_id,
                last_center=det.center,
                last_seen=now,
                created_at=now,
                last_bbox=det.bbox,
            )
            self._smoother.drop(track_id)
            if self.smoothing_config.enabled:
                smoothed = self._smoother.smooth(
                    track_id, det.landmarks, 1.0 / 60.0, True
                )
            else:
                smoothed = det.landmarks.copy()
            assignments[track_id] = det_index
            smoothed_cache[track_id] = smoothed

        poses: list[TrackedPose] = []
        for track_id, det_index in assignments.items():
            det = detections[det_index]
            track = self._tracks[track_id]
            poses.append(
                TrackedPose(
                    track_id=track_id,
                    score=det.score,
                    raw=det.landmarks,
                    smoothed=smoothed_cache[track_id],
                    visibility=det.visibility,
                    center=det.center,
                    bbox=track.last_bbox,
                    age=now - track.created_at,
                    reacquired=track_id in reset_ids,
                )
            )
        poses.sort(key=lambda pose: pose.track_id)
        return poses
