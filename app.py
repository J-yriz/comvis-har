"""Real-time 33-landmark full-body pose tracking with MediaPipe Tasks and One Euro Filter.

Run from this directory:

    conda activate handtracking
    python app.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import cv2

from config import (
    DEFAULT_MODEL_PATH,
    VIEW_MODES,
    AppConfig,
    CameraConfig,
    DetectorConfig,
    SmoothingConfig,
    TrackingConfig,
    VisualConfig,
)
from pose_tracker import PoseTracker
from visualization import FrameStats, Visualizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time MediaPipe 33-landmark full-body pose tracking."
    )
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--width", type=int, default=640, help="capture width")
    parser.add_argument("--height", type=int, default=480, help="capture height")
    parser.add_argument("--fps", type=int, default=30, help="requested camera FPS")
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="path to pose_landmarker_*.task (downloaded if missing)",
    )
    parser.add_argument(
        "--max-poses", type=int, default=1, help="maximum number of people to track"
    )
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-presence-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=0.5,
        help="landmark visibility threshold for highlight",
    )

    smoothing = parser.add_argument_group("One Euro Filter")
    smoothing.add_argument(
        "--min-cutoff",
        type=float,
        default=2.0,
        help="cutoff Hz at rest (lower = smoother/slower)",
    )
    smoothing.add_argument(
        "--beta",
        type=float,
        default=2.5,
        help="speed coefficient in Hz per (normalized units/s)",
    )
    smoothing.add_argument(
        "--derivative-cutoff",
        type=float,
        default=2.0,
        help="cutoff Hz for the speed estimate",
    )
    smoothing.add_argument(
        "--no-smoothing",
        action="store_true",
        help="start with smoothing disabled (toggle with S)",
    )

    parser.add_argument(
        "--mode",
        choices=VIEW_MODES,
        default="SMOOTHED",
        help="initial view mode (C cycles)",
    )
    parser.add_argument("--debug", action="store_true", help="start with debug HUD")
    parser.add_argument(
        "--no-mirror", action="store_true", help="do not flip the frame horizontally"
    )
    parser.add_argument(
        "--no-fps-lock",
        action="store_true",
        help="do not disable the camera's dynamic frame rate",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="do not open a window (useful for benchmarking)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after N frames (0 = run until quit)",
    )
    args = parser.parse_args(argv)
    if args.max_poses < 1:
        parser.error("--max-poses must be >= 1")
    for flag in ("min_cutoff", "derivative_cutoff"):
        if getattr(args, flag) <= 0:
            parser.error(f"--{flag.replace('_', '-')} must be > 0")
    if args.beta < 0:
        parser.error("--beta must be >= 0")
    return args


class CameraStream:
    """Grab frames on a background thread and expose only the newest one."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._condition = threading.Condition()
        self._frame: object | None = None
        self._sequence = 0
        self._running = True
        self._error: str | None = None
        self._thread = threading.Thread(
            target=self._loop, name="camera-stream", daemon=True
        )

    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                with self._condition:
                    self._error = "camera stopped delivering frames"
                    self._condition.notify_all()
                return
            with self._condition:
                self._frame = frame
                self._sequence += 1
                self._condition.notify_all()

    def read(
        self, after_sequence: int, timeout: float = 1.0
    ) -> tuple[int, object | None, str | None]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence > after_sequence or self._error is not None,
                timeout=timeout,
            )
            return self._sequence, self._frame, self._error

    def stop(self) -> None:
        self._running = False
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=2.0)


class FpsMeter:
    """FPS from real frame intervals, ignoring the first partial second."""

    def __init__(self, window: int = 45) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self, now: float | None = None) -> float:
        self._timestamps.append(time.perf_counter() if now is None else now)
        if len(self._timestamps) < 2:
            return 0.0
        span = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / span if span > 0 else 0.0


def lock_camera_framerate(index: int) -> bool:
    """Keep the webcam at its configured FPS on Linux UVC cameras."""
    if not sys.platform.startswith("linux"):
        return False
    if shutil.which("v4l2-ctl") is None:
        return False
    device = f"/dev/video{index}"
    try:
        result = subprocess.run(
            ["v4l2-ctl", "-d", device, "-c", "exposure_dynamic_framerate=0"],
            capture_output=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def open_camera(camera: CameraConfig) -> cv2.VideoCapture:
    """Open the webcam with the requested format, with a portable fallback."""
    if camera.lock_framerate:
        lock_camera_framerate(camera.index)

    attempts: list[tuple[int, int]] = []
    if sys.platform.startswith("linux"):
        attempts.append((camera.index, cv2.CAP_V4L2))
    attempts.append((camera.index, cv2.CAP_ANY))

    for index, backend in attempts:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if camera.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*camera.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera.height)
        cap.set(cv2.CAP_PROP_FPS, camera.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, camera.buffer_size)
        ok = False
        for _ in range(camera.warmup_frames):
            ok, _frame = cap.read()
        if ok:
            return cap
        cap.release()
    raise RuntimeError(
        f"Could not read frames from camera {camera.index}. Check that no other "
        "application is using it and that /dev/video* is available."
    )


def build_config(args: argparse.Namespace) -> AppConfig:
    return AppConfig(
        camera=CameraConfig(
            index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=not args.no_mirror,
            lock_framerate=not args.no_fps_lock,
        ),
        detector=DetectorConfig(
            model_path=args.model,
            max_poses=args.max_poses,
            min_detection_confidence=args.min_detection_confidence,
            min_presence_confidence=args.min_presence_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ),
        smoothing=SmoothingConfig(
            enabled=not args.no_smoothing,
            min_cutoff=args.min_cutoff,
            beta=args.beta,
            derivative_cutoff=args.derivative_cutoff,
        ),
        tracking=TrackingConfig(),
        visual=VisualConfig(
            mode=args.mode,
            debug=args.debug,
            min_visibility=args.min_visibility,
        ),
    )


def run(args: argparse.Namespace) -> int:
    config = build_config(args)
    tracker = PoseTracker(
        detector=config.detector,
        smoothing=config.smoothing,
        tracking=config.tracking,
    )
    visualizer = Visualizer(
        mode=config.visual.mode,
        debug=config.visual.debug,
        min_visibility=config.visual.min_visibility,
    )
    stats = FrameStats(
        smoothing=tracker.smoothing_enabled,
        filters=tracker.smoother.num_filters(),
    )

    cap = open_camera(config.camera)
    stream = CameraStream(cap).start()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.camera.width
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.camera.height
    capture_fps = cap.get(cv2.CAP_PROP_FPS)
    stats.width, stats.height = width, height

    print("=" * 62)
    print(" Real-time fullbody pose | MediaPipe Tasks + One Euro Filter")
    print("=" * 62)
    print(
        f" camera      : {config.camera.index} @ {width}x{height}"
        f" (driver reports {capture_fps:.0f} fps)"
    )
    print(f" model       : {config.detector.model_path}")
    print(
        f" smoothing   : {'ON' if config.smoothing.enabled else 'OFF'}"
        f"  min_cutoff={config.smoothing.min_cutoff}"
        f"  beta={config.smoothing.beta}"
        f"  derivative_cutoff={config.smoothing.derivative_cutoff}"
    )
    print(f" view mode   : {visualizer.mode}")
    print(" keys: S smoothing | R reset filters | D debug | C view | Q quit")
    print("=" * 62)

    if not args.headless:
        cv2.namedWindow(config.visual.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.visual.window_name, width, height)

    fps_meter = FpsMeter()
    frame_count = 0
    dropped_frames = 0
    skipped_frames = 0
    sequence = 0
    processing_total = 0.0
    started = time.perf_counter()

    try:
        while True:
            new_sequence, frame, error = stream.read(sequence)
            if error is not None:
                print(f"[error] {error}")
                break
            if frame is None or new_sequence == sequence:
                dropped_frames += 1
                if dropped_frames > 100:
                    print("[error] no frames received from camera")
                    break
                continue
            if sequence and new_sequence > sequence + 1:
                skipped_frames += new_sequence - sequence - 1
            sequence = new_sequence

            if config.camera.mirror:
                frame = cv2.flip(frame, 1)

            work_start = time.perf_counter()
            poses = tracker.process(frame)
            frame_count += 1

            now = time.perf_counter()
            stats.fps = fps_meter.tick(now)
            stats.frame_ms = (now - work_start) * 1000.0
            stats.poses = len(poses)
            stats.smoothing = tracker.smoothing_enabled
            stats.detection_ms = tracker.detection_ms
            stats.smoothing_ms = tracker.smoothing_ms
            stats.dropped_frames = dropped_frames + skipped_frames
            stats.filters = tracker.smoother.num_filters()

            visualizer.draw(frame, poses, stats)
            processing_total += (time.perf_counter() - work_start) * 1000.0

            if not args.headless:
                cv2.imshow(config.visual.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    tracker.set_smoothing_enabled(not tracker.smoothing_enabled)
                    print(f"[smoothing] {'ON' if tracker.smoothing_enabled else 'OFF'}")
                elif key in (ord("r"), ord("R")):
                    tracker.reset_filters()
                    print("[smoothing] filters reset")
                elif key in (ord("d"), ord("D")):
                    print(f"[debug] {'ON' if visualizer.toggle_debug() else 'OFF'}")
                elif key in (ord("c"), ord("C")):
                    print(f"[view] {visualizer.cycle_mode()}")
                try:
                    if (
                        cv2.getWindowProperty(
                            config.visual.window_name, cv2.WND_PROP_VISIBLE
                        )
                        < 1
                    ):
                        break
                except cv2.error:
                    break

            if args.max_frames and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[info] interrupted")
    finally:
        elapsed = time.perf_counter() - started
        stream.stop()
        cap.release()
        tracker.close()
        if not args.headless:
            cv2.destroyAllWindows()

    if frame_count:
        print("-" * 62)
        print(
            f" frames {frame_count} | elapsed {elapsed:.1f}s | "
            f"avg {frame_count / elapsed:.1f} fps | "
            f"avg processing {processing_total / frame_count:.2f} ms | "
            f"skipped {skipped_frames} | read failures {dropped_frames}"
        )
    return 0 if frame_count else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
