"""OpenCV drawing for 33-landmark full-body pose skeletons and the HUD."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from config import POSE_COLORS, VIEW_MODES
from pose_tracker import TrackedPose

# MediaPipe Pose topology (33 landmarks).
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (29, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    (30, 32),
)
BODY_KEYPOINTS = frozenset((11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28))

RAW_COLOR = (160, 160, 160)
LOW_VIS_COLOR = (110, 110, 110)
TEXT_COLOR = (238, 238, 238)
MUTED_COLOR = (170, 178, 188)
ACCENT_COLOR = (90, 220, 255)


@dataclass
class FrameStats:
    fps: float = 0.0
    frame_ms: float = 0.0
    detection_ms: float = 0.0
    smoothing_ms: float = 0.0
    render_ms: float = 0.0
    poses: int = 0
    smoothing: bool = True
    mode: str = "SMOOTHED"
    debug: bool = False
    width: int = 0
    height: int = 0
    filters: int = 0
    dropped_frames: int = 0


def landmarks_to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalized landmarks to clamped integer pixel coordinates."""
    pixels = np.empty((landmarks.shape[0], 2), dtype=np.int32)
    pixels[:, 0] = np.clip(landmarks[:, 0] * width, 0, width - 1).astype(np.int32)
    pixels[:, 1] = np.clip(landmarks[:, 1] * height, 0, height - 1).astype(np.int32)
    return pixels


def bbox_to_pixels(
    bbox: tuple[float, float, float, float], width: int, height: int, pad: float = 0.03
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    px0 = int(np.clip((x0 - pad) * width, 0, width - 1))
    py0 = int(np.clip((y0 - pad) * height, 0, height - 1))
    px1 = int(np.clip((x1 + pad) * width, 0, width - 1))
    py1 = int(np.clip((y1 + pad) * height, 0, height - 1))
    return px0, py0, px1, py1


def pose_color(track_id: int) -> tuple[int, int, int]:
    return POSE_COLORS[(track_id - 1) % len(POSE_COLORS)]


class Visualizer:
    def __init__(
        self,
        mode: str = "SMOOTHED",
        debug: bool = False,
        min_visibility: float = 0.5,
    ) -> None:
        self.mode = mode if mode in VIEW_MODES else "SMOOTHED"
        self.debug = debug
        self.min_visibility = float(min_visibility)
        self._frame_history: deque[float] = deque(maxlen=120)

    def cycle_mode(self) -> str:
        index = (VIEW_MODES.index(self.mode) + 1) % len(VIEW_MODES)
        self.mode = VIEW_MODES[index]
        return self.mode

    def set_mode(self, mode: str) -> str:
        if mode in VIEW_MODES:
            self.mode = mode
        return self.mode

    def toggle_debug(self) -> bool:
        self.debug = not self.debug
        return self.debug

    def draw(
        self,
        frame: np.ndarray,
        poses: list[TrackedPose],
        stats: FrameStats,
    ) -> np.ndarray:
        stats.render_ms = 0.0
        start = cv2.getTickCount()

        height, width = frame.shape[:2]
        self._frame_history.append(stats.frame_ms)
        for pose in poses:
            self._draw_pose(frame, pose, width, height)

        stats.mode = self.mode
        stats.debug = self.debug
        self._draw_hud(frame, stats, poses)
        stats.render_ms = (cv2.getTickCount() - start) / cv2.getTickFrequency() * 1000.0
        return frame

    def _draw_pose(
        self, frame: np.ndarray, pose: TrackedPose, width: int, height: int
    ) -> None:
        color = pose_color(pose.track_id)
        raw = landmarks_to_pixels(pose.raw, width, height)
        smooth = landmarks_to_pixels(pose.smoothed, width, height)

        show_raw = self.mode in ("RAW", "BOTH")
        show_smooth = self.mode in ("SMOOTHED", "BOTH")

        if show_raw:
            self._draw_skeleton(frame, raw, pose.visibility, RAW_COLOR, 1, 2)
        if show_smooth:
            self._draw_skeleton(frame, smooth, pose.visibility, color, 2, 4)

        if self.debug:
            x0, y0, x1, y1 = bbox_to_pixels(pose.bbox, width, height)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
            label = f"Pose #{pose.track_id} vis {pose.score:.2f}"
            cv2.putText(
                frame,
                label,
                (x0 + 2, max(14, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.circle(
                frame,
                (int(pose.center[0] * width), int(pose.center[1] * height)),
                3,
                color,
                -1,
                cv2.LINE_AA,
            )

    def _draw_skeleton(
        self,
        frame: np.ndarray,
        points: np.ndarray,
        visibility: np.ndarray,
        color: tuple[int, int, int],
        thickness: int,
        joint_radius: int,
    ) -> None:
        vis = visibility >= self.min_visibility
        for start, end in POSE_CONNECTIONS:
            edge_color = color if (vis[start] and vis[end]) else LOW_VIS_COLOR
            edge_thickness = thickness if (vis[start] and vis[end]) else 1
            cv2.line(
                frame,
                tuple(points[start]),
                tuple(points[end]),
                edge_color,
                edge_thickness,
                cv2.LINE_AA,
            )
        for index, point in enumerate(points):
            is_visible = bool(vis[index])
            radius = joint_radius + (1 if index in BODY_KEYPOINTS else 0)
            if not is_visible:
                radius = max(1, joint_radius - 1)
            dot_color = color if is_visible else LOW_VIS_COLOR
            cv2.circle(frame, tuple(point), radius, dot_color, -1, cv2.LINE_AA)
            if is_visible and radius > 3:
                cv2.circle(frame, tuple(point), radius, (25, 25, 25), 1, cv2.LINE_AA)

    def _draw_hud(
        self, frame: np.ndarray, stats: FrameStats, poses: list[TrackedPose]
    ) -> None:
        height, _width = frame.shape[:2]
        lines: list[tuple[str, tuple[int, int, int], float]] = []

        fps_color = (
            (120, 255, 140)
            if stats.fps >= 28
            else (80, 210, 255)
            if stats.fps >= 20
            else (90, 110, 255)
        )
        lines.append((f"FPS {stats.fps:5.1f}", fps_color, 0.62))
        lines.append(
            (
                f"Poses {stats.poses} (33 lm)   Smoothing "
                f"{'ON' if stats.smoothing else 'OFF'}   View {self.mode}",
                TEXT_COLOR,
                0.48,
            )
        )
        for pose in poses:
            color = pose_color(pose.track_id)
            visible_count = int((pose.visibility >= self.min_visibility).sum())
            suffix = " (reacquired)" if pose.reacquired else ""
            lines.append(
                (
                    f"Pose #{pose.track_id}  vis {visible_count}/33 ({pose.score:.2f})"
                    f"{suffix}",
                    color,
                    0.46,
                )
            )

        if self.debug:
            lines.append(
                (
                    f"detect {stats.detection_ms:.1f} ms   smooth "
                    f"{stats.smoothing_ms:.2f} ms",
                    MUTED_COLOR,
                    0.42,
                )
            )
            lines.append(
                (
                    f"draw {stats.render_ms:.1f} ms   frame {stats.frame_ms:.1f} ms"
                    f"   {stats.width}x{stats.height}",
                    MUTED_COLOR,
                    0.42,
                )
            )
            lines.append(
                (
                    f"filters {stats.filters}   dropped {stats.dropped_frames}",
                    MUTED_COLOR,
                    0.42,
                )
            )

        padding = 10
        measurements = []
        for text, color, size in lines:
            (text_w, text_h), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, size, 1
            )
            measurements.append((text, color, size, text_w, text_h, baseline))
        panel_width = max(m[3] for m in measurements) + padding * 2
        line_gap = 7
        panel_height = (
            padding * 2
            + sum(m[4] + m[5] for m in measurements)
            + line_gap * (len(measurements) - 1)
        )
        overlay = frame.copy()
        cv2.rectangle(
            overlay, (8, 8), (8 + panel_width, 8 + panel_height), (18, 20, 24), -1
        )
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

        y = 8 + padding
        for text, color, size, _text_w, text_h, baseline in measurements:
            y += text_h
            cv2.putText(
                frame,
                text,
                (8 + padding, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                color,
                1,
                cv2.LINE_AA,
            )
            y += baseline + line_gap

        if self.mode == "BOTH":
            cv2.putText(
                frame,
                "raw",
                (18, height - 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                RAW_COLOR,
                1,
                cv2.LINE_AA,
            )
            cv2.line(
                frame, (54, height - 48), (86, height - 48), RAW_COLOR, 2, cv2.LINE_AA
            )
            cv2.putText(
                frame,
                "smoothed",
                (96, height - 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                ACCENT_COLOR,
                1,
                cv2.LINE_AA,
            )

        if self.debug:
            self._draw_timing_graph(frame)

        hint = "S smoothing   R reset   D debug   C view   Q quit"
        cv2.putText(
            frame,
            hint,
            (18, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            MUTED_COLOR,
            1,
            cv2.LINE_AA,
        )

    def _draw_timing_graph(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        graph_w, graph_h = 180, 52
        x0, y0 = width - graph_w - 16, height - graph_h - 40
        cv2.rectangle(
            frame, (x0 - 4, y0 - 4), (x0 + graph_w, y0 + graph_h), (18, 20, 24), -1
        )
        max_ms = max(33.3, max(self._frame_history, default=0.0))
        samples = list(self._frame_history)
        step = graph_w / max(1, len(samples))
        for i, ms in enumerate(samples):
            bar_h = int(min(1.0, ms / max_ms) * graph_h)
            x = int(x0 + i * step)
            color = (
                (120, 255, 140)
                if ms <= 16.7
                else ((80, 210, 255) if ms <= 33.3 else (90, 110, 255))
            )
            cv2.line(frame, (x, y0 + graph_h), (x, y0 + graph_h - bar_h), color, 1)
        cv2.putText(
            frame,
            f"frame ms (max {max_ms:.0f})",
            (x0, y0 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            MUTED_COLOR,
            1,
            cv2.LINE_AA,
        )
