"""Per-pose, per-landmark smoothing built on the One Euro Filter.

Each tracked pose owns 33 landmarks x 3 coordinates = 99 independent filters.
The bank is created once per track and reused every frame, so no filter
objects are allocated in the hot loop.
"""

from __future__ import annotations

from typing import Hashable

import numpy as np

from .one_euro_filter import OneEuroFilter

NUM_LANDMARKS = 33
NUM_COORDS = 3


class LandmarkSmoother:
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        derivative_cutoff: float = 1.0,
        num_landmarks: int = NUM_LANDMARKS,
    ) -> None:
        self.num_landmarks = int(num_landmarks)
        self._config = (float(min_cutoff), float(beta), float(derivative_cutoff))
        self._banks: dict[Hashable, np.ndarray] = {}

    @property
    def config(self) -> tuple[float, float, float]:
        return self._config

    @property
    def active_tracks(self) -> int:
        return len(self._banks)

    def num_filters(self) -> int:
        return len(self._banks) * self.num_landmarks * NUM_COORDS

    def set_parameters(
        self, min_cutoff: float, beta: float, derivative_cutoff: float
    ) -> None:
        """Update all filters in place and reset them to avoid a transient."""
        config = (float(min_cutoff), float(beta), float(derivative_cutoff))
        if config == self._config:
            return
        self._config = config
        for bank in self._banks.values():
            for f in bank.flat:
                f.min_cutoff, f.beta, f.derivative_cutoff = config
                f.reset()

    def _new_bank(self) -> np.ndarray:
        min_cutoff, beta, derivative_cutoff = self._config
        bank = np.empty((self.num_landmarks, NUM_COORDS), dtype=object)
        for index in np.ndindex(bank.shape):
            bank[index] = OneEuroFilter(min_cutoff, beta, derivative_cutoff)
        return bank

    def smooth(
        self,
        track_id: Hashable,
        landmarks: np.ndarray,
        dt: float,
        reset: bool = False,
    ) -> np.ndarray:
        """Return a filtered copy of ``landmarks`` (shape ``(33, 3)``).

        ``reset`` discards the history first, which is what happens when a pose
        is reacquired after a gap: the output snaps to the fresh detection
        instead of sliding in from a stale position.
        """
        bank = self._banks.get(track_id)
        if bank is None:
            bank = self._new_bank()
            self._banks[track_id] = bank
            reset = True
        elif reset:
            for f in bank.flat:
                f.reset()

        out = np.empty_like(landmarks, dtype=np.float64)
        for lm in range(self.num_landmarks):
            for axis in range(NUM_COORDS):
                out[lm, axis] = bank[lm, axis](float(landmarks[lm, axis]), dt)
        return out

    def reset(self, track_id: Hashable | None = None) -> None:
        if track_id is None:
            for bank in self._banks.values():
                for f in bank.flat:
                    f.reset()
        elif track_id in self._banks:
            for f in self._banks[track_id].flat:
                f.reset()

    def drop(self, track_id: Hashable) -> None:
        self._banks.pop(track_id, None)

    def clear(self) -> None:
        self._banks.clear()
