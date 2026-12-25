"""One Euro Filter (Casiez, Roussel & Vogel, CHI 2012).

The filter is deliberately independent from MediaPipe: it operates on plain
floats, so it can be unit tested and reused for any noisy signal.

The adaptive cutoff is what makes it suitable for landmark smoothing:

    cutoff = min_cutoff + beta * |smoothed_velocity|

At rest the velocity is close to zero, the cutoff is low and small jitter is
removed. When the body moves quickly the cutoff rises with the speed and the
filter stops lagging behind.
"""

from __future__ import annotations

import math


def smoothing_factor(cutoff: float, dt: float) -> float:
    """Alpha for a first order low-pass filter with the given cutoff (Hz)."""
    if cutoff <= 0.0:
        raise ValueError("cutoff must be > 0")
    if dt <= 0.0:
        raise ValueError("dt must be > 0")
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _LowPassFilter:
    """First order IIR filter with an ``initialized`` flag."""

    __slots__ = ("_value", "initialized")

    def __init__(self) -> None:
        self._value = 0.0
        self.initialized = False

    def __call__(self, x: float, alpha: float) -> float:
        if not self.initialized:
            self._value = x
            self.initialized = True
        else:
            self._value = alpha * x + (1.0 - alpha) * self._value
        return self._value

    @property
    def value(self) -> float:
        return self._value

    def reset(self) -> None:
        self._value = 0.0
        self.initialized = False


class OneEuroFilter:
    """Scalar One Euro Filter.

    Parameters
    ----------
    min_cutoff:
        Cutoff frequency (Hz) at zero speed. Lower = smoother at rest, more lag.
    beta:
        Speed coefficient (Hz per unit of speed). Higher = more responsive.
    derivative_cutoff:
        Cutoff frequency (Hz) for the velocity estimate.
    """

    __slots__ = (
        "min_cutoff",
        "beta",
        "derivative_cutoff",
        "_x_filter",
        "_dx_filter",
        "_prev_raw",
        "_last_value",
    )

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        derivative_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be > 0")
        if beta < 0.0:
            raise ValueError("beta must be >= 0")
        if derivative_cutoff <= 0.0:
            raise ValueError("derivative_cutoff must be > 0")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._prev_raw: float | None = None
        self._last_value = 0.0

    def __call__(self, x: float, dt: float) -> float:
        """Filter a new sample. ``dt`` is the time since the previous sample."""
        if dt <= 0.0:
            # Degenerate timestamps: keep the last stable value.
            return self._last_value if self._x_filter.initialized else x

        if not self._x_filter.initialized or self._prev_raw is None:
            alpha_d = smoothing_factor(self.derivative_cutoff, dt)
            self._dx_filter(0.0, alpha_d)
            value = self._x_filter(x, 1.0)
        else:
            raw_derivative = (x - self._prev_raw) / dt
            alpha_d = smoothing_factor(self.derivative_cutoff, dt)
            derivative = self._dx_filter(raw_derivative, alpha_d)
            cutoff = self.min_cutoff + self.beta * abs(derivative)
            alpha = smoothing_factor(cutoff, dt)
            value = self._x_filter(x, alpha)

        self._prev_raw = x
        self._last_value = value
        return value

    @property
    def value(self) -> float:
        """Last filtered value (0.0 before the first sample)."""
        return self._last_value

    def reset(self) -> None:
        """Forget all history, e.g. after the tracked pose was lost."""
        self._x_filter.reset()
        self._dx_filter.reset()
        self._prev_raw = None
        self._last_value = 0.0
