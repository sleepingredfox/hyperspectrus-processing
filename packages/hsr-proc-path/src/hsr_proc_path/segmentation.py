"""Сглаживание и пороговое выделение области поражения (только numpy)."""

from __future__ import annotations

import numpy as np
from hsr_proc.models import FloatMap
from numpy.lib.stride_tricks import sliding_window_view

LEVELS = 256


def gaussian_blur(image: FloatMap, sigma: float) -> FloatMap:
    """Размыть карту гауссовым ядром."""
    if sigma <= 0:
        return image

    radius = max(1, round(3 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()

    blurred = _convolve(image.astype(np.float64), kernel, axis=1)
    blurred = _convolve(blurred, kernel, axis=0)
    return np.asarray(blurred, dtype=np.float32)


def _convolve(image: np.ndarray, kernel: np.ndarray, *, axis: int) -> np.ndarray:
    radius = (len(kernel) - 1) // 2
    padding = [(0, 0), (0, 0)]
    padding[axis] = (radius, radius)
    padded = np.pad(image, padding, mode="edge")
    windows = sliding_window_view(padded, len(kernel), axis=axis)
    return np.asarray(np.tensordot(windows, kernel, axes=([-1], [0])))


def to_levels(image: FloatMap) -> np.ndarray:
    """Привести карту к целым уровням яркости 0..255."""
    finite = np.isfinite(image)
    if not finite.any():
        return np.zeros(image.shape, dtype=np.uint8)

    low = float(np.min(image[finite]))
    high = float(np.max(image[finite]))
    span = high - low
    if span <= 0:
        return np.zeros(image.shape, dtype=np.uint8)

    scaled = (np.nan_to_num(image, nan=low) - low) / span * (LEVELS - 1)
    return np.asarray(np.clip(scaled, 0, LEVELS - 1), dtype=np.uint8)


def otsu_threshold(levels: np.ndarray) -> int:
    """Порог Отсу: максимум межклассовой дисперсии."""
    histogram = np.bincount(levels.ravel(), minlength=LEVELS).astype(np.float64)
    total = histogram.sum()
    if total <= 0:
        return 0

    weights_low = np.cumsum(histogram)[:-1]
    weights_high = total - weights_low
    sums = np.cumsum(histogram * np.arange(LEVELS, dtype=np.float64))
    total_sum = sums[-1]

    usable = (weights_low > 0) & (weights_high > 0)
    means_low = np.divide(sums[:-1], weights_low, out=np.zeros_like(weights_low), where=usable)
    means_high = np.divide(
        total_sum - sums[:-1], weights_high, out=np.zeros_like(weights_high), where=usable
    )

    variance = weights_low * weights_high * (means_low - means_high) ** 2
    variance[~usable] = -1.0
    return int(np.argmax(variance))
