"""Utility functions for chromadose."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def check_n_iterations(n_iterations: int) -> None:
    """Raise ``ValueError`` unless ``n_iterations`` is an integer >= 1."""
    if isinstance(n_iterations, bool) or not isinstance(n_iterations, (int, np.integer)):
        raise ValueError(f"n_iterations must be an integer, got {n_iterations!r}")
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations}")


def roi_mean(
    channel: NDArray[np.floating],
    x: int,
    y: int,
    width: int,
    height: int,
) -> float:
    """Extract the mean pixel value from a rectangular ROI.

    Parameters:
        channel: 2D array of pixel values (one color channel).
        x: Left edge of ROI (column index).
        y: Top edge of ROI (row index).
        width: Width of ROI in pixels.
        height: Height of ROI in pixels.

    Returns:
        Mean pixel value within the ROI.
    """
    rows, cols = channel.shape
    if not (0 <= x < x + width <= cols and 0 <= y < y + height <= rows):
        raise ValueError(f"Invalid ROI {(x, y, width, height)} for channel shape {channel.shape}")
    roi = channel[y : y + height, x : x + width]
    return float(np.mean(roi))


def extract_roi_values(
    red: NDArray[np.floating],
    green: NDArray[np.floating],
    blue: NDArray[np.floating],
    rois: list[tuple[int, int, int, int]],
) -> NDArray[np.floating]:
    """Extract mean RGB values from a list of ROIs.

    Parameters:
        red: Red channel, shape (H, W).
        green: Green channel, shape (H, W).
        blue: Blue channel, shape (H, W).
        rois: List of (x, y, width, height) tuples defining rectangular ROIs.

    Returns:
        Array of shape (n_rois, 3) with mean [R, G, B] values per ROI.
    """
    values = np.zeros((len(rois), 3))
    for i, (x, y, w, h) in enumerate(rois):
        try:
            values[i, 0] = roi_mean(red, x, y, w, h)
            values[i, 1] = roi_mean(green, x, y, w, h)
            values[i, 2] = roi_mean(blue, x, y, w, h)
        except ValueError as exc:
            raise ValueError(f"ROI {i}: {exc}") from exc
    return values
