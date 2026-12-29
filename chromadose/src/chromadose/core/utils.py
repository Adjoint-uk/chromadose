"""Utility functions for chromadose."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from chromadose.core.types import CalibrationResult, FilmScan


def check_n_iterations(n_iterations: int) -> None:
    """Raise ``ValueError`` unless ``n_iterations`` is an integer >= 1."""
    if isinstance(n_iterations, bool) or not isinstance(n_iterations, (int, np.integer)):
        raise ValueError(f"n_iterations must be an integer, got {n_iterations!r}")
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations}")


def _percent(count: int, total: int) -> str:
    """``count`` as a percentage of ``total``, for a message."""
    share = 100.0 * count / total
    return "less than 0.1" if share < 0.1 else f"{share:.1f}"


def above_calibration_note(dose: NDArray[np.floating], highest_dose: float) -> str | None:
    """Say how much of a dose map lies above the highest calibration dose, or None if nothing does.

    No calibration film supports those doses: the solvers extrapolate the curves and stop at 1.5 times
    the highest calibration dose, so a much darker film reads that limit and not its real dose.
    Pixels less than 1 % above are not counted: noise puts them there on a film given exactly that dose.

    Parameters:
        dose: Dose map in Gy. NaN pixels are not counted.
        highest_dose: Highest calibration dose in Gy (``CalibrationResult.dose_range[1]``).
    """
    values = dose[np.isfinite(dose)]
    above = int(np.count_nonzero(values > 1.01 * highest_dose))
    if above == 0:
        return None
    return (
        f"{_percent(above, values.size)} % of the film reads more than 1 % above the highest calibration dose, "
        f"{highest_dose:g} Gy (up to {values.max():.2f} Gy). Those doses are extrapolated, and never more than "
        f"{1.5 * highest_dose:g} Gy however dark the film is"
    )


def too_dark_note(film: FilmScan, dose: NDArray[np.floating], calibration: CalibrationResult) -> str | None:
    """Say how much of a film is darker than the highest calibration dose but reads a lower dose, or None.

    A fitted curve levels off at a pixel value ``s``. A pixel darker than ``s`` has no dose on the curve:
    the solvers can give it 0 Gy, or some ordinary-looking dose, so ``above_calibration_note`` misses it.
    A pixel counts when it is darker in all three channels than the curves at 1.5 times the highest
    calibration dose, where the solvers stop, and its dose is still more than 10 % below the highest
    calibration dose. The margins leave out noise on a film given a dose near the highest one.

    Parameters:
        film: The film as it was given to the solver.
        dose: The dose map the solver returned, in Gy.
        calibration: The fitted curves the solver used (``micke``, ``mayer``, ``weighted``, ``smoothed``).
    """
    highest_dose = calibration.dose_range[1]
    too_dark = np.isfinite(dose) & (dose < 0.9 * highest_dose)
    for channel in ("red", "green", "blue"):
        too_dark &= getattr(film, channel) < calibration.params(channel).pixel(np.asarray(1.5 * highest_dose))
    count = int(np.count_nonzero(too_dark))
    if count == 0:
        return None
    return (
        f"{_percent(count, dose.size)} % of the film is far darker than film given the highest calibration dose, "
        f"{highest_dose:g} Gy, but reads less (down to {dose[too_dark].min():.2f} Gy). It is too dark for the "
        f"calibration curves, so the dose shown there is wrong"
    )


def grey_film_note(film: FilmScan, calibration: CalibrationResult) -> str | None:
    """Say when a greyscale film meets a colour calibration, or a colour film a greyscale one; None if they match.

    A greyscale file is read as three equal channels. Radiochromic film never gives equal channels in a colour
    scan, so curves from colour scans turn such a film into an ordinary-looking wrong dose.

    Parameters:
        film: The film as loaded, before any lateral correction (which makes the channels differ).
        calibration: The calibration it is solved with. One that holds no pixel values gives None.
    """

    def equal(values: NDArray[np.floating]) -> bool:
        return bool(np.array_equal(values[..., 0], values[..., 1]) and np.array_equal(values[..., 0], values[..., 2]))

    curves = calibration.cal_data.pixel_values
    if not np.any(curves):
        return None
    # Fully black or white pixels are equal in any scan, so they say nothing.
    film_is_grey = equal(film.rgb) and bool(np.any((film.red > 0) & (film.red < 1)))
    if film_is_grey and not equal(curves):
        return (
            "The film is a greyscale scan (its red, green and blue are the same), but the calibration was made from "
            "colour scans, so the dose is wrong. Scan the film in colour, with the settings used for the calibration"
        )
    if equal(curves) and not equal(film.rgb):
        return (
            "The film is a colour scan, but the calibration was made from greyscale scans, so the dose is wrong. "
            "Make the calibration from colour scans, with the settings used for the film"
        )
    return None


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
