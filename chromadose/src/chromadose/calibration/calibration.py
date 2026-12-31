"""High-level Calibration class."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from chromadose.calibration.curves import fit_all_channels, rational_function
from chromadose.core.types import (
    CalibrationData,
    CalibrationResult,
    FitParams,
    check_doses,
    check_finite_rows,
)


def _warn_if_not_darkening(cal_data: CalibrationData) -> None:
    """Warn when a film with more dose is not darker, the usual sign of doses given in the wrong order."""
    doses = np.unique(cal_data.doses)
    # Red responds most at these doses, so noise can't reverse it as it can in green and blue.
    red = np.array([cal_data.pixel_values[cal_data.doses == d, 0].mean() for d in doses])
    for low, high, change in zip(doses[:-1], doses[1:], np.diff(red), strict=True):
        if change >= 0:
            warnings.warn(
                f"The {high:g} Gy film is not darker than the {low:g} Gy film in the red channel. Film darkens "
                "with dose, so check that the doses are in the same order as the films.",
                UserWarning,
                stacklevel=4,
            )


def _warn_if_some_grey(cal_data: CalibrationData) -> None:
    """Warn when only some films have equal red, green and blue, so were scanned in greyscale."""
    pixels = cal_data.pixel_values
    # Fully black or white films are equal in any scan, so they say nothing.
    says = (pixels[:, 0] > 0) & (pixels[:, 0] < 1)
    grey = says & (pixels == pixels[:, :1]).all(axis=1)
    if grey.any() and (says & ~grey).any():
        listing = ", ".join(f"{d:g}" for d in cal_data.doses[grey])
        warnings.warn(
            f"The red, green and blue of the {listing} Gy film are the same, so it is a greyscale scan, but other "
            "films are in colour. The green and blue curves are wrong. Scan every film in colour with the same "
            "settings.",
            UserWarning,
            stacklevel=4,
        )


class Calibration:
    """Film calibration: fits dose-response curves from calibration data.

    This is the main entry point for calibrating radiochromic films.

    Example:
        >>> cal_data = CalibrationData(
        ...     doses=np.array([0, 0.5, 1, 2, 4, 7, 9]),
        ...     pixel_values=np.array([...]),  # shape (7, 3) for RGB
        ... )
        >>> cal = Calibration(cal_data)
        >>> cal.result.red  # FitParams for red channel
        FitParams(r=1.935, s=0.0367, t=2.956)
    """

    def __init__(self, cal_data: CalibrationData) -> None:
        self.cal_data = cal_data
        _warn_if_not_darkening(cal_data)
        _warn_if_some_grey(cal_data)
        red, green, blue = fit_all_channels(cal_data.doses, cal_data.pixel_values)
        self.result = CalibrationResult(
            red=red, green=green, blue=blue, cal_data=cal_data
        )

    @classmethod
    def from_arrays(
        cls,
        doses: list[float] | NDArray[np.floating],
        red_pixels: list[float] | NDArray[np.floating],
        green_pixels: list[float] | NDArray[np.floating],
        blue_pixels: list[float] | NDArray[np.floating],
    ) -> Calibration:
        """Create calibration from raw dose and pixel value arrays.

        This is the simplest way to calibrate — provide doses and mean pixel
        values directly (e.g., extracted manually from ROIs).

        Parameters:
            doses: Dose values in Gy.
            red_pixels: Mean red channel pixel values (0-1 normalized).
            green_pixels: Mean green channel pixel values (0-1 normalized).
            blue_pixels: Mean blue channel pixel values (0-1 normalized).
        """
        doses_arr = np.asarray(doses, dtype=np.float64)
        channels = [np.asarray(p, dtype=np.float64) for p in (red_pixels, green_pixels, blue_pixels)]
        if any(c.shape != doses_arr.shape for c in channels):
            raise ValueError(
                f"doses has {doses_arr.size} entries but red_pixels, green_pixels, "
                f"blue_pixels have {channels[0].size}, {channels[1].size}, {channels[2].size}"
            )
        pixels = np.column_stack(channels)

        # Validate the caller's raw inputs before sorting so errors name the caller's index
        check_doses(doses_arr)
        check_finite_rows("pixel_values", pixels)

        # Sort by dose (low to high)
        sort_idx = np.argsort(doses_arr)
        cal_data = CalibrationData(
            doses=doses_arr[sort_idx],
            pixel_values=pixels[sort_idx],
        )
        return cls(cal_data)

    def save(self, path: str | Path) -> None:
        """Save calibration to a JSON file."""
        data = {
            "version": "chromadose-1.0",
            "doses": self.cal_data.doses.tolist(),
            "pixel_values": self.cal_data.pixel_values.tolist(),
            "fit_params": {
                "red": {"r": self.result.red.r, "s": self.result.red.s, "t": self.result.red.t},
                "green": {
                    "r": self.result.green.r,
                    "s": self.result.green.s,
                    "t": self.result.green.t,
                },
                "blue": {
                    "r": self.result.blue.r,
                    "s": self.result.blue.s,
                    "t": self.result.blue.t,
                },
            },
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        """Load calibration from a JSON file.

        Raises:
            ValueError: If the file is not valid JSON or lacks ``doses``,
                ``pixel_values`` or the ``fit_params`` of the three channels.
        """
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:  # not JSON, or not even text
            raise ValueError(f"{path} is not a valid calibration file (not JSON): {exc}") from exc
        try:
            cal = cls.__new__(cls)
            cal.cal_data = CalibrationData(
                doses=np.array(data["doses"]),
                pixel_values=np.array(data["pixel_values"]),
            )
            fp = data["fit_params"]
            for channel in ("red", "green", "blue"):
                for name, value in fp[channel].items():
                    if not np.isfinite(value):
                        raise ValueError(f"{channel} {name} is {value}, not a finite number")
            cal.result = CalibrationResult(
                red=FitParams(**fp["red"]),
                green=FitParams(**fp["green"]),
                blue=FitParams(**fp["blue"]),
                cal_data=cal.cal_data,
            )
        except KeyError as exc:
            raise ValueError(
                f"{path} is not a valid calibration file: missing key {exc.args[0]!r}"
            ) from exc
        except (TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"{path} is not a valid calibration file: {exc}") from exc
        return cal

    def plot_curves(self, ax: Axes | None = None) -> Figure:
        """Plot calibration data points and fitted curves."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            parent = ax.get_figure()
            # ax.get_figure() returns Figure | SubFigure | None; narrow to Figure.
            if not isinstance(parent, Figure):
                raise TypeError("Axes must belong to a top-level Figure, not a SubFigure")
            fig = parent

        doses = self.cal_data.doses
        pixels = self.cal_data.pixel_values
        d_fine = np.linspace(0, doses.max() * 1.1, 200)

        colors = {"red": "r", "green": "g", "blue": "b"}
        for i, (name, color) in enumerate(colors.items()):
            params = self.result.params(name)
            ax.scatter(doses, pixels[:, i], c=color, label=f"{name} data", zorder=3)
            ax.plot(d_fine, rational_function(d_fine, params.r, params.s, params.t),
                    c=color, alpha=0.7)

        ax.set_xlabel("Dose (Gy)")
        ax.set_ylabel("Pixel value (normalized)")
        ax.set_title("Calibration Curves — pixel(D) = (r + sD) / (t + D)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

    def residuals(self) -> NDArray[np.floating]:
        """Measured minus fitted pixel value, shape (n_doses, 3) for red, green and blue."""
        fits = (self.result.red, self.result.green, self.result.blue)
        fitted = [rational_function(self.cal_data.doses, p.r, p.s, p.t) for p in fits]
        return self.cal_data.pixel_values - np.column_stack(fitted)

    def summary(self) -> str:
        """Return a text summary of the calibration and how well the curves fit it."""
        residuals = self.residuals()
        rms = np.sqrt(np.mean(residuals**2, axis=0))
        worst, channel = np.unravel_index(np.argmax(np.abs(residuals)), residuals.shape)
        lines = [
            "Calibration Summary",
            "=" * 40,
            f"Dose range: {self.result.dose_range[0]:.2f} - {self.result.dose_range[1]:.2f} Gy",
            f"Number of dose points: {self.cal_data.n_doses}",
            f"Channels: {self.cal_data.channels}",
            "",
            "Fit Parameters — pixel(D) = (r + sD) / (t + D):",
            f"  Red:   r={self.result.red.r:.6f}, s={self.result.red.s:.6f}, t={self.result.red.t:.6f}",
            f"  Green: r={self.result.green.r:.6f}, s={self.result.green.s:.6f}, t={self.result.green.t:.6f}",
            f"  Blue:  r={self.result.blue.r:.6f}, s={self.result.blue.s:.6f}, t={self.result.blue.t:.6f}",
            "",
            "Fit residuals (measured - fitted pixel value, 0-1 scale):",
            f"  RMS:     red {rms[0]:.6f}, green {rms[1]:.6f}, blue {rms[2]:.6f}",
            f"  Largest: {residuals[worst, channel]:+.6f} at {self.cal_data.doses[worst]:g} Gy "
            f"({('red', 'green', 'blue')[channel]})",
        ]
        return "\n".join(lines)
