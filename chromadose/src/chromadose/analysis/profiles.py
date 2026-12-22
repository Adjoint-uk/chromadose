"""Dose profile extraction and comparison.

Provides tools for extracting 1D dose profiles from 2D dose maps,
comparing measured profiles against TPS data, and computing metrics
like profile differences and distance-to-agreement (DTA).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d


@dataclass(frozen=True)
class DoseProfile:
    """A 1D dose profile.

    Attributes:
        position_mm: Position along the profile in mm, shape (N,).
        dose: Dose values in Gy at each position, shape (N,).
        label: Description (e.g. "Crossline at y=50mm").
    """

    position_mm: NDArray[np.floating]
    dose: NDArray[np.floating]
    label: str = ""

    def __post_init__(self) -> None:
        pos = np.asarray(self.position_mm)
        dose = np.asarray(self.dose)
        if pos.ndim != 1 or dose.ndim != 1:
            raise ValueError("position_mm and dose must be 1-D arrays")
        if pos.shape != dose.shape:
            raise ValueError(
                f"position_mm and dose must have the same length, got {pos.size} and {dose.size}"
            )
        if pos.size == 0:
            raise ValueError("DoseProfile must have at least one point")

    @property
    def max_dose(self) -> float:
        return float(np.max(self.dose))

    @property
    def length_mm(self) -> float:
        return float(self.position_mm[-1] - self.position_mm[0])

    def interpolated(self, positions: NDArray[np.floating]) -> NDArray[np.floating]:
        """Interpolate the profile at the given positions.

        A NaN dose is not interpolated across: positions between it and its
        neighbours are NaN. A position on a sample gets that sample's dose.
        """
        f = interp1d(
            self.position_mm, self.dose,
            kind="linear", fill_value="extrapolate",
        )
        result: NDArray[np.floating] = f(positions)
        if np.isnan(self.dose).any():
            # interp1d also gives NaN on a sample that follows a NaN one.
            order = np.argsort(self.position_mm)
            samples = np.asarray(self.position_mm)[order]
            nearest = np.clip(np.searchsorted(samples, positions), 0, samples.size - 1)
            on_sample = samples[nearest] == positions
            result = np.where(on_sample, np.asarray(self.dose)[order][nearest], result)
        return result


def _check_dose_map(dose: NDArray[np.floating], pixel_size_mm: float) -> None:
    """Raise ValueError for a non-2-D dose map or a pixel size that is not finite and > 0."""
    if np.ndim(dose) != 2:
        raise ValueError(f"dose must be a 2-D array, got {np.ndim(dose)}-D")
    if not np.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError(f"pixel_size_mm must be finite and > 0, got {pixel_size_mm}")


def extract_row_profile(
    dose: NDArray[np.floating],
    row: int,
    pixel_size_mm: float = 1.0,
    label: str = "",
) -> DoseProfile:
    """Extract a horizontal (row) profile from a 2D dose map.

    Parameters:
        dose: 2D dose array, shape (H, W).
        row: Row index to extract.
        pixel_size_mm: Pixel size in mm.
        label: Optional label for the profile.

    Returns:
        DoseProfile along the specified row.

    Raises:
        IndexError: If the row index is outside the dose map.
    """
    _check_dose_map(dose, pixel_size_mm)
    if not 0 <= row < dose.shape[0]:
        raise IndexError(f"row {row} outside 0..{dose.shape[0] - 1}")
    W = dose.shape[1]
    positions = np.arange(W, dtype=np.float64) * pixel_size_mm
    if not label:
        label = f"Row {row} (y={row * pixel_size_mm:.1f}mm)"
    return DoseProfile(position_mm=positions, dose=dose[row, :].copy(), label=label)


def extract_col_profile(
    dose: NDArray[np.floating],
    col: int,
    pixel_size_mm: float = 1.0,
    label: str = "",
) -> DoseProfile:
    """Extract a vertical (column) profile from a 2D dose map.

    Parameters:
        dose: 2D dose array, shape (H, W).
        col: Column index to extract.
        pixel_size_mm: Pixel size in mm.
        label: Optional label for the profile.

    Returns:
        DoseProfile along the specified column.

    Raises:
        IndexError: If the col index is outside the dose map.
    """
    _check_dose_map(dose, pixel_size_mm)
    if not 0 <= col < dose.shape[1]:
        raise IndexError(f"col {col} outside 0..{dose.shape[1] - 1}")
    H = dose.shape[0]
    positions = np.arange(H, dtype=np.float64) * pixel_size_mm
    if not label:
        label = f"Col {col} (x={col * pixel_size_mm:.1f}mm)"
    return DoseProfile(position_mm=positions, dose=dose[:, col].copy(), label=label)


def extract_line_profile(
    dose: NDArray[np.floating],
    start: tuple[float, float],
    end: tuple[float, float],
    n_points: int = 200,
    pixel_size_mm: float = 1.0,
    label: str = "",
) -> DoseProfile:
    """Extract a profile along an arbitrary line through the dose map.

    Uses bilinear interpolation to sample dose values along the line.

    Parameters:
        dose: 2D dose array, shape (H, W).
        start: (row, col) start point in pixel coordinates.
        end: (row, col) end point in pixel coordinates.
        n_points: Number of sample points along the line.
        pixel_size_mm: Pixel size in mm.
        label: Optional label for the profile.

    Returns:
        DoseProfile along the line.

    Raises:
        ValueError: If either endpoint is outside the map or n_points is below two.
    """
    _check_dose_map(dose, pixel_size_mm)
    H, W = dose.shape
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    for name, (row, col) in (("start", start), ("end", end)):
        if not (0 <= row <= H - 1 and 0 <= col <= W - 1):
            raise ValueError(f"{name} {(row, col)} outside dose map {dose.shape}")
    t = np.linspace(0, 1, n_points)
    rows = start[0] + t * (end[0] - start[0])
    cols = start[1] + t * (end[1] - start[1])

    # Bilinear interpolation
    r0 = np.floor(rows).astype(int)
    c0 = np.floor(cols).astype(int)
    r1 = np.minimum(r0 + 1, H - 1)
    c1 = np.minimum(c0 + 1, W - 1)
    r0 = np.clip(r0, 0, H - 1)
    c0 = np.clip(c0, 0, W - 1)

    fr = rows - r0
    fc = cols - c0

    values = (
        dose[r0, c0] * (1 - fr) * (1 - fc)
        + dose[r1, c0] * fr * (1 - fc)
        + dose[r0, c1] * (1 - fr) * fc
        + dose[r1, c1] * fr * fc
    )

    # Distance along line in mm
    dr = (end[0] - start[0]) * pixel_size_mm
    dc = (end[1] - start[1]) * pixel_size_mm
    total_length = np.sqrt(dr ** 2 + dc ** 2)
    positions = t * total_length

    if not label:
        label = f"Line ({start[0]:.0f},{start[1]:.0f})->({end[0]:.0f},{end[1]:.0f})"

    return DoseProfile(position_mm=positions, dose=values, label=label)


@dataclass(frozen=True)
class ProfileComparison:
    """Result of comparing two dose profiles.

    Attributes:
        reference: The reference profile.
        evaluated: The evaluated profile (interpolated to reference positions).
        dose_diff: Dose difference (evaluated - reference) at each point; NaN
            where either dose is.
        dose_diff_pct: Dose difference as % of reference max dose.
        mean_abs_diff_pct: Mean absolute dose difference in %, without NaN points.
        max_abs_diff_pct: Maximum absolute dose difference in %, without NaN points.
        dta_mm: Distance-to-agreement at each reference point: how far away the
            evaluated profile has the reference dose. NaN where it never does.
    """

    reference: DoseProfile
    evaluated: DoseProfile
    dose_diff: NDArray[np.floating]
    dose_diff_pct: NDArray[np.floating]
    mean_abs_diff_pct: float
    max_abs_diff_pct: float
    dta_mm: NDArray[np.floating] | None = None


def _distance_to_agreement(
    reference: DoseProfile, evaluated: DoseProfile
) -> NDArray[np.floating]:
    """Distance in mm from each reference point to the nearest place where the
    evaluated profile, linear between its samples, has the reference dose.

    NaN where it never has that dose. Nothing is assumed beyond its first and
    last samples, or between a NaN sample and its neighbours.
    """
    order = np.argsort(evaluated.position_mm, kind="stable")
    x = np.asarray(evaluated.position_mm, dtype=float)[order]
    d = np.asarray(evaluated.dose, dtype=float)[order]
    x0, x1, d0, d1 = x[:-1], x[1:], d[:-1], d[1:]
    lo, hi = np.minimum(d0, d1), np.maximum(d0, d1)  # NaN if either end is
    flat = d0 == d1
    rise = np.where(flat, 1.0, d1 - d0)

    dta = np.full(np.shape(reference.dose), np.nan)
    for i, (pos, dose) in enumerate(zip(reference.position_mm, reference.dose, strict=True)):
        crosses = (lo <= dose) & (dose <= hi)
        if crosses.any():
            at = np.where(flat, np.clip(pos, x0, x1), x0 + (dose - d0) / rise * (x1 - x0))
            dta[i] = np.min(np.abs(at[crosses] - pos))
    return dta


def compare_profiles(
    reference: DoseProfile,
    evaluated: DoseProfile,
) -> ProfileComparison:
    """Compare two dose profiles by interpolating the evaluated profile
    onto the reference profile's positions.

    NaN doses, for example outside the scanned film, are left out of the
    summaries and of the reference maximum. They are not interpolated across.

    The distance-to-agreement uses the evaluated profile as measured, not as
    interpolated onto the reference positions. In a flat region it says little:
    a small dose difference puts the nearest equal dose far away, or nowhere.

    Parameters:
        reference: Reference dose profile (e.g. TPS).
        evaluated: Evaluated dose profile (e.g. film measurement).

    Returns:
        ProfileComparison with difference metrics.

    Raises:
        ValueError: If the evaluated profile has fewer than 2 points, or no
            point has a dose in both profiles.
    """
    if np.size(evaluated.position_mm) < 2:
        raise ValueError("the evaluated profile needs at least 2 points to interpolate")

    # The evaluated profile is extrapolated linearly outside its measured
    # range; tell the user when that invents part of the comparison.
    lo = float(np.min(evaluated.position_mm))
    hi = float(np.max(evaluated.position_mm))
    ref_pos = np.asarray(reference.position_mm, dtype=float)
    overshoot = np.maximum(lo - ref_pos, ref_pos - hi)
    n_outside = int(np.count_nonzero(overshoot > 1e-6))
    if n_outside:
        warnings.warn(
            f"{n_outside} of {ref_pos.size} reference positions lie outside the "
            f"evaluated profile's range [{lo:g}, {hi:g}] mm (up to "
            f"{float(np.max(overshoot)):.3g} mm); the evaluated dose there is "
            "extrapolated, not measured",
            UserWarning,
            stacklevel=2,
        )

    # Interpolate evaluated onto reference positions
    eval_interp = evaluated.interpolated(reference.position_mm)

    dose_diff = eval_interp - reference.dose
    if np.isnan(dose_diff).all():
        raise ValueError("no point has a dose in both profiles: at each one, one of them is NaN")
    ref_max = float(np.nanmax(reference.dose))
    if ref_max <= 0:
        ref_max = 1.0
    dose_diff_pct = dose_diff / ref_max * 100.0

    return ProfileComparison(
        reference=reference,
        evaluated=DoseProfile(
            position_mm=reference.position_mm,
            dose=eval_interp,
            label=evaluated.label,
        ),
        dose_diff=dose_diff,
        dose_diff_pct=dose_diff_pct,
        mean_abs_diff_pct=float(np.nanmean(np.abs(dose_diff_pct))),
        max_abs_diff_pct=float(np.nanmax(np.abs(dose_diff_pct))),
        dta_mm=_distance_to_agreement(reference, evaluated),
    )
