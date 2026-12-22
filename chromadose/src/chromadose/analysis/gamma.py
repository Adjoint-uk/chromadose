"""Gamma analysis for comparing dose distributions.

Implements the gamma index formalism introduced by:
    Low DA, Harms WB, Mutic S, Purdy JA. "A technique for the quantitative
    evaluation of dose distributions." Medical Physics. 1998;25(5):656-61.

The gamma index γ at each point r_r in the reference distribution is:

    γ(r_r) = min{ Γ(r_r, r_e) } for all r_e in the evaluated distribution

    Γ(r_r, r_e) = sqrt( |r_r - r_e|² / ΔdM² + (D_r - D_e)² / ΔD² )

Where:
    ΔdM = distance-to-agreement criterion (mm)
    ΔD  = dose-difference criterion (% or Gy)
    r_r, r_e = spatial positions in reference/evaluated distributions
    D_r, D_e = dose values at those positions

The evaluated dose is known only at pixel centres, but the definition searches
every position. Comparing pixel centres alone fails points that agree, and does
so more the coarser the pixels are relative to ΔdM. After a search over the pixel
centres, the evaluated dose is therefore interpolated linearly between them, in
steps of at most ΔdM / ``interp_fraction``. Offsets are searched outwards, and a
point is finished once the distance term alone exceeds the gamma it already has.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GammaResult:
    """Result of a gamma analysis.

    Attributes:
        gamma_map: 2D gamma index at each reference point. Shape (H, W).
        pass_rate: Fraction of points with gamma <= 1.0 (within dose threshold).
        criteria: String description, e.g. "3%/3mm".
        dose_threshold_pct: Points below this % of max dose are excluded.
        points_evaluated: Number of points included in the analysis.
        points_passed: Number of points with gamma <= 1.0.
    """

    gamma_map: NDArray[np.floating]
    pass_rate: float
    criteria: str
    dose_threshold_pct: float
    points_evaluated: int
    points_passed: int
    metadata: dict = field(default_factory=dict)  # type: ignore[type-arg]


def gamma_2d(
    reference: NDArray[np.floating],
    evaluated: NDArray[np.floating],
    dose_criteria: float = 3.0,
    distance_criteria_mm: float = 3.0,
    pixel_size_mm: float = 1.0,
    dose_threshold_pct: float = 10.0,
    dose_criteria_is_global: bool = True,
    max_gamma: float = 2.0,
    interp_fraction: int = 10,
) -> GammaResult:
    """Compute 2D gamma index between two dose distributions.

    Parameters:
        reference: Reference dose distribution in Gy, shape (H, W). NaN voxels
            (for example outside the scanned film) are ignored: they are not
            evaluated, do not count towards the maximum used for the dose
            criterion and threshold, and are not in the pass-rate denominator
            (their gamma_map entries are NaN). Evaluated-dose voxels are
            still searched as usual.
        evaluated: Evaluated dose distribution in Gy, shape (H, W).
        dose_criteria: Dose difference criterion in percent.
        distance_criteria_mm: Distance-to-agreement criterion in mm.
        pixel_size_mm: Size of each pixel in mm (isotropic).
        dose_threshold_pct: Exclude points below this % of max reference dose.
        dose_criteria_is_global: If True, dose criterion is % of global max.
            If False, uses local (per-point) dose for the % calculation.
        max_gamma: Cap gamma values at this maximum (speeds computation).
        interp_fraction: The evaluated dose is interpolated linearly between
            pixels in steps of at most distance_criteria_mm / interp_fraction.
            0 compares pixel centres only, as chromadose did before; that
            understates the pass rate unless the pixels are much smaller than
            distance_criteria_mm.

    Returns:
        GammaResult with gamma map and pass rate.

    Raises:
        ValueError: If invalid criteria are given, the grids are not 2-D and
            equally shaped, or every voxel of the reference is NaN.
    """
    for name, value in (
        ("dose_criteria", dose_criteria),
        ("distance_criteria_mm", distance_criteria_mm),
        ("pixel_size_mm", pixel_size_mm),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (
        isinstance(interp_fraction, bool)
        or not isinstance(interp_fraction, (int, np.integer))
        or interp_fraction < 0
    ):
        raise ValueError("interp_fraction must be an integer >= 0")
    if not 0 <= dose_threshold_pct <= 100:
        raise ValueError("dose_threshold_pct must be between 0 and 100")
    for name, grid in (("reference", reference), ("evaluated", evaluated)):
        if grid.ndim != 2:
            raise ValueError(f"{name} must be 2D")
    if reference.shape != evaluated.shape:
        raise ValueError(
            f"Shape mismatch: reference {reference.shape} vs evaluated {evaluated.shape}"
        )

    H, W = reference.shape

    # NaN reference voxels are ignored: no evaluation, no contribution to the maximum.
    ref_valid = ~np.isnan(reference)
    if reference.size and not ref_valid.any():
        raise ValueError("reference contains only NaN values; nothing to evaluate")

    # Nothing can be evaluated without a finite, positive reference maximum (global
    # criterion) or a finite one (threshold). Say so rather than report a bare 0% pass rate.
    ref_max = np.max(reference, where=ref_valid, initial=-np.inf) if reference.size else np.nan
    if not np.isfinite(ref_max) or (dose_criteria_is_global and ref_max <= 0):
        reason = (
            "the reference dose has no finite maximum (empty or not finite)"
            if not np.isfinite(ref_max)
            else "the reference maximum dose is zero, so the dose criterion is zero"
        )
        warnings.warn(
            f"gamma_2d evaluated no points: {reason}.", UserWarning, stacklevel=2
        )
        return _empty_result(
            (H, W), dose_criteria, distance_criteria_mm, pixel_size_mm,
            dose_threshold_pct, dose_criteria_is_global, int(interp_fraction),
        )

    # Dose criterion in Gy
    if dose_criteria_is_global:
        dose_max = ref_max
        dd_gy = dose_criteria / 100.0 * dose_max
    else:
        dd_gy = None  # computed per-point below

    # Search radius in pixels
    search_radius_px = int(np.ceil(distance_criteria_mm / pixel_size_mm))

    # Dose threshold mask
    dose_thresh = dose_threshold_pct / 100.0 * ref_max
    mask = ref_valid & (reference >= dose_thresh)

    # Initialize gamma map
    gamma_map = np.full((H, W), max_gamma, dtype=np.float64)

    # Build coordinate offset grid for the search window
    offsets = np.arange(-search_radius_px, search_radius_px + 1)
    dy_grid, dx_grid = np.meshgrid(offsets, offsets, indexing="ij")
    dist_sq = (dy_grid * pixel_size_mm) ** 2 + (dx_grid * pixel_size_mm) ** 2
    # Mask to circular search region
    within_radius = dist_sq <= (distance_criteria_mm * max_gamma) ** 2

    # Vectorized: iterate over offsets, not pixels
    dta_sq = distance_criteria_mm ** 2

    for oy in range(len(offsets)):
        for ox in range(len(offsets)):
            if not within_radius[oy, ox]:
                continue

            dy = offsets[oy]
            dx = offsets[ox]
            r_sq = dist_sq[oy, ox]

            # Compute the overlap region
            # Reference region
            r_y0 = max(0, -dy)
            r_y1 = min(H, H - dy)
            r_x0 = max(0, -dx)
            r_x1 = min(W, W - dx)

            # Evaluated region (shifted)
            e_y0 = r_y0 + dy
            e_y1 = r_y1 + dy
            e_x0 = r_x0 + dx
            e_x1 = r_x1 + dx

            if r_y1 <= r_y0 or r_x1 <= r_x0:
                continue

            ref_slice = reference[r_y0:r_y1, r_x0:r_x1]
            eval_slice = evaluated[e_y0:e_y1, e_x0:e_x1]

            dose_diff = ref_slice - eval_slice

            if dd_gy is not None:
                # Global dose criterion
                dd_sq = dose_diff ** 2 / (dd_gy ** 2)
            else:
                # Local dose criterion
                local_dd = (dose_criteria / 100.0 * ref_slice) ** 2
                local_dd = np.where(local_dd > 1e-20, local_dd, 1e-20)
                dd_sq = dose_diff ** 2 / local_dd

            gamma_sq = r_sq / dta_sq + dd_sq
            gamma_val = np.sqrt(gamma_sq)

            # Update minimum gamma
            current = gamma_map[r_y0:r_y1, r_x0:r_x1]
            gamma_map[r_y0:r_y1, r_x0:r_x1] = np.minimum(current, gamma_val)

    # Apply threshold mask
    gamma_map = np.where(mask, gamma_map, np.nan)

    if interp_fraction:
        dose_scale = (
            np.full((H, W), dd_gy)
            if dd_gy is not None
            else np.maximum(dose_criteria / 100.0 * np.abs(reference), 1e-10)
        )
        _refine_between_pixels(
            gamma_map, reference, evaluated, dose_scale,
            distance_criteria_mm, pixel_size_mm, max_gamma, int(interp_fraction),
        )

    # Cap at max_gamma
    gamma_map = np.where(np.isnan(gamma_map), np.nan, np.minimum(gamma_map, max_gamma))

    # Statistics
    valid = gamma_map[~np.isnan(gamma_map)]
    points_evaluated = len(valid)
    points_passed = int(np.sum(valid <= 1.0))
    pass_rate = points_passed / points_evaluated if points_evaluated > 0 else 0.0

    if points_evaluated == 0:
        warnings.warn(
            f"gamma_2d evaluated no points: none of the reference pixels reach the "
            f"{dose_threshold_pct:g}% dose threshold.",
            UserWarning,
            stacklevel=2,
        )

    return GammaResult(
        gamma_map=gamma_map,
        pass_rate=pass_rate,
        criteria=_criteria_label(dose_criteria, distance_criteria_mm, dose_criteria_is_global),
        dose_threshold_pct=dose_threshold_pct,
        points_evaluated=points_evaluated,
        points_passed=points_passed,
        metadata={
            "dose_criteria_pct": dose_criteria,
            "distance_criteria_mm": distance_criteria_mm,
            "pixel_size_mm": pixel_size_mm,
            "interp_fraction": int(interp_fraction),
        },
    )


def _refine_between_pixels(
    gamma_map: NDArray[np.floating],
    reference: NDArray[np.floating],
    evaluated: NDArray[np.floating],
    dose_scale: NDArray[np.floating],
    distance_criteria_mm: float,
    pixel_size_mm: float,
    max_gamma: float,
    interp_fraction: int,
) -> None:
    """Lower ``gamma_map`` in place where the dose interpolated between pixels fits better.

    NaN entries of ``gamma_map`` are left alone. Positions outside the evaluated
    grid are not searched.
    """
    H, W = reference.shape
    # Whole number of steps per pixel, so that pixel centres are among the positions.
    per_pixel = int(np.ceil(pixel_size_mm * interp_fraction / distance_criteria_mm))
    step_mm = pixel_size_mm / per_pixel
    reach = int(np.floor(max_gamma * distance_criteria_mm / step_mm))
    oy, ox = np.mgrid[-reach : reach + 1, -reach : reach + 1].reshape(2, -1)
    r_sq = (oy**2 + ox**2) * (step_mm / distance_criteria_mm) ** 2
    # Whole-pixel offsets this close were covered by the search over pixel centres.
    whole = (oy % per_pixel == 0) & (ox % per_pixel == 0)
    # Beyond the distance criterion a point fails whatever the dose, and only how far it
    # fails is refined: every second step will do, at a quarter of the cost.
    coarse = (oy % 2 == 0) & (ox % 2 == 0)
    keep = np.where(r_sq <= 1.0, ~whole, coarse & (r_sq <= max_gamma**2))
    order = np.argsort(r_sq[keep], kind="stable")
    oy, ox, r_sq = oy[keep][order], ox[keep][order], r_sq[keep][order]

    y, x = np.nonzero(~np.isnan(gamma_map))
    best = gamma_map[y, x] ** 2
    ref = reference[y, x]
    scale = dose_scale[y, x]
    eval_flat = evaluated.ravel()

    for dy, dx, dist_sq in zip(oy, ox, r_sq, strict=True):
        # Farther offsets cannot improve a point whose gamma is below the distance term.
        active = best > dist_sq
        n_active = np.count_nonzero(active)
        if n_active == 0:
            break
        if n_active < 0.8 * active.size:
            gamma_map[y, x] = np.sqrt(best)
            y, x, best, ref, scale = (a[active] for a in (y, x, best, ref, scale))

        py, sub_y = divmod(int(dy), per_pixel)
        px, sub_x = divmod(int(dx), per_pixel)
        ey, ex = y + py, x + px
        inside = (ey >= 0) & (ey + (sub_y > 0) < H) & (ex >= 0) & (ex + (sub_x > 0) < W)
        corner = np.where(inside, ey * W + ex, 0)
        fy, fx = sub_y / per_pixel, sub_x / per_pixel
        dose = np.zeros(corner.size)
        for step, weight in (
            (0, (1 - fy) * (1 - fx)),
            (1, (1 - fy) * fx),
            (W, fy * (1 - fx)),
            (W + 1, fy * fx),
        ):
            if weight > 0:
                dose += weight * eval_flat.take(corner + step, mode="clip")
        gamma_sq = dist_sq + ((ref - dose) / scale) ** 2
        # fmin: a NaN dose is no match, rather than one that spreads.
        best = np.where(inside, np.fmin(best, gamma_sq), best)

    gamma_map[y, x] = np.sqrt(best)


def _criteria_label(dose_criteria: float, distance_criteria_mm: float, is_global: bool) -> str:
    """Label such as ``3%/3mm global``."""
    return f"{dose_criteria:g}%/{distance_criteria_mm:g}mm {'global' if is_global else 'local'}"


def _empty_result(
    shape: tuple[int, int],
    dose_criteria: float,
    distance_criteria_mm: float,
    pixel_size_mm: float,
    dose_threshold_pct: float,
    is_global: bool,
    interp_fraction: int,
) -> GammaResult:
    """Result for an analysis with no evaluable points: all-NaN map, 0 of 0 passed."""
    return GammaResult(
        gamma_map=np.full(shape, np.nan),
        pass_rate=0.0,
        criteria=_criteria_label(dose_criteria, distance_criteria_mm, is_global),
        dose_threshold_pct=dose_threshold_pct,
        points_evaluated=0,
        points_passed=0,
        metadata={
            "dose_criteria_pct": dose_criteria,
            "distance_criteria_mm": distance_criteria_mm,
            "pixel_size_mm": pixel_size_mm,
            "interp_fraction": int(interp_fraction),
        },
    )
