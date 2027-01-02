"""Film-to-TPS dose registration (spatial alignment).

When comparing a film measurement to a TPS dose distribution, the two
must be spatially aligned. This module provides:

1. Manual registration: specify known landmark positions
2. Automatic registration: optimize translation/rotation to minimize
   dose difference or maximize gamma pass rate

The registration model supports rigid transformations (translation + rotation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


@dataclass(frozen=True)
class RegistrationResult:
    """Result of a spatial registration.

    Attributes:
        dx_mm: Translation in x (columns) in mm.
        dy_mm: Translation in y (rows) in mm.
        angle_deg: Rotation angle in degrees (counter-clockwise).
        registered: The registered (transformed) evaluated dose map.
        cost: Final cost function value: for `register_auto` the mean squared dose difference, in Gy^2.
    """

    dx_mm: float
    dy_mm: float
    angle_deg: float
    registered: NDArray[np.floating]
    cost: float


def _check_image(name: str, image: NDArray[np.floating]) -> None:
    if image.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {image.shape}")


def _check_pixel_size(pixel_size_mm: float) -> None:
    if not np.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError(f"pixel_size_mm must be finite and > 0, got {pixel_size_mm}")


def _check_limit(name: str, value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def apply_rigid_transform(
    image: NDArray[np.floating],
    dx_px: float,
    dy_px: float,
    angle_deg: float,
) -> NDArray[np.floating]:
    """Apply a rigid transformation (translation + rotation) to a 2D image.

    Rotation is about the image center, followed by translation.
    Uses bilinear interpolation via scipy.ndimage.map_coordinates.

    Parameters:
        image: 2D array, shape (H, W).
        dx_px: Translation in x (columns) in pixels.
        dy_px: Translation in y (rows) in pixels.
        angle_deg: Rotation in degrees (counter-clockwise).

    Returns:
        Transformed image, same shape, with zeros at out-of-bounds regions.
    """
    return _transform(image, dx_px, dy_px, angle_deg, mode="constant")


def _transform(
    image: NDArray[np.floating],
    dx_px: float,
    dy_px: float,
    angle_deg: float,
    mode: Literal["constant", "nearest"],
) -> NDArray[np.floating]:
    """`apply_rigid_transform` with a choice of out-of-bounds values (zero or the nearest edge pixel)."""
    _check_image("image", image)
    # map_coordinates keeps the type of its input, which would round a whole-number map.
    if not np.issubdtype(image.dtype, np.floating):
        image = image.astype(np.float64)
    H, W = image.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0  # between the centres of the outer pixels

    # Build output coordinate grid
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)

    # Center, rotate, uncenter, then translate
    angle_rad = np.deg2rad(-angle_deg)  # inverse mapping
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    # Inverse transform: for each output pixel, find the input pixel
    yc = yy - cy - dy_px
    xc = xx - cx - dx_px

    src_y = cos_a * yc - sin_a * xc + cy
    src_x = sin_a * yc + cos_a * xc + cx

    # Without the rounding, -1e-15 instead of 0 puts an edge pixel out of bounds.
    src_y, src_x = np.round(src_y, 9), np.round(src_x, 9)

    return map_coordinates(image, [src_y, src_x], order=1, mode=mode, cval=0.0)


def register_auto(
    reference: NDArray[np.floating],
    evaluated: NDArray[np.floating],
    pixel_size_mm: float = 1.0,
    max_shift_mm: float = 10.0,
    max_angle_deg: float = 5.0,
    dose_threshold_pct: float = 10.0,
) -> RegistrationResult:
    """Automatically register evaluated dose to reference by minimizing
    the sum of squared dose differences.

    Parameters:
        reference: Reference dose (e.g. TPS), shape (H, W).
        evaluated: Evaluated dose (e.g. film), shape (H, W).
        pixel_size_mm: Pixel size in mm.
        max_shift_mm: Maximum allowed translation in mm.
        max_angle_deg: Maximum allowed rotation in degrees.
        dose_threshold_pct: Exclude points below this % of max dose.

    Returns:
        RegistrationResult with optimal transformation and registered image.
    """
    _check_image("reference", reference)
    _check_image("evaluated", evaluated)
    if reference.shape != evaluated.shape:
        raise ValueError(
            f"Shape mismatch: reference {reference.shape} vs evaluated {evaluated.shape}"
        )
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(evaluated)):
        raise ValueError("reference and evaluated must contain only finite values")
    _check_pixel_size(pixel_size_mm)
    _check_limit("max_shift_mm", max_shift_mm)
    _check_limit("max_angle_deg", max_angle_deg)
    if not np.isfinite(dose_threshold_pct) or not 0 <= dose_threshold_pct <= 100:
        raise ValueError(f"dose_threshold_pct must be in [0, 100], got {dose_threshold_pct}")

    if not np.issubdtype(reference.dtype, np.floating):
        reference = reference.astype(np.float64)

    max_shift_px = max_shift_mm / pixel_size_mm
    thresh = dose_threshold_pct / 100.0 * np.max(reference)
    mask = reference >= thresh
    # The optimizer stops when the cost barely changes per pixel, in absolute terms. In Gy that is
    # already so at the start for a dose of 0.1 Gy, so work relative to the maximum dose.
    peak = float(np.max(np.abs(reference))) or 1.0

    def cost(params: NDArray[np.floating]) -> float:
        dx_px, dy_px, angle = params
        # Repeat the edge pixels rather than fill with zeros: with zeros, a field that reaches
        # the image edge makes the cost jump at any shift, and the optimizer never leaves (0, 0, 0).
        transformed = _transform(evaluated, dx_px, dy_px, angle, mode="nearest")
        diff = (reference - transformed)[mask] / peak
        return float(np.mean(diff ** 2))

    # Optimize
    result = minimize(
        cost,
        x0=[0.0, 0.0, 0.0],
        method="L-BFGS-B",
        bounds=[
            (-max_shift_px, max_shift_px),
            (-max_shift_px, max_shift_px),
            (-max_angle_deg, max_angle_deg),
        ],
    )

    dx_px, dy_px, angle_deg = result.x
    registered = apply_rigid_transform(evaluated, dx_px, dy_px, angle_deg)

    return RegistrationResult(
        dx_mm=dx_px * pixel_size_mm,
        dy_mm=dy_px * pixel_size_mm,
        angle_deg=angle_deg,
        registered=registered,
        cost=float(result.fun) * peak**2,
    )


def register_manual(
    evaluated: NDArray[np.floating],
    dx_mm: float,
    dy_mm: float,
    angle_deg: float = 0.0,
    pixel_size_mm: float = 1.0,
) -> RegistrationResult:
    """Apply a manual rigid registration to the evaluated dose map.

    Parameters:
        evaluated: Evaluated dose, shape (H, W).
        dx_mm: Translation in x (mm).
        dy_mm: Translation in y (mm).
        angle_deg: Rotation angle in degrees.
        pixel_size_mm: Pixel size in mm.

    Returns:
        RegistrationResult with the transformed image.
    """
    _check_pixel_size(pixel_size_mm)
    dx_px = dx_mm / pixel_size_mm
    dy_px = dy_mm / pixel_size_mm
    registered = apply_rigid_transform(evaluated, dx_px, dy_px, angle_deg)

    return RegistrationResult(
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        angle_deg=angle_deg,
        registered=registered,
        cost=0.0,
    )
