"""Micke et al. (2011) multichannel dose solver.

Based on:
    Micke A, Lewis DF, Yu X. "Multichannel film dosimetry with
    nonuniformity correction." Medical Physics. 2011;38(5):2523-2534.
    DOI: 10.1118/1.3576105

The defining idea of the method is a perturbation that is common to all
colour channels (film thickness, scanner response). The measured pixel value
in channel k is modelled as the calibrated response scaled by one factor
Delta that is shared by the channels:

    p_k = Delta * p_k(D)

so the dose seen by channel k, once the perturbation is removed, is
D_k(Delta) = D_k^-1(p_k / Delta). For each pixel, Delta is chosen to make the
channel doses agree as closely as possible,

    Delta* = argmin_Delta  Omega(Delta),
    Omega(Delta) = sum_k [ D_k(Delta) - Dbar(Delta) ]^2,

and the dose is the mean channel dose at that Delta, D = Dbar(Delta*).
The per-pixel Delta map is the "disturbance" of the film and scan.

Mayer et al. (2012) is the first-order (linearised) solution of the same
problem with an additive perturbation, so Micke and Mayer should give nearly
identical doses for small perturbations.

Note: releases up to 0.9.x shipped a solver under this name that minimised
sum_k (p_k - p_k(D))^2 over dose alone, with no perturbation term. That is a
plain least-squares fit and does not correct nonuniformity; it rejected
thickness variation slightly worse than the red channel alone.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chromadose.core.types import CalibrationResult, DoseMap, FilmScan, FitParams
from chromadose.core.utils import check_n_iterations

# Search interval for the perturbation factor. Real thickness and scanner
# perturbations are a few percent; the bounds stop pixels with no meaningful
# multichannel information (for example at the response asymptote) running away.
_DELTA_MIN = 0.8
_DELTA_MAX = 1.25


class MickeSolver:
    """Dose solver using the Micke et al. (2011) method.

    Solves, per pixel, for the dose and a channel-common multiplicative
    perturbation. Fully vectorised: a few Gauss-Newton iterations on Delta over
    the whole image at once.

    Parameters:
        n_iterations: Gauss-Newton iterations on the perturbation factor.
    """

    def __init__(self, n_iterations: int = 20) -> None:
        check_n_iterations(n_iterations)
        self.n_iterations = n_iterations

    def solve(self, film: FilmScan, calibration: CalibrationResult) -> DoseMap:
        """Convert scanned film to dose with nonuniformity correction.

        Parameters:
            film: Scanned film with normalized RGB channels.
            calibration: Fitted calibration result with rational function params.

        Returns:
            DoseMap with the corrected dose and per-channel (uncorrected) doses.
            ``metadata["disturbance"]`` holds the per-pixel perturbation factor
            Delta, ``metadata["residual_error"]`` the RMS spread of the corrected
            channel doses, and ``metadata["out_of_range"]`` a mask of pixels whose
            dose lies beyond the calibrated range.
        """
        _, d_max = calibration.dose_range
        params = (calibration.red, calibration.green, calibration.blue)
        pixels = (film.red, film.green, film.blue)

        # Per-channel doses without correction, for comparison.
        dose_r = np.clip(calibration.red.dose(film.red), 0, d_max * 1.5)
        dose_g = np.clip(calibration.green.dose(film.green), 0, d_max * 1.5)
        dose_b = np.clip(calibration.blue.dose(film.blue), 0, d_max * 1.5)

        delta = solve_perturbation(pixels, params, self.n_iterations)
        channel_doses = np.stack(
            [p.dose(px / delta) for p, px in zip(params, pixels, strict=True)], axis=0
        )
        dose_raw = channel_doses.mean(axis=0)
        residual = np.sqrt(np.mean((channel_doses - dose_raw) ** 2, axis=0))

        dose = np.clip(dose_raw, 0, d_max * 1.5)

        return DoseMap(
            dose=dose,
            uncertainty=residual,
            dose_r=dose_r,
            dose_g=dose_g,
            dose_b=dose_b,
            method="micke",
            metadata={
                "disturbance": delta,
                "residual_error": residual,
                "out_of_range": dose_raw > d_max,
            },
        )


def solve_perturbation(
    pixels: tuple[NDArray[np.floating], ...],
    params: tuple[FitParams, ...],
    n_iterations: int = 20,
) -> NDArray[np.floating]:
    """Find the channel-common perturbation factor Delta for every pixel.

    Minimises Omega(Delta) = sum_k (D_k(p_k / Delta) - mean_k D_k)^2 by
    Gauss-Newton on Delta, vectorised over the image. With the mean dose
    eliminated analytically this is a one-parameter least-squares problem.

    Parameters:
        pixels: Per-channel pixel arrays, all the same shape.
        params: Per-channel calibration parameters, same order as ``pixels``.
        n_iterations: Number of Gauss-Newton iterations.

    Returns:
        Array of Delta, the same shape as each pixel array.
    """
    check_n_iterations(n_iterations)
    shape = np.shape(pixels[0])
    delta = np.ones(shape, dtype=np.float64)
    pix = [np.asarray(p, dtype=np.float64) for p in pixels]

    for _ in range(n_iterations):
        scaled = [p / delta for p in pix]
        doses = np.stack([fp.dose(x) for fp, x in zip(params, scaled, strict=True)])
        # d D_k / d Delta = D_k'(p_k/Delta) * (-p_k / Delta^2)
        grads = np.stack([
            fp.ddose_dpixel(x) * (-x / delta) for fp, x in zip(params, scaled, strict=True)
        ])
        res = doses - doses.mean(axis=0)
        jac = grads - grads.mean(axis=0)
        jtj = np.sum(jac * jac, axis=0)
        jtr = np.sum(jac * res, axis=0)
        step = np.where(jtj > 1e-30, jtr / np.where(jtj > 1e-30, jtj, 1.0), 0.0)
        # Damp very large steps; Delta only moves by a few percent in practice.
        step = np.clip(step, -0.05, 0.05)
        delta = np.clip(delta - step, _DELTA_MIN, _DELTA_MAX)

    return delta
