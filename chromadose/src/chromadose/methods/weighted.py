"""Noise-weighted multichannel solver and its spatially smoothed variant.

Both solvers use the same per-pixel model as Micke et al. (2011): the reading
in channel k is the calibrated response times one factor Delta common to all
channels (film thickness, scanner gain), plus independent pixel noise. In log
pixel space this is linear in the perturbation:

    ln p_k = ln f_k(D) + delta + eps_k,   delta = ln Delta,
    eps_k ~ N(0, (sigma_k / p_k)^2)

``WeightedSolver`` fits D and delta per pixel by generalised least squares,
weighting each channel by its inverse noise variance. With an optional normal
prior of standard deviation ``perturbation_sd`` on delta it is the normal model
of Mendez et al. (2014); ``perturbation_sd=inf`` (the default) leaves delta free,
which is Micke's correction with noise weighting, and ``perturbation_sd=0``
removes it, giving the inverse-variance weighted channel combination.

    Mendez I, Peterlin P, Hudej R, Strojnik A, Casar B. "On multichannel film
    dosimetry with channel-independent perturbations." Med Phys.
    2014;41(1):011705. arXiv:1401.1603

Removing delta pixel by pixel costs noise: the dose noise is multiplied by
1 / selectivity, where selectivity is the sine of the noise-whitened angle
between the dose sensitivity vector d ln f / dD and the all-ones vector (the
net analyte signal of chemometrics). For EBT3 that cost is about 2.5x at
0.1 Gy rising to about 4x at 8 Gy, and no pixel-wise estimator avoids it.

``SmoothedPerturbationSolver`` avoids it by using space. Thickness varies
slowly across a sheet, while pixel noise is white, so it estimates delta per
pixel with delta free, low-pass filters that map, and refits the dose with the
smoothed delta held fixed. This is the anticorrelated noise reduction used for
dual-energy CT material images:

    Kalender WA, Klotz E, Kostaridou L. "An algorithm for noise suppression in
    dual energy CT material density images." IEEE Trans Med Imaging.
    1988;7(3):218-224. DOI: 10.1109/42.7785

In simulation (1% thickness variation with a 5 mm correlation length, 0.2%
pixel noise, 150 dpi) it kept the thickness rejection of Micke while cutting
the total dose error at 1 Gy from 5.3% (Micke) to 1.4%. The gain falls when the
thickness varies on a scale close to the kernel width. The thickness spectrum
of real film has not been measured in chromadose; the default 1 mm kernel is a
starting point, not a validated value.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from chromadose.core.types import CalibrationResult, DoseMap, FilmScan, FitParams
from chromadose.core.utils import check_n_iterations

# Pixel values are floored here before taking logs.
_MIN_PIXEL = 1e-6
# Floor for an estimated per-channel noise SD (normalised pixel units). Stops a
# perfectly flat or heavily quantised channel getting an infinite weight.
_MIN_NOISE = 1e-5
_MAD_TO_SD = 1.4826


def estimate_pixel_noise(film: FilmScan) -> NDArray[np.floating]:
    """Estimate the per-channel pixel noise SD from the film itself.

    Uses the median absolute difference between horizontally adjacent pixels,
    which a smooth dose distribution or slow thickness variation barely
    affects, and which edges and dust affect little because the median is
    robust.

    When the noise is not much larger than one step between pixel values, as in
    an 8-bit scan, that median can only be zero or a whole step. The root mean
    square of the differences, without those of edges and dust, is used then.

    Returns:
        Array of three SDs, [red, green, blue], in normalised pixel units. They
        include the rounding of pixel values to steps.
    """
    sds = []
    for ch in (film.red, film.green, film.blue):
        arr = np.asarray(ch, dtype=np.float64)
        if arr.shape[1] > 1:
            diff = np.diff(arr, axis=1)
        elif arr.shape[0] > 1:
            diff = np.diff(arr, axis=0)
        else:
            sds.append(_MIN_NOISE)
            continue
        diff = diff[np.isfinite(diff)]
        dev = np.abs(diff - np.median(diff)) if diff.size else np.zeros(1)
        sd = _MAD_TO_SD * float(np.median(dev))
        step = _pixel_step(arr)
        if sd < 3.0 * step:
            sd = float(np.sqrt(np.mean(dev[dev <= 5.0 * max(sd, step)] ** 2)))
            # Rounding alone leaves an error spread evenly over one step.
            sd = max(sd, step / np.sqrt(6.0))
        sds.append(max(sd / np.sqrt(2.0), _MIN_NOISE))
    return np.asarray(sds)


def _pixel_step(channel: NDArray[np.floating]) -> float:
    """Smallest difference between neighbouring pixels of a channel, leaving out equal ones; 0 if all are equal.

    Taken along each axis, and the larger used: a lateral correction changes
    the values from column to column, but along a column the steps remain.
    """
    steps = []
    for axis in (0, 1):
        diff = np.abs(np.diff(channel, axis=axis))
        diff = diff[diff > 1e-9]  # NaN is left out too; smaller is rounding error
        steps.append(float(diff.min()) if diff.size else 0.0)
    return max(steps)


def _noise_array(noise: float | NDArray[np.floating] | None, film: FilmScan) -> NDArray[np.floating]:
    if noise is None:
        return estimate_pixel_noise(film)
    sig = np.broadcast_to(np.asarray(noise, dtype=np.float64), (3,)).copy()
    if np.any(~np.isfinite(sig)) or np.any(sig <= 0):
        raise ValueError(f"noise must be positive and finite, got {noise!r}")
    return sig


def _log_response(
    params: tuple[FitParams, ...], dose: NDArray[np.floating]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """ln f_k(D) and d ln f_k / dD for each channel, stacked on axis 0."""
    g, gp = [], []
    for p in params:
        f = np.maximum(p.pixel(dose), _MIN_PIXEL)
        g.append(np.log(f))
        gp.append(p.dpixel_ddose(dose) / f)
    return np.stack(g), np.stack(gp)


def fit_dose_and_perturbation(
    pixels: tuple[NDArray[np.floating], ...],
    params: tuple[FitParams, ...],
    noise: NDArray[np.floating],
    dose_bounds: tuple[float, float],
    perturbation_sd: float = np.inf,
    delta_fixed: NDArray[np.floating] | None = None,
    dose_start: NDArray[np.floating] | None = None,
    n_iterations: int = 25,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Per-pixel generalised least squares for dose and the log perturbation.

    Gauss-Newton on D with delta eliminated analytically, vectorised over the
    image.

    Parameters:
        pixels: Per-channel pixel arrays, all the same shape.
        params: Per-channel calibration parameters, same order.
        noise: Per-channel pixel noise SD, shape (3,).
        dose_bounds: (low, high) bounds on the dose during iteration.
        perturbation_sd: Prior SD of delta = ln Delta. ``inf`` leaves it free,
            0 removes it.
        delta_fixed: If given, delta is known (an array like the pixels) and
            only the dose is fitted; ``perturbation_sd`` is then ignored.
        dose_start: Starting dose; defaults to the red-channel dose.
        n_iterations: Gauss-Newton iterations.

    Returns:
        (dose, delta, dose_sd, delta_var): the fitted dose, the log
        perturbation, the standard uncertainty of the dose from the linearised
        model, and the variance of delta (inf where delta is fixed or removed
        from the model, or not identifiable).
    """
    x = np.maximum(np.stack([np.asarray(p, dtype=np.float64) for p in pixels]), _MIN_PIXEL)
    y = np.log(x)
    sig = np.asarray(noise, dtype=np.float64).reshape(-1, *([1] * (x.ndim - 1)))
    w = (x / sig) ** 2  # inverse variance in log space
    sw = w.sum(axis=0)
    if perturbation_sd is None or np.isinf(perturbation_sd):
        k = np.ones_like(sw)
        lam = 0.0
    elif perturbation_sd <= 0:
        k = np.zeros_like(sw)
        lam = np.inf
    else:
        lam = 1.0 / perturbation_sd**2
        k = sw / (lam + sw)

    check_n_iterations(n_iterations)
    lo, hi = dose_bounds
    if dose_start is None:
        dose = np.clip(params[0].dose(x[0]), lo, hi)
    else:
        dose = np.clip(np.asarray(dose_start, dtype=np.float64), lo, hi)
    dose = np.where(np.isfinite(dose), dose, 0.0)
    max_step = 0.25 * max(hi - lo, 1e-6)

    for _ in range(n_iterations):
        g, gp = _log_response(params, dose)
        r = y - g
        if delta_fixed is not None:
            r = r - delta_fixed
            num = np.sum(w * gp * r, axis=0)
            den = np.sum(w * gp * gp, axis=0)
        else:
            wr = np.sum(w * r, axis=0)
            wg = np.sum(w * gp, axis=0)
            num = np.sum(w * gp * r, axis=0) - k * wg * wr / sw
            den = np.sum(w * gp * gp, axis=0) - k * wg * wg / sw
        ok = den > 1e-30
        step = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
        dose = np.clip(dose + np.clip(step, -max_step, max_step), lo, hi)

    g, gp = _log_response(params, dose)
    r = y - g
    a = np.sum(w * gp * gp, axis=0)
    b = np.sum(w * gp, axis=0)
    if delta_fixed is not None:
        delta = np.asarray(delta_fixed, dtype=np.float64) * np.ones_like(dose)
        info = a
        delta_var = np.full_like(dose, np.inf)
    else:
        delta = np.sum(w * r, axis=0) / (lam + sw) if lam != np.inf else np.zeros_like(dose)
        info = a - k * b * b / sw
        if lam == 0.0:
            det = a * sw - b * b
            delta_var = np.where(det > 1e-30, a / np.where(det > 1e-30, det, 1.0), np.inf)
        else:
            delta_var = np.full_like(dose, np.inf)
    dose_sd = np.where(info > 1e-30, 1.0 / np.sqrt(np.where(info > 1e-30, info, 1.0)), np.nan)
    return dose, delta, dose_sd, delta_var


def _dose_bounds(calibration: CalibrationResult) -> tuple[float, float]:
    d_min, d_max = calibration.dose_range
    return (min(d_min, 0.0) - 0.1 * d_max, 1.5 * d_max)


def _channel_doses(
    film: FilmScan, calibration: CalibrationResult
) -> tuple[NDArray[np.floating], ...]:
    _, d_max = calibration.dose_range
    return tuple(
        np.clip(p.dose(px), 0, d_max * 1.5)
        for p, px in ((calibration.red, film.red), (calibration.green, film.green),
                      (calibration.blue, film.blue))
    )


class WeightedSolver:
    """Noise-weighted multichannel solver (generalised least squares).

    Parameters:
        noise: Per-channel pixel noise SD in normalised pixel units, a scalar
            or [red, green, blue]. ``None`` (default) estimates it from the film
            with ``estimate_pixel_noise``.
        perturbation_sd: Prior SD of the log perturbation delta (0.01 is a 1%
            thickness variation). ``inf`` (default) leaves it free, as Micke
            does; 0 removes it.
        n_iterations: Gauss-Newton iterations.
    """

    method_name = "weighted"

    def __init__(
        self,
        noise: float | NDArray[np.floating] | None = None,
        perturbation_sd: float = np.inf,
        n_iterations: int = 25,
    ) -> None:
        if perturbation_sd is None or perturbation_sd < 0:
            raise ValueError("perturbation_sd must be >= 0 (inf for a free perturbation)")
        self.noise = noise
        self.perturbation_sd = perturbation_sd
        check_n_iterations(n_iterations)
        self.n_iterations = n_iterations

    def solve(self, film: FilmScan, calibration: CalibrationResult) -> DoseMap:
        """Convert scanned film to dose with noise-weighted nonuniformity correction.

        Returns:
            DoseMap with the dose and its standard uncertainty from pixel noise.
            ``metadata["disturbance"]`` is the per-pixel perturbation factor
            Delta (as in ``MickeSolver``), ``metadata["noise"]`` the per-channel
            noise SDs used, and ``metadata["out_of_range"]`` flags doses beyond
            the calibrated range.
        """
        _, d_max = calibration.dose_range
        params = (calibration.red, calibration.green, calibration.blue)
        pixels = (film.red, film.green, film.blue)
        sig = _noise_array(self.noise, film)
        dose, delta, dose_sd, _ = fit_dose_and_perturbation(
            pixels, params, sig, _dose_bounds(calibration),
            perturbation_sd=self.perturbation_sd, n_iterations=self.n_iterations,
        )
        dose_r, dose_g, dose_b = _channel_doses(film, calibration)
        return DoseMap(
            dose=np.clip(dose, 0, d_max * 1.5),
            uncertainty=dose_sd,
            dose_r=dose_r,
            dose_g=dose_g,
            dose_b=dose_b,
            method=self.method_name,
            metadata={
                "disturbance": np.exp(delta),
                "noise": sig,
                "perturbation_sd": self.perturbation_sd,
                "out_of_range": dose > d_max,
            },
        )


class SmoothedPerturbationSolver:
    """Multichannel solver that smooths the thickness perturbation before solving.

    1. Fit dose and the log perturbation delta per pixel, delta free, with
       noise weighting (as ``WeightedSolver``).
    2. Low-pass filter the delta map with a Gaussian kernel, weighting each
       pixel by the precision of its delta estimate (normalised convolution),
       so pixels with little multichannel information count for little.
    3. Refit the dose per pixel with the smoothed delta held fixed.

    Parameters:
        smoothing_mm: Gaussian kernel SD in mm. Choose it shorter than the scale
            on which film thickness varies and longer than a few pixels.
        noise: Per-channel pixel noise SD; ``None`` estimates it from the film.
        n_iterations: Gauss-Newton iterations for each fit.
    """

    method_name = "smoothed"

    def __init__(
        self,
        smoothing_mm: float = 1.0,
        noise: float | NDArray[np.floating] | None = None,
        n_iterations: int = 25,
    ) -> None:
        if not smoothing_mm > 0:
            raise ValueError("smoothing_mm must be positive")
        self.smoothing_mm = smoothing_mm
        self.noise = noise
        check_n_iterations(n_iterations)
        self.n_iterations = n_iterations

    def solve(self, film: FilmScan, calibration: CalibrationResult) -> DoseMap:
        """Convert scanned film to dose with a spatially smoothed perturbation.

        Returns:
            DoseMap with the dose and its standard uncertainty from pixel noise
            (the error left in the smoothed perturbation is not included).
            ``metadata["disturbance"]`` is the smoothed perturbation factor
            Delta, ``metadata["disturbance_raw"]`` the unsmoothed per-pixel one,
            ``metadata["smoothing_px"]`` the kernel SD in pixels.
        """
        if film.dpi_assumed:
            warnings.warn(
                "The film's resolution was not read from the file, so the "
                f"{self.smoothing_mm} mm smoothing kernel may not be the size intended.",
                stacklevel=2,
            )
        _, d_max = calibration.dose_range
        params = (calibration.red, calibration.green, calibration.blue)
        pixels = (film.red, film.green, film.blue)
        sig = _noise_array(self.noise, film)
        bounds = _dose_bounds(calibration)

        dose1, delta1, _, delta_var = fit_dose_and_perturbation(
            pixels, params, sig, bounds, perturbation_sd=np.inf, n_iterations=self.n_iterations,
        )
        smoothing_px = self.smoothing_mm / film.pixel_size_mm
        if smoothing_px > max(film.shape):
            # Smoothing over more than the film changes nothing, and the kernel can fill the memory.
            raise ValueError(
                f"smoothing_mm is {self.smoothing_mm:g}, longer than the film "
                f"({max(film.shape) * film.pixel_size_mm:.0f} mm)"
            )
        weight = np.where(np.isfinite(delta_var) & np.isfinite(delta1),
                          1.0 / np.where(np.isfinite(delta_var), np.maximum(delta_var, 1e-30), 1.0), 0.0)
        # Pixels beyond the calibrated range carry an unreliable delta.
        weight = np.where((dose1 > d_max) | (dose1 < bounds[0] + 1e-9), 0.0, weight)
        num = gaussian_filter(weight * np.where(weight > 0, delta1, 0.0), smoothing_px, mode="nearest")
        den = gaussian_filter(weight, smoothing_px, mode="nearest")
        delta_s = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)

        dose, _, dose_sd, _ = fit_dose_and_perturbation(
            pixels, params, sig, bounds, delta_fixed=delta_s, dose_start=dose1,
            n_iterations=self.n_iterations,
        )
        dose_r, dose_g, dose_b = _channel_doses(film, calibration)
        return DoseMap(
            dose=np.clip(dose, 0, d_max * 1.5),
            uncertainty=dose_sd,
            dose_r=dose_r,
            dose_g=dose_g,
            dose_b=dose_b,
            method=self.method_name,
            metadata={
                "disturbance": np.exp(delta_s),
                "disturbance_raw": np.exp(delta1),
                "noise": sig,
                "smoothing_mm": self.smoothing_mm,
                "smoothing_px": smoothing_px,
                "out_of_range": dose > d_max,
            },
        )
