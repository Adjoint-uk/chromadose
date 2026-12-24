"""Simulated film calibrations from many lots, and the estimators that use them.

No multi-lot calibration scans are available to the project yet. This module
generates them from a hierarchical model, so that calibration methods and
designs can be tested before real data arrive. ``calibration_design.py`` uses it.

Model (natural log of the normalised pixel value, channel k, film i, lot l):

    p_k(D) = s_k + (p0_k - s_k) * t_k / (t_k + D)            rational curve, as in chromadose
    phi_l  = (ln p0, ln t, ln s) per channel ~ N(phi_bar, Omega)              lot level
    ln p_ik = (1 + delta_i) ln p_k(D_i (1 + e_i)) + g_k + eps_ik

    delta_i  film thickness: one relative change of optical density for all channels
    e_i      delivered-dose error of a calibration film (output, positioning)
    g_k      scan-session gain
    eps_ik   what is left in the mean of a region of interest, independent per channel

The covariance of a film reading is therefore one shared factor plus channel
noise (the one-factor form of Mendez et al. 2014, arXiv:1401.1603).

Where the default sizes come from is stated next to each one below. Those marked
ASSUMED have no published value that we found, and need checking on real scans.
The model has no lateral scanner response, film ageing or post-irradiation growth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from chromadose.core.types import FilmScan, FitParams

Array = NDArray[np.float64]

# Rational fits (0 to 9 Gy, 7 doses) to a measured red, green, blue film calibration: the
# maintainer's own film, analysed in gafchromic2.nb and gafchromic_converted.md at the repo root.
CURVES = (
    FitParams(r=1.93515, s=0.03669, t=2.95594),
    FitParams(r=3.84505, s=0.00711, t=5.96275),
    FitParams(r=3.99831, s=0.07030, t=10.63601),
)


def _phi(curves: tuple[FitParams, ...]) -> Array:
    return np.array([[np.log(c.r / c.t), np.log(c.t), np.log(c.s)] for c in curves]).ravel()


@dataclass(frozen=True)
class Truth:
    """What the simulated film and scanner do. SDs are relative (0.01 = 1 %)."""

    phi_bar: Array = field(default_factory=lambda: _phi(CURVES))
    # Lot spread of the dose scale t (R, G, B). Set so that the coefficient of variation of net OD
    # between lots is about 10 % at 6 Gy in red and green and at 16 Gy in blue, the doses above which
    # Liu et al. 2023 (doi:10.1002/mp.16593) found 10 % or less for 14 EBT3 lots over 5 years.
    lot_sd_t: tuple[float, float, float] = (0.19, 0.15, 0.19)
    lot_sd_p0: float = 0.02  # ASSUMED: unexposed pixel value between lots
    lot_sd_s: float = 0.05  # ASSUMED: high-dose limit between lots
    channel_corr: float = 0.0  # Liu et al. 2023 found no correlation between channels
    # Sheets of one lot differ by under 1 % (review: PMC12672139; background OD under 0.8 %: arXiv:1212.0807).
    thickness_sd: float = 0.007
    # Scan-to-scan SD of the EBT3 response is 0.09 to 0.17 % (Lewis and Devic 2015, OSTI 22482334).
    channel_sd: float = 0.002
    # Unexposed pixel value between sessions: 0.3 % (doi:10.1007/s13246-024-01430-z).
    session_sd: float = 0.003
    dose_sd: float = 0.005  # ASSUMED: film-to-film error of the delivered calibration dose
    # Departure of the real curve from the rational form: a smooth relative change of net OD,
    # different in each lot and channel. 0 = the rational form is exact.
    shape_sd: float = 0.0
    lot_shift: float = 0.0  # the new lot sits this many lot SDs from the mean in ln t, all channels

    def lot_sd(self) -> Array:
        return np.array([[self.lot_sd_p0, st, self.lot_sd_s] for st in self.lot_sd_t]).ravel()

    def omega(self) -> Array:
        sd = self.lot_sd()
        corr = np.eye(9)
        for i in range(9):
            for j in range(9):
                if i != j and i % 3 == j % 3:
                    corr[i, j] = self.channel_corr
        return corr * np.outer(sd, sd)


@dataclass(frozen=True)
class Noise:
    """The film and scan noise an estimator assumes."""

    thickness_sd: float
    channel_sd: float
    dose_sd: float

    @classmethod
    def of(cls, truth: Truth) -> Noise:
        return cls(truth.thickness_sd, truth.channel_sd, truth.dose_sd)


@dataclass(frozen=True)
class Lots:
    """A batch of lots: rational parameters (B, 9) and shape departures (B, 3, 2)."""

    phi: Array
    shape: Array

    def log_pixel(self, dose: Array) -> Array:
        """True ln pixel value at ``dose`` (B, n); returns (B, n, 3)."""
        lnp = log_curve(self.phi, dose)
        p0 = self.phi[:, None, 0::3]
        # Two smooth bumps in ln(1 + D), each with unit mean square over 0 to 10 Gy or so.
        u = np.log1p(np.maximum(dose, 0.0)) / np.log(11.0)
        basis = np.sqrt(2.0) * np.stack([np.sin(2 * np.pi * u), np.sin(3 * np.pi * u)], axis=-1) / np.sqrt(2.0)
        rel = np.einsum("bnj,bkj->bnk", basis, self.shape)
        return p0 + (lnp - p0) * (1.0 + rel)


def log_curve(phi: Array, dose: Array) -> Array:
    """ln of the rational curve. phi (B, 9), dose (B, n) -> (B, n, 3)."""
    p0, t, s = (np.exp(phi[:, None, j::3]) for j in range(3))
    return np.log(s + (p0 - s) * t / (t + dose[..., None]))


def _curve_and_jacobians(phi: Array, dose: Array) -> tuple[Array, Array, Array]:
    """ln p (B, n, 3), d ln p / dD (B, n, 3) and d ln p_k / d phi_k (B, n, 3, 3)."""
    p0, t, s = (np.exp(phi[:, None, j::3]) for j in range(3))
    d = dose[..., None]
    w = t / (t + d)
    p = s + (p0 - s) * w
    slope = -(p0 - s) * w / (t + d) / p
    jac = np.stack([p0 * w, (p0 - s) * w * d / (t + d), s * (1.0 - w)], axis=-1) / p[..., None]
    return np.log(p), slope, jac


def _expand(jac: Array) -> Array:
    """(B, n, 3, 3) per-channel derivatives -> (B, n, 3, 9) Jacobian."""
    full = np.zeros((*jac.shape[:2], 3, 9))
    for k in range(3):
        full[:, :, k, 3 * k : 3 * k + 3] = jac[:, :, k]
    return full


def film_cov(lnp: Array, slope: Array, dose: Array, noise: Noise, dose_error: bool, scans: int = 1) -> Array:
    """Covariance (B, n, 3, 3) of the ln reading of a film. ``scans=2`` when a strip corrected the session."""
    cov = noise.thickness_sd**2 * lnp[..., :, None] * lnp[..., None, :]
    cov = cov + scans * noise.channel_sd**2 * np.eye(3)
    if dose_error:
        g = slope * dose[..., None] * noise.dose_sd
        cov = cov + g[..., :, None] * g[..., None, :]
    return cov


def draw_lots(truth: Truth, n: int, rng: np.random.Generator, new: bool = False) -> Lots:
    """Draw ``n`` lots. ``new=True`` applies ``lot_shift`` (the lot being calibrated)."""
    phi = truth.phi_bar + rng.standard_normal((n, 9)) @ np.linalg.cholesky(truth.omega()).T
    if new:
        phi[:, 1::3] += truth.lot_shift * np.array(truth.lot_sd_t)
    return Lots(phi, truth.shape_sd * rng.standard_normal((n, 3, 2)))


def scan_films(
    lots: Lots, dose: Array, truth: Truth, rng: np.random.Generator, calibration: bool = True
) -> Array:
    """ln readings (B, n, 3) of films at nominal ``dose`` (B, n).

    Calibration films share one session, whose gain becomes part of the lot's curve.
    Other films (``calibration=False``) are scanned in a later session with their true
    dose, and corrected by the ratio of two scans of the same unexposed strip.
    Reusing one strip matters: a fresh strip would add its own thickness error.
    """
    b, n = dose.shape
    real = dose * (1.0 + truth.dose_sd * rng.standard_normal((b, n))) if calibration else dose
    lnp = lots.log_pixel(real) * (1.0 + truth.thickness_sd * rng.standard_normal((b, n, 1)))
    lnp = lnp + truth.channel_sd * rng.standard_normal((b, n, 3))
    if not calibration:  # the strip removes the gain and adds scan noise of its own
        lnp = lnp + truth.channel_sd * rng.standard_normal((b, n, 3))
    return lnp


def session_gain(n: int, truth: Truth, rng: np.random.Generator) -> Array:
    """ln gain of a calibration session (n, 1, 3)."""
    return truth.session_sd * rng.standard_normal((n, 1, 3))


def film_image(
    lnp: Array, rng: np.random.Generator, side: int = 40, pixel_noise: float = 0.004, dpi: int = 150
) -> FilmScan:
    """A strip of uniform square patches as a FilmScan, one per film; ``lnp`` is (n, 3).

    The pixel noise default is the 150 dpi value of Mendez et al. (arXiv:1608.05254), about 0.4 %.
    """
    img = np.exp(np.repeat(lnp, side, axis=0))[:, None, :] * (
        1.0 + pixel_noise * rng.standard_normal((side * len(lnp), side, 3))
    )
    return FilmScan(red=img[..., 0], green=img[..., 1], blue=img[..., 2], dpi=dpi)


@dataclass(frozen=True)
class Prior:
    """Normal prior on phi: mean (B or 1, 9), precision (B or 1, 9, 9)."""

    mean: Array
    precision: Array


def weak_prior(truth: Truth) -> Prior:
    """What a calibration that knows nothing about other lots may assume: typical EBT3, very loosely."""
    sd = np.tile([0.5, 1.0, 1.0], 3)
    return Prior(truth.phi_bar[None], np.diag(1.0 / sd**2)[None])


def known_prior(truth: Truth) -> Prior:
    """The population the lots were drawn from: the limit of very many past lots."""
    gain = np.zeros((9, 9))
    for k in range(3):  # a session gain moves ln p0 and ln s of a channel together
        for i in (0, 2):
            for j in (0, 2):
                gain[3 * k + i, 3 * k + j] = truth.session_sd**2
    return Prior(truth.phi_bar[None], np.linalg.inv(truth.omega() + gain)[None])


def fit_lot(y: Array, dose: Array, prior: Prior, noise: Noise, n_iter: int = 12) -> tuple[Array, Array]:
    """Posterior mode (B, 9) and Laplace covariance (B, 9, 9) of a lot's curve from its films."""
    b = len(y)
    mean = np.broadcast_to(prior.mean, (b, 9))
    phi = mean.copy()
    hess = np.zeros((b, 9, 9))
    for _ in range(n_iter):
        lnp, slope, jac = _curve_and_jacobians(phi, dose)
        full = _expand(jac)
        w = np.linalg.inv(film_cov(lnp, slope, dose, noise, dose_error=True))
        jw = np.einsum("bnki,bnkl->bnil", full, w)
        hess = np.einsum("bnil,bnlj->bij", jw, full) + prior.precision
        grad = np.einsum("bnil,bnl->bi", jw, y - lnp) + np.einsum(
            "bij,bj->bi", np.broadcast_to(prior.precision, (b, 9, 9)), mean - phi
        )
        phi = phi + np.clip(np.linalg.solve(hess, grad[..., None])[..., 0], -0.5, 0.5)
    return phi, np.linalg.inv(hess)


def fit_population(y: Array, dose: Array, truth: Truth, noise: Noise, n_em: int = 25) -> Prior:
    """Empirical-Bayes population from past lots; ``y`` is (R, L, n, 3), one set of L lots per replicate.

    EM with a Laplace step per lot. Omega is diagonal: ten or so lots cannot support 45
    covariances. The variances are widened by (1 + 1/L)(L - 1)/(L - 3), the variance of the
    Student t predictive for a new lot, because mean and spread are themselves estimates.
    """
    r, n_lots, n, _ = y.shape
    if n_lots < 4:
        raise ValueError("need at least 4 past lots to estimate a spread")
    flat_y = y.reshape(r * n_lots, n, 3)
    flat_d = np.broadcast_to(dose, (r * n_lots, n))
    mean = np.broadcast_to(truth.phi_bar, (r, 9)).copy()
    var = np.broadcast_to(np.tile([0.1, 0.3, 0.3], 3) ** 2, (r, 9)).copy()
    for _ in range(n_em):
        precision = np.repeat(np.eye(9) / var[:, None, :], n_lots, axis=0)
        phi, cov = fit_lot(flat_y, flat_d, Prior(np.repeat(mean, n_lots, axis=0), precision), noise, n_iter=4)
        phi = phi.reshape(r, n_lots, 9)
        post = np.diagonal(cov, axis1=1, axis2=2).reshape(r, n_lots, 9)
        mean = phi.mean(axis=1)
        var = np.maximum((((phi - mean[:, None]) ** 2) + post).sum(axis=1) / (n_lots - 1), 1e-8)
    var = var * (1.0 + 1.0 / n_lots) * (n_lots - 1) / (n_lots - 3)
    return Prior(mean, np.eye(9) / var[:, None, :])


def read_dose(
    y: Array,
    phi: Array,
    cov: Array | None,
    noise: Noise,
    affine: tuple[Array, Array] | None = None,
    n_iter: int = 25,
) -> tuple[Array, Array]:
    """Dose and its standard uncertainty (B, n) from ln readings (B, n, 3).

    Generalised least squares on the three channels. ``cov`` is the calibration uncertainty from
    :func:`fit_lot`, carried into the dose. ``affine=(a, b)`` applies p -> a + b p per channel to the curve.
    """
    dose = np.full(y.shape[:2], 2.0)
    info = np.ones_like(dose)
    for _ in range(n_iter):
        lnp, slope, jac = _curve_and_jacobians(phi, dose)
        if affine is not None:
            a, b = affine
            p = np.exp(lnp)
            q = np.maximum(a[:, None] + b[:, None] * p, 1e-6)
            slope = slope * b[:, None] * p / q
            lnp = np.log(q)
        total = film_cov(lnp, slope, dose, noise, dose_error=False, scans=2)
        if cov is not None:
            full = _expand(jac)
            total = total + np.einsum("bnki,bij,bnlj->bnkl", full, cov, full)
        ws = np.linalg.solve(total, slope[..., None])[..., 0]
        info = np.sum(ws * slope, axis=-1)
        step = np.sum(ws * (y - lnp), axis=-1) / info
        dose = np.clip(dose + np.clip(step, -1.5, 1.5), -0.3, 25.0)
    return dose, 1.0 / np.sqrt(info)


def rescale(y0: Array, y1: Array, phi_ref: Array, dose1: Array) -> tuple[Array, Array]:
    """Two-point rescaling of a reference curve, p -> a + b p, through an unexposed and one exposed film.

    The recalibration step of the one-scan protocol (Lewis et al. 2012, Med Phys 39:6339), here
    applied to a curve from another lot. ``y0``, ``y1`` are (B, 3).
    """
    ref = np.exp(log_curve(phi_ref, np.stack([np.zeros_like(dose1), dose1], axis=1)))
    b = (np.exp(y1) - np.exp(y0)) / (ref[:, 1] - ref[:, 0])
    return np.exp(y0) - b * ref[:, 0], b
