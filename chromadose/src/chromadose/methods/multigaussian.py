"""Multigaussian method (Mendez et al., 2018) for multichannel film dosimetry.

Based on:
    Mendez I, Polsak A, Hudej R, Casar B. "The Multigaussian method: a new
    approach to mitigating spatial heterogeneities with multichannel
    radiochromic film dosimetry." Phys. Med. Biol. 2018;63(17):175013.
    arXiv: 1804.03885

THIS IS THE FIRST OPEN-SOURCE IMPLEMENTATION OF THIS METHOD.

The Multigaussian method models the joint probability distribution of the
response vector (pixel values across all color channels) as a multivariate
Gaussian distribution at each dose level:

    p(x | D) = N(x; μ(D), Σ(D))

Where:
    x = response vector [R, G, B] (or [R_pre, G_pre, B_pre, R, G, B] with pre-scan)
    μ(D) = mean response vector at dose D
    Σ(D) = covariance matrix of response at dose D

Dose estimation is by maximum likelihood (equivalently, minimize the
Mahalanobis distance plus log-determinant of covariance):

    D* = argmin_D [ (x - μ(D))ᵀ Σ(D)⁻¹ (x - μ(D)) + ln|Σ(D)| ]

Key advantages over Micke/Mayer:
    - Uses the FULL covariance structure (not just per-channel info)
    - Naturally handles correlations between channels
    - Can incorporate pre-irradiation scans (6-channel mode)
    - Provides principled uncertainty from the probabilistic model

Implementation notes (where this differs from a literal transcription):
    - mu(D) per channel uses the Micke rational model fitted to the calibration
      means where the channel responds to dose, and a monotone cubic (PCHIP)
      spline otherwise (for example the pre-irradiation channels). Mendez et al.
      use natural cubic splines; piecewise-linear interpolation, used up to
      0.9.x, biased doses by several percent between calibration points.
    - Sigma(D) is interpolated linearly between calibration doses. A convex
      combination of covariance matrices stays positive definite, and the
      inverse and log-determinant are computed from the interpolated Sigma, so
      the three stay consistent.
    - The negative log-likelihood includes its factor 1/2, so the curvature
      gives the standard uncertainty sigma_D = (d^2 NLL / dD^2)^(-1/2) directly.
    - The dose is found by a grid search followed by parabolic refinement to
      well below 1 mGy, over [min calibrated dose, 1.5 x max calibrated dose].
      Doses above the calibrated range are flagged in metadata["out_of_range"].

The 0.8-1.2% figures reported by Mendez et al. come from their own
implementation and data (with lateral scanner correction); chromadose has not
yet reproduced them on measured films.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from chromadose.calibration.curves import fit_rational
from chromadose.core.types import CalibrationResult, DoseMap, FilmScan, FitParams

MeanModel = Literal["auto", "rational", "spline", "linear"]

_TYPE = "multigaussian"
_VERSION = 1


class MultigaussianCalibration:
    """Calibration data for the Multigaussian method.

    Stores the mean response vector and covariance matrix at each calibration
    dose and models them as continuous functions of dose.

    Parameters:
        doses: Calibration doses in Gy, shape (n_doses,).
        pixel_samples: Per-ROI pixel values for each dose level.
            Shape (n_doses, n_samples, n_channels).
            n_samples = number of pixels sampled from each calibration ROI.
            n_channels = 3 (RGB) or 6 (RGB pre + RGB post).
        mean_model: How mu(D) is modelled per channel. ``"auto"`` (default) fits
            the rational model where the channel responds to dose and uses a
            PCHIP spline otherwise; ``"rational"`` requires the rational fit for
            every dose-dependent channel; ``"spline"`` uses PCHIP throughout;
            ``"linear"`` reproduces the piecewise-linear behaviour of 0.9.x.
    """

    def __init__(
        self,
        doses: NDArray[np.floating],
        pixel_samples: NDArray[np.floating],
        mean_model: MeanModel = "auto",
    ) -> None:
        doses = np.asarray(doses, dtype=np.float64)
        pixel_samples = np.asarray(pixel_samples, dtype=np.float64)
        if pixel_samples.ndim != 3 or pixel_samples.shape[0] != doses.shape[0]:
            raise ValueError(
                "pixel_samples must have shape (n_doses, n_samples, n_channels), "
                f"got {pixel_samples.shape} for {doses.shape[0]} doses"
            )
        if doses.shape[0] < 2:
            raise ValueError("at least two calibration doses are required")
        if mean_model not in ("auto", "rational", "spline", "linear"):
            raise ValueError(f"unknown mean_model {mean_model!r}")

        sort_idx = np.argsort(doses)
        self.doses = doses[sort_idx]
        self.pixel_samples = pixel_samples[sort_idx]
        self.n_doses = len(self.doses)
        self.n_channels = self.pixel_samples.shape[2]
        self.mean_model = mean_model

        self.means = np.mean(self.pixel_samples, axis=1)
        self.covs = np.zeros((self.n_doses, self.n_channels, self.n_channels))
        for i in range(self.n_doses):
            cov = np.atleast_2d(np.cov(self.pixel_samples[i], rowvar=False))
            # Small relative ridge keeps Sigma positive definite when a channel
            # is (nearly) constant within an ROI.
            ridge = 1e-6 * max(float(np.trace(cov)) / self.n_channels, 1e-12)
            self.covs[i] = cov + np.eye(self.n_channels) * ridge

        # Kept for backward compatibility and inspection.
        self.cov_invs = np.linalg.inv(self.covs)
        self.log_dets = np.linalg.slogdet(self.covs)[1]

        self.channel_models: list[str] = []
        self._rational: list[FitParams | None] = []
        self._splines: list[PchipInterpolator | None] = []
        for k in range(self.n_channels):
            self._build_mean_model(k)

    # ------------------------------------------------------------------ mean
    def _responds_to_dose(self, k: int) -> bool:
        """True if channel k is a dose-dependent (post-irradiation) channel.

        In 6-channel calibrations the first three channels are the pre-irradiation
        scan, which does not depend on dose. Otherwise a channel counts as
        dose-dependent if its means are monotone in dose and change by much more
        than their standard error.
        """
        if self.n_channels == 6 and k < 3:
            return False
        means = self.means[:, k]
        steps = np.diff(means)
        if not (np.all(steps < 0) or np.all(steps > 0)):
            return False
        n_samples = self.pixel_samples.shape[1]
        std_err = float(np.sqrt(np.max(self.covs[:, k, k]) / n_samples))
        return float(np.ptp(means)) > 20.0 * std_err

    def _build_mean_model(self, k: int) -> None:
        model = self.mean_model
        rational: FitParams | None = None
        if model in ("auto", "rational") and self.n_doses >= 3 and self._responds_to_dose(k):
            try:
                rational = fit_rational(self.doses, self.means[:, k])
            except RuntimeError:
                if model == "rational":
                    raise
            if rational is not None:
                fitted = rational.pixel(self.doses)
                tol = 3.0 * float(np.sqrt(np.max(self.covs[:, k, k]))) + 1e-6
                if not np.all(np.isfinite(fitted)) or np.max(np.abs(fitted - self.means[:, k])) > tol:
                    if model == "rational":
                        raise RuntimeError(
                            f"rational fit for channel {k} misses the calibration means"
                        )
                    rational = None
        self._rational.append(rational)
        if rational is not None:
            self._splines.append(None)
            self.channel_models.append("rational")
        elif model == "linear":
            self._splines.append(None)
            self.channel_models.append("linear")
        else:
            self._splines.append(PchipInterpolator(self.doses, self.means[:, k], extrapolate=False))
            self.channel_models.append("spline")

    def _mean_channel(self, k: int, dose: NDArray[np.floating]) -> NDArray[np.floating]:
        rational = self._rational[k]
        if rational is not None:
            return rational.pixel(dose)
        # Splines and linear interpolation hold their end values outside the
        # calibrated range rather than extrapolate.
        clipped = np.clip(dose, self.doses[0], self.doses[-1])
        spline = self._splines[k]
        if spline is not None:
            return np.asarray(spline(clipped), dtype=np.float64)
        return np.interp(clipped, self.doses, self.means[:, k])

    def mean_vec(self, dose: NDArray[np.floating]) -> NDArray[np.floating]:
        """Mean response vectors at an array of doses, shape dose.shape + (n_channels,)."""
        d = np.asarray(dose, dtype=np.float64)
        return np.stack([self._mean_channel(k, d) for k in range(self.n_channels)], axis=-1)

    def mean_at(self, dose: float) -> NDArray[np.floating]:
        """Mean response vector at a given dose."""
        return self.mean_vec(np.asarray(dose, dtype=np.float64))

    # ------------------------------------------------------------ covariance
    def cov_vec(self, dose: NDArray[np.floating]) -> NDArray[np.floating]:
        """Covariance matrices at an array of doses (linear in Sigma, held at the ends)."""
        d = np.clip(np.asarray(dose, dtype=np.float64), self.doses[0], self.doses[-1])
        j = np.clip(np.searchsorted(self.doses, d, side="right") - 1, 0, self.n_doses - 2)
        d0 = self.doses[j]
        d1 = self.doses[j + 1]
        w = ((d - d0) / (d1 - d0))[..., None, None]
        return (1.0 - w) * self.covs[j] + w * self.covs[j + 1]

    def cov_at(self, dose: float) -> NDArray[np.floating]:
        """Covariance matrix at a given dose."""
        return self.cov_vec(np.asarray(dose, dtype=np.float64))

    def cov_inv_at(self, dose: float) -> NDArray[np.floating]:
        """Inverse covariance matrix at a given dose."""
        return np.linalg.inv(self.cov_at(dose))

    def log_det_at(self, dose: float) -> float:
        """Log-determinant of the covariance at a given dose."""
        return float(np.linalg.slogdet(self.cov_at(dose))[1])

    # ------------------------------------------------------------ likelihood
    def nll(self, pixels: NDArray[np.floating], dose: NDArray[np.floating] | float) -> NDArray[np.floating]:
        """Negative log-likelihood (up to a constant) of pixels at given dose(s).

        NLL(x, D) = 1/2 [ (x - mu(D))^T Sigma(D)^-1 (x - mu(D)) + ln|Sigma(D)| ]

        Parameters:
            pixels: (N, n_channels) pixel values.
            dose: A scalar dose, or one dose per pixel with shape (N,).

        Returns:
            (N,) negative log-likelihood values.
        """
        d = np.asarray(dose, dtype=np.float64)
        diff = pixels - self.mean_vec(d)
        cov = self.cov_vec(d)
        if cov.ndim == 2:
            mahal = np.sum(diff @ np.linalg.inv(cov) * diff, axis=1)
            log_det = float(np.linalg.slogdet(cov)[1])
        else:
            mahal = np.sum(diff * np.linalg.solve(cov, diff[..., None])[..., 0], axis=1)
            log_det = np.linalg.slogdet(cov)[1]
        return 0.5 * (mahal + log_det)

    # ------------------------------------------------------------- persist
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready description of the calibration.

        Everything else (means, covariances, mean models) is derived from the
        doses and pixel samples, so those are what is stored. Loading rebuilds
        the same calibration exactly. The file grows with the number of
        sampled pixels.
        """
        return {
            "type": _TYPE,
            "version": _VERSION,
            "mean_model": self.mean_model,
            "doses": self.doses.tolist(),
            "pixel_samples": self.pixel_samples.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultigaussianCalibration:
        """Rebuild a calibration from :meth:`to_dict` output."""
        if data.get("type") != _TYPE:
            raise ValueError(f"not a chromadose multigaussian calibration (type {data.get('type')!r})")
        version = data.get("version")
        if version != _VERSION:
            raise ValueError(f"unsupported multigaussian calibration version {version!r}")
        return cls(
            doses=np.asarray(data["doses"], dtype=np.float64),
            pixel_samples=np.asarray(data["pixel_samples"], dtype=np.float64),
            mean_model=data.get("mean_model", "auto"),
        )

    def save(self, path: str | Path) -> None:
        """Save to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> MultigaussianCalibration:
        """Load from a JSON file written by :meth:`save`.

        Raises:
            ValueError: If the file is not valid JSON or lacks a required key.
        """
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not a valid multigaussian calibration file (not JSON): {exc}") from exc
        try:
            return cls.from_dict(data)
        except KeyError as exc:
            raise ValueError(
                f"{path} is not a valid multigaussian calibration file: missing key {exc.args[0]!r}"
            ) from exc
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"{path} is not a valid multigaussian calibration file: {exc}") from exc

    @classmethod
    def from_film_rois(
        cls,
        doses: NDArray[np.floating],
        films: list[FilmScan],
        rois: list[tuple[int, int, int, int]],
        pre_films: list[FilmScan] | None = None,
        mean_model: MeanModel = "auto",
    ) -> MultigaussianCalibration:
        """Build calibration from film scans and ROI definitions.

        Parameters:
            doses: Dose values in Gy, one per ROI.
            films: Post-irradiation film scans.
            rois: List of (x, y, width, height) tuples for each dose level.
            pre_films: Optional pre-irradiation scans. If provided, builds
                a 6-channel calibration [R_pre, G_pre, B_pre, R_post, G_post, B_post].
            mean_model: See the class docstring.

        Returns:
            MultigaussianCalibration with per-dose statistics (3 or 6 channels).
        """
        pixel_samples_list = []

        for i, (x, y, w, h) in enumerate(rois):
            film = films[i] if len(films) > 1 else films[0]
            r_roi = film.red[y : y + h, x : x + w].flatten()
            g_roi = film.green[y : y + h, x : x + w].flatten()
            b_roi = film.blue[y : y + h, x : x + w].flatten()

            if pre_films is not None:
                pre = pre_films[i] if len(pre_films) > 1 else pre_films[0]
                rp = pre.red[y : y + h, x : x + w].flatten()
                gp = pre.green[y : y + h, x : x + w].flatten()
                bp = pre.blue[y : y + h, x : x + w].flatten()
                samples = np.column_stack([rp, gp, bp, r_roi, g_roi, b_roi])
            else:
                samples = np.column_stack([r_roi, g_roi, b_roi])

            pixel_samples_list.append(samples)

        # Equalise sample counts by taking evenly spaced pixels across each ROI,
        # rather than its first rows, so no ROI is sampled from one edge only.
        min_samples = min(s.shape[0] for s in pixel_samples_list)
        pixel_samples = np.array([
            s[np.linspace(0, s.shape[0] - 1, min_samples).astype(int)]
            for s in pixel_samples_list
        ])

        return cls(doses=np.asarray(doses), pixel_samples=pixel_samples, mean_model=mean_model)


class MultigaussianSolver:
    """Dose solver using the Multigaussian method (Mendez 2018).

    Parameters:
        mg_cal: The Multigaussian calibration.
        n_grid: Points in the initial dose grid search.
        n_refine: Parabolic refinement iterations after the grid search.
    """

    def __init__(
        self, mg_cal: MultigaussianCalibration, n_grid: int = 150, n_refine: int = 8
    ) -> None:
        self.mg_cal = mg_cal
        self.n_grid = n_grid
        self.n_refine = n_refine

    def solve(self, film: FilmScan, calibration: CalibrationResult) -> DoseMap:
        """Convert scanned film to dose using Multigaussian MLE (3-channel).

        Parameters:
            film: Scanned film with normalized RGB channels.
            calibration: Standard calibration (used for dose range and per-channel doses).

        Returns:
            DoseMap with Multigaussian-optimized dose and its standard uncertainty.
        """
        if self.mg_cal.n_channels != 3:
            raise ValueError(
                f"3-channel solve requires a 3-channel calibration, "
                f"but calibration has {self.mg_cal.n_channels} channels; use solve_6channel"
            )
        H, W = film.shape
        pixels_flat = film.rgb.reshape(-1, 3)
        return self._dose_map(pixels_flat, film, calibration, H, W, "multigaussian")

    def solve_6channel(
        self,
        film: FilmScan,
        pre_film: FilmScan,
        calibration: CalibrationResult,
    ) -> DoseMap:
        """Convert scanned film to dose using 6-channel Multigaussian MLE.

        Uses both pre-irradiation and post-irradiation scans. The response vector
        is [R_pre, G_pre, B_pre, R_post, G_post, B_post].

        Parameters:
            film: Post-irradiation film scan.
            pre_film: Pre-irradiation film scan (same film, scanned before exposure).
            calibration: Standard calibration (for dose range and per-channel comparison).

        Returns:
            DoseMap with 6-channel Multigaussian-optimized dose.
        """
        if self.mg_cal.n_channels != 6:
            raise ValueError(
                f"6-channel solve requires a 6-channel calibration, "
                f"but calibration has {self.mg_cal.n_channels} channels"
            )
        H, W = film.shape
        pixels_6ch = np.stack([
            pre_film.red, pre_film.green, pre_film.blue,
            film.red, film.green, film.blue,
        ], axis=-1)
        return self._dose_map(pixels_6ch.reshape(-1, 6), film, calibration, H, W, "multigaussian-6ch")

    def _dose_map(
        self,
        pixels_flat: NDArray[np.floating],
        film: FilmScan,
        calibration: CalibrationResult,
        H: int,
        W: int,
        method: str,
    ) -> DoseMap:
        d_min, d_max = calibration.dose_range
        lo = min(d_min, float(self.mg_cal.doses[0]))
        hi = 1.5 * max(d_max, float(self.mg_cal.doses[-1]))
        cal_max = max(d_max, float(self.mg_cal.doses[-1]))

        dose_r = np.clip(calibration.red.dose(film.red), 0, d_max * 1.5)
        dose_g = np.clip(calibration.green.dose(film.green), 0, d_max * 1.5)
        dose_b = np.clip(calibration.blue.dose(film.blue), 0, d_max * 1.5)

        dose, uncertainty = self._solve_from_pixels(pixels_flat, lo, hi)

        return DoseMap(
            dose=dose.reshape(H, W),
            uncertainty=uncertainty.reshape(H, W),
            dose_r=dose_r,
            dose_g=dose_g,
            dose_b=dose_b,
            method=method,
            metadata={
                "out_of_range": (dose > cal_max).reshape(H, W),
                "mean_models": list(self.mg_cal.channel_models),
            },
        )

    def _solve_from_pixels(
        self,
        pixels_flat: NDArray[np.floating],
        lo: float,
        hi: float,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Maximum-likelihood dose and its standard uncertainty for every pixel.

        1. Grid search over [lo, hi], keeping a running minimum (no N x n_grid array).
        2. Parabolic refinement through three points, shrinking the bracket each step.
        3. Uncertainty from the curvature of the NLL at the optimum.

        Returns:
            Tuple of (dose, uncertainty), each shape (N,).
        """
        cal = self.mg_cal
        n = pixels_flat.shape[0]
        grid = np.linspace(lo, hi, self.n_grid)
        step = float(grid[1] - grid[0])

        best_val = np.full(n, np.inf)
        best_dose = np.full(n, lo)
        for d in grid:
            f = cal.nll(pixels_flat, float(d))
            better = f < best_val
            best_val = np.where(better, f, best_val)
            best_dose = np.where(better, d, best_dose)

        dose = best_dose
        h = step
        for _ in range(self.n_refine):
            f0 = cal.nll(pixels_flat, dose)
            fm = cal.nll(pixels_flat, np.clip(dose - h, lo, hi))
            fp = cal.nll(pixels_flat, np.clip(dose + h, lo, hi))
            curv = fm - 2.0 * f0 + fp
            safe = np.where(curv > 1e-300, curv, 1.0)
            shift = np.where(curv > 1e-300, 0.5 * h * (fm - fp) / safe, 0.0)
            # Without positive curvature, step towards the lower neighbour.
            downhill = np.where(fm < fp, -h, h)
            shift = np.where(curv > 1e-300, np.clip(shift, -h, h),
                             np.where(np.minimum(fm, fp) < f0, downhill, 0.0))
            dose = np.clip(dose + shift, lo, hi)
            h /= 3.0

        hu = step / 2.0
        f0 = cal.nll(pixels_flat, dose)
        fm = cal.nll(pixels_flat, dose - hu)
        fp = cal.nll(pixels_flat, dose + hu)
        d2 = (fm - 2.0 * f0 + fp) / hu**2
        uncertainty = np.where(d2 > 1e-12, 1.0 / np.sqrt(np.where(d2 > 1e-12, d2, 1.0)), np.nan)
        return dose, uncertainty
