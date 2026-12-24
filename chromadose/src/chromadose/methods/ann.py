"""Neural network dose solver (Chang et al., 2021/2025).

Based on:
    Chang L, et al. "Adaptive calibration of Gafchromic EBT3 film using
    generalized additive neural networks." Sci. Rep. 2025;15(1):8208.
    (The architecture here is a plain feedforward ensemble, not the GANN of
    that paper.)

This implements a lightweight feedforward neural network that maps
RGB pixel values directly to dose. Key advantages:

- Can learn nonlinear calibration relationships without rational function assumptions
- Potentially batch-independent when trained on multiple film batches
- Uncertainty estimation via ensemble of networks

Architecture:
    Input:  [R, G, B] pixel values (3 neurons)
    Hidden: 2 layers of 32 neurons each, ReLU activation
    Output: dose (1 neuron, linear while training; negative doses are set to 0 when predicting)

This implementation uses pure numpy + scipy, with no extra dependencies and no GPU support.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from chromadose.core.types import CalibrationResult, DoseMap, FilmScan, check_doses, check_finite_rows

_TYPE = "ann"
_VERSION = 1
_MAX_STARTS = 10  # training attempts per network before fit() gives up


@dataclass
class ANNWeights:
    """Weights for a feedforward neural network.

    Architecture: input(3) -> hidden1(n_hidden) -> hidden2(n_hidden) -> output(1)
    """

    W1: NDArray[np.floating]  # (3, n_hidden)
    b1: NDArray[np.floating]  # (n_hidden,)
    W2: NDArray[np.floating]  # (n_hidden, n_hidden)
    b2: NDArray[np.floating]  # (n_hidden,)
    W3: NDArray[np.floating]  # (n_hidden, 1)
    b3: NDArray[np.floating]  # (1,)

    @property
    def n_hidden(self) -> int:
        return self.W1.shape[1]

    @property
    def n_params(self) -> int:
        return sum(w.size for w in [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3])

    def to_vector(self) -> NDArray[np.floating]:
        """Flatten all weights into a single parameter vector."""
        return np.concatenate([
            self.W1.ravel(), self.b1.ravel(),
            self.W2.ravel(), self.b2.ravel(),
            self.W3.ravel(), self.b3.ravel(),
        ])

    @classmethod
    def from_vector(cls, vec: NDArray[np.floating], n_input: int = 3, n_hidden: int = 32) -> ANNWeights:
        """Reconstruct weights from a flat parameter vector."""
        idx = 0

        W1 = vec[idx:idx + n_input * n_hidden].reshape(n_input, n_hidden)
        idx += n_input * n_hidden
        b1 = vec[idx:idx + n_hidden]
        idx += n_hidden

        W2 = vec[idx:idx + n_hidden * n_hidden].reshape(n_hidden, n_hidden)
        idx += n_hidden * n_hidden
        b2 = vec[idx:idx + n_hidden]
        idx += n_hidden

        W3 = vec[idx:idx + n_hidden * 1].reshape(n_hidden, 1)
        idx += n_hidden * 1
        b3 = vec[idx:idx + 1]

        return cls(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)

    def to_dict(self) -> dict[str, Any]:
        """Weights as lists, keyed by name."""
        return {k: getattr(self, k).tolist() for k in ("W1", "b1", "W2", "b2", "W3", "b3")}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ANNWeights:
        """Rebuild weights from :meth:`to_dict` output."""
        return cls(**{k: np.asarray(data[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3")})

    @classmethod
    def random_init(cls, n_input: int = 3, n_hidden: int = 32, seed: int = 42) -> ANNWeights:
        """He initialization for ReLU networks."""
        rng = np.random.default_rng(seed)
        return cls(
            W1=rng.normal(0, np.sqrt(2.0 / n_input), (n_input, n_hidden)),
            b1=np.zeros(n_hidden),
            W2=rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n_hidden)),
            b2=np.zeros(n_hidden),
            W3=rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, 1)),
            b3=np.zeros(1),
        )


def _check_positive_int(name: str, value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is an integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _relu(x: NDArray[np.floating]) -> NDArray[np.floating]:
    return np.maximum(0, x)


def _forward(rgb: NDArray[np.floating], weights: ANNWeights) -> NDArray[np.floating]:
    """Forward pass: RGB pixels -> dose.

    Parameters:
        rgb: (N, 3) pixel values.
        weights: Network weights.

    Returns:
        (N,) predicted dose values.
    """
    return _relu(_raw_output(rgb, weights))  # Non-negative dose


def _raw_output(rgb: NDArray[np.floating], weights: ANNWeights) -> NDArray[np.floating]:
    """Output of the last layer before negative doses are set to 0, shape (N,)."""
    h1 = _relu(rgb @ weights.W1 + weights.b1)       # (N, n_hidden)
    h2 = _relu(h1 @ weights.W2 + weights.b2)        # (N, n_hidden)
    return (h2 @ weights.W3 + weights.b3).ravel()


def _is_constant(weights: ANNWeights) -> bool:
    """True if the network gives one dose over the whole range of normalised pixel values."""
    axis = np.linspace(-2.0, 2.0, 5)
    grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    return float(np.ptp(_forward(grid, weights))) == 0.0


def _loss_and_grad(
    rgb: NDArray[np.floating], target: NDArray[np.floating], weights: ANNWeights
) -> tuple[float, NDArray[np.floating]]:
    """Mean squared error of :func:`_raw_output` and its gradient by backpropagation.

    The error is taken before negative outputs are set to 0. With the clipped
    output, a point that falls below 0 has no gradient, so a network could
    read zero over a whole range of doses and never recover.

    Parameters:
        rgb: (N, 3) normalised pixel values.
        target: (N,) normalised doses.
        weights: Network weights.

    Returns:
        The loss, and its gradient in the order of :meth:`ANNWeights.to_vector`.
        The ReLU derivative at exactly 0 is taken as 0.
    """
    z1 = rgb @ weights.W1 + weights.b1
    h1 = _relu(z1)
    z2 = h1 @ weights.W2 + weights.b2
    h2 = _relu(z2)
    residual = (h2 @ weights.W3 + weights.b3).ravel() - target

    d_out = (2.0 / len(target) * residual)[:, None]              # (N, 1)
    d2 = (d_out @ weights.W3.T) * (z2 > 0)                        # (N, n_hidden)
    d1 = (d2 @ weights.W2.T) * (z1 > 0)                           # (N, n_hidden)
    grad = ANNWeights(
        W1=rgb.T @ d1, b1=d1.sum(axis=0),
        W2=h1.T @ d2, b2=d2.sum(axis=0),
        W3=h2.T @ d_out, b3=d_out.sum(axis=0),
    )
    return float(np.mean(residual ** 2)), grad.to_vector()


class ANNCalibration:
    """Train a neural network for film-to-dose calibration.

    Parameters:
        n_hidden: Number of neurons in each hidden layer.
        n_ensemble: Number of networks to train for uncertainty estimation.
        max_iter: Maximum L-BFGS-B iterations per network.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        n_hidden: int = 32,
        n_ensemble: int = 5,
        max_iter: int = 500,
        seed: int = 42,
    ) -> None:
        _check_positive_int("n_hidden", n_hidden)
        _check_positive_int("n_ensemble", n_ensemble)
        _check_positive_int("max_iter", max_iter)
        self.n_hidden = n_hidden
        self.n_ensemble = n_ensemble
        self.max_iter = max_iter
        self.seed = seed
        self.ensemble: list[ANNWeights] = []

    def fit(
        self,
        pixels: NDArray[np.floating],
        doses: NDArray[np.floating],
    ) -> ANNCalibration:
        """Train the network ensemble on calibration data.

        Parameters:
            pixels: (N, 3) RGB pixel values from calibration ROIs.
            doses: (N,) corresponding doses in Gy.

        Returns:
            self, for method chaining.

        Raises:
            ValueError: If the inputs are invalid, or a network cannot be
                trained to fit better than a constant.
        """
        pixels = np.asarray(pixels, dtype=np.float64)
        doses = np.asarray(doses, dtype=np.float64)
        if pixels.ndim != 2 or pixels.shape[1] != 3:
            raise ValueError(f"pixels must have shape (N, 3), got {pixels.shape}")
        if doses.ndim != 1 or doses.shape[0] != pixels.shape[0]:
            raise ValueError(
                f"doses must have shape ({pixels.shape[0]},) to match pixels, got {doses.shape}"
            )
        if pixels.shape[0] < 2:
            raise ValueError(f"pixels and doses need at least 2 points, got {pixels.shape[0]}")
        check_finite_rows("pixels", pixels)
        check_doses(doses)

        self.ensemble = []
        rng = np.random.default_rng(self.seed)

        # Normalize inputs for better convergence
        self._pixel_mean = np.mean(pixels, axis=0)
        self._pixel_std = np.std(pixels, axis=0)
        self._pixel_std = np.where(self._pixel_std > 1e-8, self._pixel_std, 1.0)
        self._dose_scale = np.max(doses) if np.max(doses) > 0 else 1.0

        pixels_norm = (pixels - self._pixel_mean) / self._pixel_std
        doses_norm = doses / self._dose_scale

        for _ in range(self.n_ensemble):
            seed_i = int(rng.integers(0, 2**31))

            # Bootstrap sampling for diversity
            n = len(doses)
            idx = rng.choice(n, size=n, replace=True)
            px_boot = pixels_norm[idx]
            d_boot = doses_norm[idx]

            self.ensemble.append(self._train_network(px_boot, d_boot, seed_i))

        return self

    def _train_network(
        self, pixels: NDArray[np.floating], target: NDArray[np.floating], seed: int
    ) -> ANNWeights:
        """Train one network, starting again if it learns nothing.

        The output bias starts at the mean dose. A network whose hidden units
        all close learns only a constant; one that fits no better than a
        constant is retrained from another start.

        Raises:
            ValueError: If no start gives a network better than a constant.
        """
        spread = float(np.var(target))  # loss of the best constant prediction

        def loss_and_grad(vec: NDArray[np.floating]) -> tuple[float, NDArray[np.floating]]:
            w = ANNWeights.from_vector(vec, n_input=3, n_hidden=self.n_hidden)
            return _loss_and_grad(pixels, target, w)

        for attempt in range(_MAX_STARTS):
            start = ANNWeights.random_init(n_input=3, n_hidden=self.n_hidden, seed=seed + attempt)
            start.b3 = np.array([float(np.mean(target))])
            result = minimize(
                loss_and_grad, start.to_vector(),
                method="L-BFGS-B", jac=True,
                options={"maxiter": self.max_iter, "ftol": 1e-10},
            )
            if spread == 0 or float(result.fun) < spread:
                return ANNWeights.from_vector(result.x, n_input=3, n_hidden=self.n_hidden)
        raise ValueError(
            f"ANN calibration failed: after {_MAX_STARTS} starts no network fitted the doses "
            "better than a constant; check that pixels and doses match, or increase max_iter"
        )

    def predict(
        self, pixels: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Predict dose from pixel values using the ensemble.

        Parameters:
            pixels: (N, 3) RGB pixel values.

        Returns:
            Tuple of (mean_dose, uncertainty) each shape (N,).
        """
        if not self.ensemble:
            raise ValueError("this ANN calibration has not been fitted; call fit() first")
        pixels_norm = (pixels - self._pixel_mean) / self._pixel_std

        predictions = np.array([
            _forward(pixels_norm, w) * self._dose_scale
            for w in self.ensemble
        ])  # (n_ensemble, N)

        mean_dose = np.mean(predictions, axis=0)
        uncertainty = np.std(predictions, axis=0)

        return mean_dose, uncertainty

    # ------------------------------------------------------------- persist
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready description of a trained calibration.

        Holds the architecture, the input normalisation, the dose scale and
        every ensemble member's weights and biases. Raises ``ValueError`` if
        the calibration has not been fitted.
        """
        if not self.ensemble:
            raise ValueError("cannot save an ANN calibration that has not been fitted")
        return {
            "type": _TYPE,
            "version": _VERSION,
            "architecture": {"n_input": 3, "n_hidden": self.n_hidden, "n_layers": 2},
            "n_ensemble": self.n_ensemble,
            "max_iter": self.max_iter,
            "seed": self.seed,
            "normalisation": {
                "pixel_mean": np.asarray(self._pixel_mean).tolist(),
                "pixel_std": np.asarray(self._pixel_std).tolist(),
                "dose_scale": float(self._dose_scale),
            },
            "ensemble": [w.to_dict() for w in self.ensemble],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ANNCalibration:
        """Rebuild a trained calibration from :meth:`to_dict` output.

        Warns if a network predicts the same dose for every pixel value, which
        calibrations fitted by earlier versions can contain (#130).
        """
        if data.get("type") != _TYPE:
            raise ValueError(f"not a chromadose ANN calibration (type {data.get('type')!r})")
        version = data.get("version")
        if version != _VERSION:
            raise ValueError(f"unsupported ANN calibration version {version!r}")
        arch = data["architecture"]
        if arch.get("n_input") != 3 or arch.get("n_layers") != 2:
            raise ValueError(f"unsupported ANN architecture {arch!r}")
        cal = cls(
            n_hidden=int(arch["n_hidden"]),
            n_ensemble=int(data["n_ensemble"]),
            max_iter=int(data["max_iter"]),
            seed=int(data["seed"]),
        )
        norm = data["normalisation"]
        cal._pixel_mean = np.asarray(norm["pixel_mean"], dtype=np.float64)
        cal._pixel_std = np.asarray(norm["pixel_std"], dtype=np.float64)
        cal._dose_scale = float(norm["dose_scale"])
        cal.ensemble = [ANNWeights.from_dict(w) for w in data["ensemble"]]
        n_constant = sum(_is_constant(w) for w in cal.ensemble)
        if n_constant:
            warnings.warn(
                f"{n_constant} of {len(cal.ensemble)} networks in this ANN calibration never trained "
                "and give one dose for every pixel value, so doses are wrong; fit the calibration again",
                UserWarning,
                stacklevel=2,
            )
        return cal

    def save(self, path: str | Path) -> None:
        """Save to a JSON file (no pickle)."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> ANNCalibration:
        """Load from a JSON file written by :meth:`save`.

        Raises:
            ValueError: If the file is not valid JSON or lacks a required key.
        """
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not a valid ANN calibration file (not JSON): {exc}") from exc
        try:
            return cls.from_dict(data)
        except KeyError as exc:
            raise ValueError(
                f"{path} is not a valid ANN calibration file: missing key {exc.args[0]!r}"
            ) from exc
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"{path} is not a valid ANN calibration file: {exc}") from exc


class ANNSolver:
    """Dose solver using a trained neural network.

    Parameters:
        ann_cal: A trained ANNCalibration instance.
    """

    def __init__(self, ann_cal: ANNCalibration) -> None:
        self.ann_cal = ann_cal

    def solve(self, film: FilmScan, calibration: CalibrationResult) -> DoseMap:
        """Convert scanned film to dose using the neural network.

        Parameters:
            film: Scanned film with normalized RGB channels.
            calibration: Standard calibration (used for per-channel dose comparison).

        Returns:
            DoseMap with ANN-estimated dose and ensemble uncertainty.
        """
        H, W = film.shape
        rgb_flat = film.rgb.reshape(-1, 3)

        # ANN prediction
        dose_flat, unc_flat = self.ann_cal.predict(rgb_flat)

        # Per-channel doses from standard calibration (for comparison)
        d_min, d_max = calibration.dose_range
        dose_r = np.clip(calibration.red.dose(film.red), 0, d_max * 1.5)
        dose_g = np.clip(calibration.green.dose(film.green), 0, d_max * 1.5)
        dose_b = np.clip(calibration.blue.dose(film.blue), 0, d_max * 1.5)

        return DoseMap(
            dose=np.clip(dose_flat.reshape(H, W), 0, d_max * 1.5),
            uncertainty=unc_flat.reshape(H, W),
            dose_r=dose_r,
            dose_g=dose_g,
            dose_b=dose_b,
            method="ann",
            metadata={
                "n_ensemble": len(self.ann_cal.ensemble),
                "n_hidden": self.ann_cal.n_hidden,
            },
        )
