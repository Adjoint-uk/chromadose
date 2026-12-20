"""Tests for the Micke et al. (2011) dose solver."""

import warnings

import numpy as np
import pytest

from chromadose.core.types import CalibrationResult, FilmScan
from chromadose.methods.micke import MickeSolver

from .conftest import KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE


class TestMickeSolver:
    def test_recovers_known_doses(
        self, synthetic_film: FilmScan, synthetic_cal_result: CalibrationResult
    ) -> None:
        """Solver should recover the known doses from noiseless synthetic data."""
        solver = MickeSolver()
        dose_map = solver.solve(synthetic_film, synthetic_cal_result)

        # The synthetic film has doses from 0 to 5 Gy across columns
        expected_doses = np.linspace(0, 5, 10)

        # Check middle row
        actual = dose_map.dose[5, :]
        np.testing.assert_allclose(actual, expected_doses, atol=0.05)

    def test_method_name(
        self, synthetic_film: FilmScan, synthetic_cal_result: CalibrationResult
    ) -> None:
        solver = MickeSolver()
        result = solver.solve(synthetic_film, synthetic_cal_result)
        assert result.method == "micke"

    def test_uncertainty_is_small_for_consistent_data(
        self, synthetic_film: FilmScan, synthetic_cal_result: CalibrationResult
    ) -> None:
        """With noiseless data, all channels agree, so uncertainty should be near zero."""
        solver = MickeSolver()
        result = solver.solve(synthetic_film, synthetic_cal_result)
        # Uncertainty is std of channel doses — should be very small for perfect data
        assert np.mean(result.uncertainty) < 0.1

    def test_noisy_data(self, synthetic_cal_result: CalibrationResult) -> None:
        """With small noise, recovered dose should still be close."""
        rng = np.random.default_rng(42)
        doses = np.linspace(0.5, 5, 10)
        dose_grid = np.broadcast_to(doses, (10, 10))

        red = KNOWN_RED.pixel(dose_grid) + rng.normal(0, 0.003, (10, 10))
        green = KNOWN_GREEN.pixel(dose_grid) + rng.normal(0, 0.003, (10, 10))
        blue = KNOWN_BLUE.pixel(dose_grid) + rng.normal(0, 0.003, (10, 10))

        film = FilmScan(red=red, green=green, blue=blue)
        solver = MickeSolver()
        result = solver.solve(film, synthetic_cal_result)

        # Should be within 5% for most pixels
        relative_error = np.abs(result.dose[5, :] - doses) / doses
        assert np.median(relative_error) < 0.05

    def test_per_channel_doses_shape(
        self, synthetic_film: FilmScan, synthetic_cal_result: CalibrationResult
    ) -> None:
        solver = MickeSolver()
        result = solver.solve(synthetic_film, synthetic_cal_result)
        assert result.dose_r.shape == synthetic_film.shape
        assert result.dose_g.shape == synthetic_film.shape
        assert result.dose_b.shape == synthetic_film.shape
        assert result.dose.shape == synthetic_film.shape

    def test_pixel_on_asymptote_is_finite_and_silent(
        self, film_with_red_on_asymptote: FilmScan, synthetic_cal_result: CalibrationResult
    ) -> None:
        """A pixel exactly on the asymptote used to raise a divide-by-zero warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dose_map = MickeSolver().solve(film_with_red_on_asymptote, synthetic_cal_result)
        assert np.all(np.isfinite(dose_map.dose))


class TestMickeNonuniformityCorrection:
    """The defining property of Micke 2011: a channel-common perturbation is removed."""

    def test_rejects_multiplicative_perturbation(
        self, synthetic_cal_result: CalibrationResult
    ) -> None:
        """Scaling all channels by one factor (an OD offset) must not change the dose."""
        deltas = np.array([0.95, 0.97, 0.99, 1.0, 1.01, 1.03, 1.05])
        true_dose = 2.0
        base = [p.pixel(np.array(true_dose)) for p in (KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE)]
        red, green, blue = (np.asarray(b * deltas)[None, :] for b in base)
        result = MickeSolver().solve(FilmScan(red=red, green=green, blue=blue), synthetic_cal_result)

        np.testing.assert_allclose(result.dose.ravel(), true_dose, atol=1e-3)
        np.testing.assert_allclose(result.metadata["disturbance"].ravel(), deltas, atol=1e-4)
        # The red channel alone is badly biased by the same perturbation.
        assert np.max(np.abs(result.dose_r.ravel() - true_dose)) > 0.1

    def test_agrees_with_mayer_for_small_perturbations(self) -> None:
        """Mayer linearises the same problem, so on EBT3-like curves they agree to a few percent.

        Mayer's perturbation is additive in pixel value and Micke's multiplicative
        (an OD offset); the difference is second order for typical EBT3 responses,
        but large for curves whose channels sit at very different pixel levels.
        """
        from chromadose.calibration import Calibration
        from chromadose.core.types import FitParams
        from chromadose.methods.mayer import MayerSolver

        curves = (FitParams(2.25, 0.10, 3.0), FitParams(5.46, 0.12, 7.0), FitParams(12.5, 0.15, 25.0))
        cal_doses = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
        cal = Calibration.from_arrays(cal_doses, *(c.pixel(cal_doses) for c in curves)).result

        rng = np.random.default_rng(3)
        doses = np.linspace(1.0, 6.0, 20)
        delta = 1.0 + rng.normal(0, 0.01, doses.shape)
        red, green, blue = ((c.pixel(doses) * delta)[None, :] for c in curves)
        film = FilmScan(red=red, green=green, blue=blue)
        micke = MickeSolver().solve(film, cal).dose.ravel()
        mayer = MayerSolver().solve(film, cal).dose.ravel()
        np.testing.assert_allclose(micke, doses, rtol=2e-3)
        np.testing.assert_allclose(mayer, micke, rtol=0.05)

    def test_flags_out_of_range(self, synthetic_cal_result: CalibrationResult) -> None:
        d = np.array([[4.0, 12.0]])
        film = FilmScan(red=KNOWN_RED.pixel(d), green=KNOWN_GREEN.pixel(d), blue=KNOWN_BLUE.pixel(d))
        result = MickeSolver().solve(film, synthetic_cal_result)
        assert result.metadata["out_of_range"].tolist() == [[False, True]]


class TestNIterationsValidation:
    @pytest.mark.parametrize("bad", [0, -1, 2.5, True])
    def test_rejects_invalid_n_iterations(self, bad: object) -> None:
        with pytest.raises(ValueError, match="n_iterations"):
            MickeSolver(n_iterations=bad)  # type: ignore[arg-type]

    def test_accepts_valid_n_iterations(self) -> None:
        assert MickeSolver(n_iterations=1).n_iterations == 1
