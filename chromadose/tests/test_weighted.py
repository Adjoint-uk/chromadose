"""Tests for the noise-weighted and smoothed-perturbation multichannel solvers."""

import numpy as np
import pytest

from chromadose.core.types import CalibrationData, CalibrationResult, FilmScan, FitParams
from chromadose.methods import get_solver
from chromadose.methods.micke import MickeSolver
from chromadose.methods.weighted import (
    SmoothedPerturbationSolver,
    WeightedSolver,
    estimate_pixel_noise,
)

from .conftest import KNOWN_BLUE, KNOWN_GREEN, KNOWN_RED

PARAMS = (KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE)

# EBT3 curves fitted to the Ashland demo calibration film (pixel values near
# 0.67, 0.65, 0.37 unexposed), for tests where realistic noise levels matter.
EBT3 = (
    FitParams(r=2.03138, s=0.045712, t=3.01964),
    FitParams(r=4.87310, s=-0.073697, t=7.52554),
    FitParams(r=6.03768, s=-0.015467, t=16.2737),
)


@pytest.fixture
def ebt3_cal() -> CalibrationResult:
    doses = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    pv = np.column_stack([p.pixel(doses) for p in EBT3])
    return CalibrationResult(red=EBT3[0], green=EBT3[1], blue=EBT3[2],
                             cal_data=CalibrationData(doses=doses, pixel_values=pv))


def _film(dose, delta=0.0, noise=0.0, seed=0, dpi=150.0, dpi_assumed=False, params=PARAMS) -> FilmScan:
    """Film whose channels are the calibrated response times exp(-delta), plus noise."""
    rng = np.random.default_rng(seed)
    chans = [p.pixel(dose) * np.exp(-delta) for p in params]
    if noise:
        chans = [c + rng.normal(0, noise, c.shape) for c in chans]
    return FilmScan(red=chans[0], green=chans[1], blue=chans[2], dpi=dpi, dpi_assumed=dpi_assumed)


def _smooth_field(shape, sd, length_px, seed=1):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    big = gaussian_filter(rng.standard_normal((4 * shape[0], 4 * shape[1])), length_px, mode="wrap")
    big = (big - big.mean()) / big.std() * sd
    return big[: shape[0], : shape[1]]


class TestWeightedSolver:
    def test_recovers_known_doses(self, synthetic_film, synthetic_cal_result) -> None:
        result = WeightedSolver(noise=0.002).solve(synthetic_film, synthetic_cal_result)
        np.testing.assert_allclose(result.dose[5, :], np.linspace(0, 5, 10), atol=1e-3)
        assert result.method == "weighted"

    def test_removes_common_perturbation(self, synthetic_cal_result) -> None:
        dose = np.full((8, 8), 2.0)
        film = _film(dose, delta=-np.log(1.02))  # every channel 2% brighter
        free = WeightedSolver(noise=0.002).solve(film, synthetic_cal_result)
        none = WeightedSolver(noise=0.002, perturbation_sd=0.0).solve(film, synthetic_cal_result)
        np.testing.assert_allclose(free.dose, 2.0, atol=1e-3)
        np.testing.assert_allclose(free.metadata["disturbance"], 1.02, rtol=1e-4)
        assert np.all(np.abs(none.dose - 2.0) > 0.02)

    def test_prior_sits_between_limits(self, synthetic_cal_result) -> None:
        film = _film(np.full((4, 4), 2.0), delta=-np.log(1.02))
        errs = []
        for sd in (np.inf, 0.01, 0.0):
            result = WeightedSolver(noise=0.002, perturbation_sd=sd).solve(film, synthetic_cal_result)
            errs.append(abs(float(result.dose.mean()) - 2.0))
        assert errs[0] < errs[1] < errs[2]

    def test_less_noisy_than_micke(self, ebt3_cal) -> None:
        film = _film(np.full((80, 80), 0.5), noise=0.002, params=EBT3)
        weighted = WeightedSolver(noise=0.002).solve(film, ebt3_cal)
        micke = MickeSolver().solve(film, ebt3_cal)
        assert np.std(weighted.dose) < np.std(micke.dose)

    def test_uncertainty_matches_scatter(self, synthetic_cal_result) -> None:
        film = _film(np.full((100, 100), 2.0), noise=0.002)
        result = WeightedSolver(noise=0.002).solve(film, synthetic_cal_result)
        ratio = np.median(result.uncertainty) / np.std(result.dose)
        assert 0.85 < ratio < 1.15

    def test_rejects_negative_prior(self) -> None:
        with pytest.raises(ValueError):
            WeightedSolver(perturbation_sd=-1.0)

    def test_rejects_bad_noise(self, synthetic_film, synthetic_cal_result) -> None:
        with pytest.raises(ValueError):
            WeightedSolver(noise=0.0).solve(synthetic_film, synthetic_cal_result)


class TestNoiseEstimate:
    def test_recovers_white_noise(self) -> None:
        film = _film(np.full((200, 200), 1.0), noise=0.003, seed=3)
        np.testing.assert_allclose(estimate_pixel_noise(film), 0.003, rtol=0.1)

    def test_ignores_dose_gradient(self) -> None:
        dose = np.broadcast_to(np.linspace(0, 5, 200), (200, 200))
        film = _film(dose, noise=0.003, seed=4)
        np.testing.assert_allclose(estimate_pixel_noise(film), 0.003, rtol=0.15)

    @pytest.mark.parametrize("steps", [0.3, 0.6, 1.0, 2.0])
    @pytest.mark.parametrize("corrected", [False, True])
    def test_8_bit_scan(self, steps, corrected) -> None:
        # The median difference of such a scan is zero or one whole step.
        dose = np.broadcast_to(np.linspace(0, 5, 200), (200, 200)).copy()
        dose[:, :20] = 0.0  # a field edge
        film = _film(dose, noise=steps / 255, seed=7)
        gain = np.linspace(0.97, 1.03, 200) if corrected else 1.0  # as a lateral correction does
        channels = [np.round(c * 255) / 255 * gain for c in (film.red, film.green, film.blue)]
        scan = FilmScan(red=channels[0], green=channels[1], blue=channels[2], dpi=film.dpi)
        expected = np.hypot(steps, 1 / np.sqrt(12)) / 255
        np.testing.assert_allclose(estimate_pixel_noise(scan), expected, rtol=0.25)


class TestSmoothedPerturbationSolver:
    def test_recovers_known_doses(self, synthetic_film, synthetic_cal_result) -> None:
        result = SmoothedPerturbationSolver(noise=0.002).solve(synthetic_film, synthetic_cal_result)
        np.testing.assert_allclose(result.dose[5, :], np.linspace(0, 5, 10), atol=1e-3)
        assert result.method == "smoothed"

    def test_rejects_slow_thickness_and_cuts_noise(self, ebt3_cal) -> None:
        shape = (160, 160)
        dose = np.full(shape, 1.0)
        delta = _smooth_field(shape, 0.01, length_px=30)
        film = _film(dose, delta=delta, noise=0.002, seed=5, params=EBT3)
        smoothed = SmoothedPerturbationSolver(smoothing_mm=1.0, noise=0.002).solve(film, ebt3_cal)
        free = WeightedSolver(noise=0.002).solve(film, ebt3_cal)
        uncorrected = WeightedSolver(noise=0.002, perturbation_sd=0.0).solve(film, ebt3_cal)
        c = slice(15, -15)

        def rms(d):
            return float(np.sqrt(np.mean((d.dose[c, c] - 1.0) ** 2)))

        # Simulation in the design study: about 1.4% vs 3.9% (free) and 5.3% (uncorrected).
        assert rms(smoothed) < 0.5 * rms(free)
        assert rms(smoothed) < 0.5 * rms(uncorrected)

    def test_estimated_noise_gives_same_answer(self, ebt3_cal) -> None:
        film = _film(np.full((120, 120), 1.0), noise=0.002, seed=6, params=EBT3)
        given = SmoothedPerturbationSolver(noise=0.002).solve(film, ebt3_cal)
        estimated = SmoothedPerturbationSolver().solve(film, ebt3_cal)
        np.testing.assert_allclose(estimated.metadata["noise"], 0.002, rtol=0.1)
        assert abs(np.std(estimated.dose) - np.std(given.dose)) < 0.1 * np.std(given.dose)

    def test_kernel_in_pixels_follows_dpi(self, synthetic_cal_result) -> None:
        film = _film(np.full((20, 20), 1.0), dpi=254.0)
        result = SmoothedPerturbationSolver(smoothing_mm=1.0, noise=0.002).solve(film, synthetic_cal_result)
        assert result.metadata["smoothing_px"] == pytest.approx(10.0)

    def test_warns_when_dpi_assumed(self, synthetic_cal_result) -> None:
        film = _film(np.full((10, 10), 1.0), dpi=72.0, dpi_assumed=True)
        with pytest.warns(UserWarning, match="resolution"):
            SmoothedPerturbationSolver(noise=0.002).solve(film, synthetic_cal_result)

    def test_rejects_bad_kernel(self) -> None:
        with pytest.raises(ValueError):
            SmoothedPerturbationSolver(smoothing_mm=0.0)


def test_registered_in_get_solver() -> None:
    assert get_solver("weighted") is WeightedSolver
    assert get_solver("smoothed") is SmoothedPerturbationSolver


def test_cli_lists_new_methods() -> None:
    from chromadose import cli

    assert "weighted" in cli._CLI_METHODS
    assert "smoothed" in cli._CLI_METHODS


@pytest.mark.parametrize("bad", [0, -3, 1.5, True])
def test_weighted_solvers_reject_invalid_n_iterations(bad: object) -> None:
    with pytest.raises(ValueError, match="n_iterations"):
        WeightedSolver(n_iterations=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_iterations"):
        SmoothedPerturbationSolver(n_iterations=bad)  # type: ignore[arg-type]


def test_weighted_solvers_accept_valid_n_iterations() -> None:
    assert WeightedSolver(n_iterations=3).n_iterations == 3
    assert SmoothedPerturbationSolver(n_iterations=3).n_iterations == 3
