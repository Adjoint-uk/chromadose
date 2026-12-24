"""The multi-lot simulator in benchmarks/ and the estimators the design study relies on."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import multilot_simulator as sim  # noqa: E402

DOSES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
TRUTH = sim.Truth()
NOISE = sim.Noise.of(TRUTH)


def _lots(n, seed=0, truth=TRUTH):
    rng = np.random.default_rng(seed)
    return sim.draw_lots(truth, n, rng), rng


def test_every_channel_darkens_with_dose():
    lots, _ = _lots(200)
    lnp = lots.log_pixel(np.broadcast_to(DOSES, (200, len(DOSES))))
    assert np.all(np.diff(lnp, axis=1) < 0)


def test_lot_spread_matches_published_variation():
    """About 10 % net OD variation between lots at 6 Gy in red and green (Liu et al. 2023)."""
    lots, _ = _lots(4000)
    net_od = lots.log_pixel(np.zeros((4000, 1))) - lots.log_pixel(np.full((4000, 1), 6.0))
    cv = (net_od.std(axis=0) / net_od.mean(axis=0))[0]
    assert cv[0] == pytest.approx(0.10, abs=0.015)
    assert cv[1] == pytest.approx(0.10, abs=0.015)


def test_reading_covariance_is_the_stated_one_factor_form():
    lots, rng = _lots(1)
    n = 40000
    many = sim.Lots(np.repeat(lots.phi, n, axis=0), np.zeros((n, 3, 2)))
    dose = np.full((n, 1), 3.0)
    y = sim.scan_films(many, dose, TRUTH, rng)[:, 0]
    lnp, slope, _ = sim._curve_and_jacobians(lots.phi, dose[:1])
    expected = sim.film_cov(lnp, slope, dose[:1], NOISE, dose_error=True)[0, 0]
    np.testing.assert_allclose(np.cov(y.T), expected, rtol=0.05)


def test_curve_jacobians_match_finite_differences():
    lots, _ = _lots(2)
    dose = np.broadcast_to(DOSES, (2, len(DOSES)))
    lnp, slope, jac = sim._curve_and_jacobians(lots.phi, dose)
    h = 1e-6
    np.testing.assert_allclose((sim.log_curve(lots.phi, dose + h) - lnp) / h, slope, atol=1e-5)
    full = sim._expand(jac)
    for j in range(9):
        step = h * np.eye(9)[j]
        np.testing.assert_allclose((sim.log_curve(lots.phi + step, dose) - lnp) / h, full[..., j], atol=1e-5)


@pytest.mark.parametrize("design", [(0.0, 3.0), (0.0, 2.0, 8.0), tuple(DOSES)])
def test_stated_dose_uncertainty_covers_the_truth(design):
    n = 1500
    lots, rng = _lots(n, seed=3)
    gain = sim.session_gain(n, TRUTH, rng)
    dose = np.broadcast_to(np.array(design), (n, len(design)))
    phi, cov = sim.fit_lot(sim.scan_films(lots, dose, TRUTH, rng) + gain, dose, sim.known_prior(TRUTH), NOISE)
    test_dose = np.broadcast_to(np.array([0.5, 1.0, 2.0, 4.0, 6.0]), (n, 5))
    y = sim.scan_films(lots, test_dose, TRUTH, rng, calibration=False) + gain
    est, sd = sim.read_dose(y, phi, cov, NOISE)
    z = np.abs(est - test_dose) / sd
    assert 0.65 < (z < 1).mean() < 0.72
    assert 0.93 < (z < 2).mean() < 0.97


def test_population_estimate_recovers_the_lot_mean_and_spread():
    r, n_lots = 20, 20
    lots, rng = _lots(r * n_lots, seed=4)
    dose = np.broadcast_to(DOSES, (r * n_lots, len(DOSES)))
    y = sim.scan_films(lots, dose, TRUTH, rng).reshape(r, n_lots, len(DOSES), 3)
    prior = sim.fit_population(y, DOSES, TRUTH, NOISE)
    ln_t = slice(1, None, 3)
    np.testing.assert_allclose(prior.mean[:, ln_t].mean(axis=0), TRUTH.phi_bar[ln_t], atol=0.05)
    sd = np.sqrt(1.0 / np.diagonal(prior.precision, axis1=1, axis2=2))[:, ln_t]
    np.testing.assert_allclose(np.median(sd, axis=0), TRUTH.lot_sd_t, rtol=0.3)


def test_population_needs_four_lots():
    with pytest.raises(ValueError, match="at least 4"):
        sim.fit_population(np.zeros((1, 3, 8, 3)), DOSES, TRUTH, NOISE)


def test_rescaling_undoes_an_affine_change_of_the_curve():
    lots, _ = _lots(3)
    d1 = np.full(3, 4.0)
    ref = np.exp(sim.log_curve(lots.phi, np.array([[0.0, 4.0]] * 3)))
    changed = np.log(0.01 + 0.95 * ref)
    a, b = sim.rescale(changed[:, 0], changed[:, 1], lots.phi, d1)
    np.testing.assert_allclose(a, 0.01, atol=1e-9)
    np.testing.assert_allclose(b, 0.95, atol=1e-9)


def test_film_image_keeps_the_patch_means():
    lnp = np.log(np.array([[0.6, 0.5, 0.35], [0.3, 0.4, 0.3]]))
    film = sim.film_image(lnp, np.random.default_rng(0), side=50)
    assert film.shape == (100, 50)
    np.testing.assert_allclose(film.red[:50].mean(), 0.6, rtol=1e-3)
    np.testing.assert_allclose(film.blue[50:].mean(), 0.3, rtol=1e-3)
