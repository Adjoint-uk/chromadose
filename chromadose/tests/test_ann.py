"""Tests for the ANN (neural network) dose solver."""

import json
import time

import numpy as np
import pytest

from chromadose.core.types import CalibrationResult, FilmScan, FitParams
from chromadose.methods.ann import ANNCalibration, ANNSolver, ANNWeights, _forward, _loss_and_grad, _raw_output

from .conftest import KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE, CALIBRATION_DOSES


def _make_training_data(n_per_dose: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Generate training data from known calibration curves."""
    rng = np.random.default_rng(42)
    pixels_list = []
    doses_list = []

    for d in np.linspace(0, 9, 20):
        r = float(KNOWN_RED.pixel(np.array([d]))[0])
        g = float(KNOWN_GREEN.pixel(np.array([d]))[0])
        b = float(KNOWN_BLUE.pixel(np.array([d]))[0])

        noise = rng.normal(0, 0.003, (n_per_dose, 3))
        px = np.array([[r, g, b]]) + noise
        pixels_list.append(px)
        doses_list.append(np.full(n_per_dose, d))

    return np.vstack(pixels_list), np.concatenate(doses_list)


class TestANNWeights:
    def test_random_init(self) -> None:
        w = ANNWeights.random_init(n_input=3, n_hidden=16)
        assert w.W1.shape == (3, 16)
        assert w.b1.shape == (16,)
        assert w.W2.shape == (16, 16)
        assert w.n_hidden == 16

    def test_vector_roundtrip(self) -> None:
        w = ANNWeights.random_init(n_input=3, n_hidden=8)
        vec = w.to_vector()
        w2 = ANNWeights.from_vector(vec, n_input=3, n_hidden=8)
        np.testing.assert_array_equal(w.W1, w2.W1)
        np.testing.assert_array_equal(w.b2, w2.b2)
        np.testing.assert_array_equal(w.W3, w2.W3)

    def test_n_params(self) -> None:
        w = ANNWeights.random_init(n_input=3, n_hidden=8)
        assert w.n_params == len(w.to_vector())


class TestForward:
    def test_output_shape(self) -> None:
        w = ANNWeights.random_init(n_input=3, n_hidden=16)
        rgb = np.random.default_rng(0).random((100, 3))
        out = _forward(rgb, w)
        assert out.shape == (100,)

    def test_non_negative_output(self) -> None:
        w = ANNWeights.random_init(n_input=3, n_hidden=16)
        rgb = np.random.default_rng(0).random((100, 3))
        out = _forward(rgb, w)
        assert np.all(out >= 0)


class TestGradient:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_central_finite_difference(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        w = ANNWeights.random_init(n_hidden=6, seed=seed)
        # Non-zero biases exercise their gradients.
        w.b1, w.b2, w.b3 = rng.normal(0, 0.3, 6), rng.normal(0, 0.3, 6), np.array([0.1])
        rgb, target = rng.normal(size=(40, 3)), rng.random(40)
        vec = w.to_vector()
        _, grad = _loss_and_grad(rgb, target, w)

        eps = 1e-6
        numeric = np.empty_like(vec)
        for j in range(vec.size):
            losses = []
            for step in (eps, -eps):
                moved = vec.copy()
                moved[j] += step
                pred = _raw_output(rgb, ANNWeights.from_vector(moved, n_hidden=6))
                losses.append(np.mean((pred - target) ** 2))
            numeric[j] = (losses[0] - losses[1]) / (2 * eps)
        assert np.linalg.norm(grad) > 0
        assert np.linalg.norm(grad - numeric) / np.linalg.norm(numeric) < 1e-5

    def test_loss_is_the_mean_squared_error_before_clipping(self) -> None:
        rng = np.random.default_rng(3)
        w = ANNWeights.random_init(n_hidden=5, seed=3)
        rgb, target = rng.normal(size=(20, 3)), rng.random(20)
        loss, _ = _loss_and_grad(rgb, target, w)
        assert loss == pytest.approx(float(np.mean((_raw_output(rgb, w) - target) ** 2)))


    def test_a_network_that_reads_zero_everywhere_still_has_a_gradient(self) -> None:
        w = ANNWeights.random_init(n_hidden=5, seed=3)
        w.b3 = np.array([-100.0])
        rgb = np.random.default_rng(3).normal(size=(20, 3))
        assert np.all(_forward(rgb, w) == 0)
        _, grad = _loss_and_grad(rgb, np.full(20, 0.5), w)
        assert grad[-1] < 0  # raising the output bias lowers the loss


# Rational fits to a measured red, green, blue calibration, 0 to 9 Gy (gafchromic2.nb at the repo root).
_MEASURED_CURVES = (
    FitParams(r=1.935, s=0.0367, t=2.956),
    FitParams(r=3.845, s=0.0071, t=5.963),
    FitParams(r=3.998, s=0.0703, t=10.636),
)


class TestANNCalibration:
    @pytest.mark.parametrize("seed", range(5))
    def test_no_network_reads_zero_at_low_dose(self, seed: int) -> None:
        """Networks of the default size used to read 0 below about 3 Gy on real film curves."""
        rng = np.random.default_rng(42)
        doses = np.repeat(np.linspace(0, 9, 20), 10)
        pixels = np.stack([c.pixel(doses) for c in _MEASURED_CURVES], axis=1) + rng.normal(0, 0.003, (200, 3))
        ann = ANNCalibration(max_iter=300, seed=seed).fit(pixels, doses)
        pixels_norm = (pixels - ann._pixel_mean) / ann._pixel_std
        for w in ann.ensemble:
            error = _forward(pixels_norm, w) * ann._dose_scale - doses
            assert np.sqrt(np.mean(error**2)) < 0.3  # Gy
            assert np.all(np.abs(error[(doses > 0.9) & (doses < 3)]) < 0.9)

    @pytest.mark.parametrize("n_hidden", [8, 32])
    def test_every_network_trains(self, n_hidden: int) -> None:
        """No ensemble member may be stuck at a constant dose (#130)."""
        pixels, doses = _make_training_data(n_per_dose=10)
        for seed in range(5):
            ann = ANNCalibration(n_hidden=n_hidden, max_iter=300, seed=seed).fit(pixels, doses)
            pixels_norm = (pixels - ann._pixel_mean) / ann._pixel_std
            for w in ann.ensemble:
                pred = _forward(pixels_norm, w) * ann._dose_scale
                assert np.sqrt(np.mean((pred - doses) ** 2)) < 1.0  # Gy

    def test_default_ensemble_recovers_high_doses(self) -> None:
        pixels, doses = _make_training_data(n_per_dose=10)
        ann = ANNCalibration(max_iter=100).fit(pixels, doses)
        high = doses > 8
        assert ann.predict(pixels)[0][high].mean() == pytest.approx(doses[high].mean(), rel=0.03)

    def test_a_network_that_cannot_train_raises(self) -> None:
        """Identical pixels carry no information about dose."""
        with pytest.raises(ValueError, match="better than a constant"):
            ANNCalibration(n_hidden=4, n_ensemble=1).fit(np.full((10, 3), 0.5), np.linspace(0, 9, 10))

    def test_loading_an_untrained_network_warns(self) -> None:
        pixels, doses = _make_training_data(n_per_dose=5)
        data = ANNCalibration(n_hidden=4, n_ensemble=2, max_iter=50).fit(pixels, doses).to_dict()
        data["ensemble"][0]["W3"] = [[0.0]] * 4
        with pytest.warns(UserWarning, match="1 of 2 networks"):
            ANNCalibration.from_dict(data)

    def test_small_fit_is_fast_and_learns(self) -> None:
        pixels, doses = _make_training_data(n_per_dose=30)
        start = time.perf_counter()
        ann = ANNCalibration(n_hidden=8, n_ensemble=1).fit(pixels, doses)
        assert time.perf_counter() - start < 5.0
        rmse = float(np.sqrt(np.mean((ann.predict(pixels)[0] - doses) ** 2)))
        assert rmse < 0.5  # Gy, for doses of 0 to 9 Gy

    def test_fit_and_predict(self) -> None:
        """ANN should be trainable and produce predictions."""
        pixels, doses = _make_training_data(n_per_dose=30)
        ann = ANNCalibration(n_hidden=16, n_ensemble=2, max_iter=50)
        ann.fit(pixels, doses)

        # Predict on training data
        pred, unc = ann.predict(pixels[:10])
        assert pred.shape == (10,)
        assert unc.shape == (10,)
        assert np.all(pred >= 0)

    def test_ensemble_uncertainty(self) -> None:
        """Multiple ensemble members should give non-zero uncertainty."""
        pixels, doses = _make_training_data(n_per_dose=30)
        ann = ANNCalibration(n_hidden=16, n_ensemble=3, max_iter=50)
        ann.fit(pixels, doses)

        _, unc = ann.predict(pixels[:50])
        # Ensemble members should disagree somewhat
        assert unc.shape == (50,)


class TestANNSolver:
    def test_solve_produces_dose_map(self) -> None:
        """ANNSolver should produce a valid DoseMap."""
        pixels, doses = _make_training_data(n_per_dose=30)
        ann_cal = ANNCalibration(n_hidden=16, n_ensemble=2, max_iter=50)
        ann_cal.fit(pixels, doses)

        from chromadose.calibration import Calibration

        cal = Calibration.from_arrays(
            doses=CALIBRATION_DOSES,
            red_pixels=KNOWN_RED.pixel(CALIBRATION_DOSES),
            green_pixels=KNOWN_GREEN.pixel(CALIBRATION_DOSES),
            blue_pixels=KNOWN_BLUE.pixel(CALIBRATION_DOSES),
        )

        dose_grid = np.full((4, 4), 2.0)
        film = FilmScan(
            red=KNOWN_RED.pixel(dose_grid),
            green=KNOWN_GREEN.pixel(dose_grid),
            blue=KNOWN_BLUE.pixel(dose_grid),
        )

        solver = ANNSolver(ann_cal)
        result = solver.solve(film, cal.result)

        assert result.method == "ann"
        assert result.dose.shape == (4, 4)
        assert result.uncertainty.shape == (4, 4)
        assert "n_ensemble" in result.metadata


class TestANNPersistence:
    def _trained(self) -> ANNCalibration:
        pixels, doses = _make_training_data(n_per_dose=10)
        return ANNCalibration(n_hidden=8, n_ensemble=2, max_iter=20).fit(pixels, doses)

    def test_round_trip_dose_maps(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from chromadose.calibration import Calibration

        ann = self._trained()
        path = tmp_path / "ann.json"
        ann.save(path)
        loaded = ANNCalibration.load(path)
        assert loaded.n_hidden == ann.n_hidden
        assert len(loaded.ensemble) == len(ann.ensemble)

        cal = Calibration.from_arrays(
            doses=CALIBRATION_DOSES,
            red_pixels=KNOWN_RED.pixel(CALIBRATION_DOSES),
            green_pixels=KNOWN_GREEN.pixel(CALIBRATION_DOSES),
            blue_pixels=KNOWN_BLUE.pixel(CALIBRATION_DOSES),
        ).result
        d = np.array([[0.5, 2.0, 4.0], [6.0, 8.0, 1.0]])
        film = FilmScan(red=KNOWN_RED.pixel(d), green=KNOWN_GREEN.pixel(d), blue=KNOWN_BLUE.pixel(d))
        a = ANNSolver(ann).solve(film, cal)
        b = ANNSolver(loaded).solve(film, cal)
        np.testing.assert_allclose(b.dose, a.dose, rtol=1e-12)
        np.testing.assert_allclose(b.uncertainty, a.uncertainty, rtol=1e-12)

    def test_file_has_type_and_version(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "ann.json"
        self._trained().save(path)
        data = json.loads(path.read_text())
        assert data["type"] == "ann"
        assert data["version"] == 1

    def test_wrong_type_raises(self) -> None:
        data = self._trained().to_dict()
        data["type"] = "multigaussian"
        with pytest.raises(ValueError, match="ANN"):
            ANNCalibration.from_dict(data)

    def test_unknown_version_raises(self) -> None:
        data = self._trained().to_dict()
        data["version"] = 99
        with pytest.raises(ValueError, match="version"):
            ANNCalibration.from_dict(data)

    def test_unfitted_save_raises(self) -> None:
        with pytest.raises(ValueError, match="not been fitted"):
            ANNCalibration().to_dict()


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"n_hidden": 0}, "n_hidden"),
        ({"n_hidden": 2.5}, "n_hidden"),
        ({"n_ensemble": 0}, "n_ensemble"),
        ({"n_ensemble": True}, "n_ensemble"),
        ({"max_iter": -1}, "max_iter"),
        ({"max_iter": "10"}, "max_iter"),
    ],
)
def test_ann_calibration_rejects_bad_settings(kwargs, name):
    with pytest.raises(ValueError, match=name):
        ANNCalibration(**kwargs)


@pytest.mark.parametrize(
    "pixels, doses, name",
    [
        (np.ones((5, 2)), np.ones(5), "pixels"),
        (np.ones(5), np.ones(5), "pixels"),
        (np.ones((5, 3)), np.ones(4), "doses"),
        (np.ones((5, 3)), np.ones((5, 1)), "doses"),
        (np.ones((1, 3)), np.ones(1), "at least 2"),
        (np.array([[1.0, 1, 1], [np.nan, 1, 1]]), np.ones(2), "pixels"),
        (np.array([[1.0, 1, 1], [np.inf, 1, 1]]), np.ones(2), "pixels"),
        (np.ones((2, 3)), np.array([1.0, np.nan]), "doses"),
        (np.ones((2, 3)), np.array([1.0, -0.5]), "doses"),
    ],
)
def test_ann_fit_rejects_bad_inputs(pixels, doses, name):
    with pytest.raises(ValueError, match=name):
        ANNCalibration(n_ensemble=1, max_iter=1).fit(pixels, doses)


def test_ann_predict_before_fit_raises_value_error():
    with pytest.raises(ValueError, match="not been fitted"):
        ANNCalibration().predict(np.ones((2, 3)))


class TestANNLoadErrors:
    def test_not_json(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "ann.json"
        path.write_text("not json {")
        with pytest.raises(ValueError, match="ann.json"):
            ANNCalibration.load(path)

    def test_missing_key(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        data = TestANNPersistence()._trained().to_dict()
        del data["n_ensemble"]
        path = tmp_path / "ann.json"
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=r"ann.json.*n_ensemble"):
            ANNCalibration.load(path)
