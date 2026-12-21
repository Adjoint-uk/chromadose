"""Tests for the lateral scanner response correction (Lewis & Chan 2015)."""

import json
import warnings

import numpy as np
import pytest

from chromadose.calibration.lateral import LateralCorrection, lateral_positions, lateral_profile
from chromadose.core.types import FilmScan
from chromadose.methods import MayerSolver, MickeSolver
from chromadose.methods.multigaussian import MultigaussianCalibration, MultigaussianSolver

from .conftest import CALIBRATION_DOSES, KNOWN_BLUE, KNOWN_GREEN, KNOWN_RED

PARAMS = (KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE)
POSITIONS = np.arange(-90.0, 91.0, 30.0)
# Affine (Lewis & Chan) truth: p_centre = A(x) + B(x) p(x), channel dependent,
# strongest in blue, slightly asymmetric.
A_COEF = np.array([0.002, 0.003, 0.004])
B_COEF = np.array([-0.015, -0.03, -0.06])


def _affine_ab(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(x) / 100.0
    return A_COEF[k] * (u**2 + 0.1 * u), 1.0 + B_COEF[k] * (u**2 + 0.1 * u)


def _read_affine(p_centre: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    """What the scanner reads at x for a film reading p_centre at the centre."""
    A, B = _affine_ab(x, k)
    return (p_centre - A) / B


def _commissioning(doses=(0.0, 2.0, 5.0, 10.0), noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pv = np.empty((len(doses), POSITIONS.size, 3))
    for i, d in enumerate(doses):
        for k, fp in enumerate(PARAMS):
            pc = float(fp.pixel(np.array(d)))
            pv[i, :, k] = _read_affine(np.full(POSITIONS.size, pc), POSITIONS, k)
    return pv + noise * rng.standard_normal(pv.shape)


class TestFit:
    @pytest.mark.parametrize("interp", ["linear", "pchip"])
    def test_exact_at_nodes(self, interp: str) -> None:
        pv = _commissioning()
        lc = LateralCorrection.fit(POSITIONS, pv, interpolation=interp)  # type: ignore[arg-type]
        for k in range(3):
            A, B = _affine_ab(POSITIONS, k)
            g = lc.coefficients(POSITIONS, k)
            np.testing.assert_allclose(g[0], A, atol=1e-10)
            np.testing.assert_allclose(g[1], B - 1.0, atol=1e-10)
            assert lc.channels[k].rms_residual < 1e-10

    def test_polynomial_recovers_smooth_truth_between_nodes(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(), interpolation="polynomial", degree=2)
        x = np.array([-75.0, -10.0, 45.0, 80.0])
        for k in range(3):
            A, B = _affine_ab(x, k)
            g = lc.coefficients(x, k)
            np.testing.assert_allclose(g[0], A, atol=1e-10)
            np.testing.assert_allclose(g[1], B - 1.0, atol=1e-10)

    def test_reference_is_identity(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(noise=1e-4))
        p = np.linspace(0.1, 0.8, 5)
        for k in range(3):
            np.testing.assert_array_equal(lc.correct_values(p, 0.0, k), p)

    def test_two_doses_suffice_for_affine_model(self) -> None:
        # Lewis & Chan's two-point protocol: unexposed and a high dose.
        lc = LateralCorrection.fit(POSITIONS, _commissioning(doses=(0.0, 10.0)))
        p_c = float(KNOWN_BLUE.pixel(np.array(3.0)))
        read = _read_affine(np.array(p_c), np.array(60.0), 2)
        assert lc.correct_values(read, 60.0, "blue") == pytest.approx(p_c, abs=1e-10)

    def test_one_dose_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 2 films"):
            LateralCorrection.fit(POSITIONS, _commissioning(doses=(2.0,)))

    def test_quadratic_order_needs_three_doses(self) -> None:
        with pytest.raises(ValueError, match="at least 3 films"):
            LateralCorrection.fit(POSITIONS, _commissioning(doses=(0.0, 5.0)), response_order=2)
        lc = LateralCorrection.fit(POSITIONS, _commissioning(), response_order=2)
        # Affine truth: the quadratic term should come out ~0.
        assert np.max(np.abs(lc.channels[2].values[2])) < 1e-8

    def test_nodes_need_reference_position(self) -> None:
        x = POSITIONS + 5.0
        with pytest.raises(ValueError, match="reference"):
            LateralCorrection.fit(x, _commissioning())
        # Polynomial does not.
        LateralCorrection.fit(x, _commissioning(), interpolation="polynomial", degree=2)

    def test_missing_values_are_skipped(self) -> None:
        pv = _commissioning()
        pv[1, 0, :] = np.nan
        lc = LateralCorrection.fit(POSITIONS, pv)
        assert lc.channels[0].n_measurements == pv.shape[0] * pv.shape[1] - 1
        A, _ = _affine_ab(POSITIONS, 0)
        np.testing.assert_allclose(lc.coefficients(POSITIONS, 0)[0], A, atol=1e-10)

    def test_bad_shapes(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            LateralCorrection.fit(POSITIONS, np.zeros((3, 4, 3)))
        with pytest.raises(ValueError, match="repeat"):
            LateralCorrection.fit(np.zeros(7), _commissioning())


class TestUncertainty:
    def test_std_scales_with_noise(self) -> None:
        lo = LateralCorrection.fit(POSITIONS, _commissioning(noise=1e-4, seed=1))
        hi = LateralCorrection.fit(POSITIONS, _commissioning(noise=1e-3, seed=1))
        s_lo = lo.correction_std(0.4, 60.0, "red")
        s_hi = hi.correction_std(0.4, 60.0, "red")
        assert 5.0 < s_hi / s_lo < 20.0
        assert lo.correction_std(0.4, 0.0, "red") == pytest.approx(0.0, abs=1e-15)

    def test_std_matches_monte_carlo(self) -> None:
        x, p = 45.0, 0.35
        values = []
        stds = []
        for seed in range(300):
            lc = LateralCorrection.fit(POSITIONS, _commissioning(noise=5e-4, seed=seed))
            values.append(float(lc.correct_values(p, x, "green")))
            stds.append(float(lc.correction_std(p, x, "green")))
        assert np.std(values) == pytest.approx(np.mean(stds), rel=0.2)

    def test_no_dof_gives_nan(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(doses=(0.0, 10.0)))
        assert lc.channels[0].cov is None
        assert np.isnan(lc.correction_std(0.4, 30.0, 0))


class TestApply:
    def _film(self, dose: float, n_cols: int = 181, dpi: float = 25.4) -> FilmScan:
        """A uniform film 180 mm wide, centred on the bed, read with the lateral artefact."""
        x = lateral_positions(FilmScan(*(np.zeros((2, n_cols)),) * 3, dpi=dpi))
        chans = []
        for k, fp in enumerate(PARAMS):
            pc = float(fp.pixel(np.array(dose)))
            chans.append(np.broadcast_to(_read_affine(np.full(n_cols, pc), x, k), (4, n_cols)).copy())
        return FilmScan(red=chans[0], green=chans[1], blue=chans[2], dpi=dpi)

    def test_positions(self) -> None:
        film = FilmScan(*(np.zeros((3, 5)),) * 3, dpi=25.4)
        np.testing.assert_allclose(lateral_positions(film), [-2, -1, 0, 1, 2])
        np.testing.assert_allclose(lateral_positions(film, origin_mm=10.0), [10, 11, 12, 13, 14])
        np.testing.assert_allclose(lateral_positions(film, axis=0), [-1, 0, 1])

    def test_apply_flattens_uniform_film(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(), interpolation="polynomial", degree=2)
        film = self._film(3.0)
        out = lc.apply(film)
        for k, ch in enumerate((out.red, out.green, out.blue)):
            np.testing.assert_allclose(ch, float(PARAMS[k].pixel(np.array(3.0))), atol=1e-10)
        assert out.dpi == film.dpi

    def test_axis_0(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(), interpolation="polynomial", degree=2)
        film = self._film(3.0)
        t = FilmScan(red=film.red.T, green=film.green.T, blue=film.blue.T, dpi=film.dpi)
        np.testing.assert_allclose(lc.apply(t, axis=0).blue, lc.apply(film).blue.T)

    def test_warns_outside_range_and_on_assumed_dpi(self) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning())
        film = self._film(1.0, n_cols=221)
        with pytest.warns(UserWarning, match="measured over"):
            lc.apply(film)
        f2 = FilmScan(red=film.red[:, 50:150], green=film.green[:, 50:150], blue=film.blue[:, 50:150],
                      dpi=25.4, dpi_assumed=True)
        with pytest.warns(UserWarning, match="assumed"):
            lc.apply(f2)

    @pytest.mark.parametrize("solver_name", ["micke", "mayer", "multigaussian"])
    def test_solvers_recover_dose_across_bed(self, solver_name: str, synthetic_cal_result) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(), interpolation="polynomial", degree=2)
        if solver_name == "micke":
            solver = MickeSolver()
        elif solver_name == "mayer":
            solver = MayerSolver()
        else:
            rng = np.random.default_rng(3)
            samples = np.stack([
                np.column_stack([fp.pixel(np.full(300, d)) for fp in PARAMS])
                + 0.001 * rng.standard_normal((300, 3))
                for d in CALIBRATION_DOSES
            ])
            solver = MultigaussianSolver(MultigaussianCalibration(CALIBRATION_DOSES, samples))
        film = self._film(3.0)
        raw = solver.solve(film, synthetic_cal_result).dose
        corrected = solver.solve(lc.apply(film), synthetic_cal_result).dose
        raw_err = np.max(np.abs(raw - 3.0))
        corr_err = np.max(np.abs(corrected - 3.0))
        assert raw_err > 0.01  # the artefact matters uncorrected
        assert corr_err < 0.01
        assert corr_err < 0.25 * raw_err


class TestStrips:
    def test_from_strips(self) -> None:
        dpi = 25.4 / 0.5  # 0.5 mm pixels
        n = 401  # 200 mm wide, centred
        strips = []
        for d in (0.0, 2.0, 6.0):
            x = lateral_positions(FilmScan(*(np.zeros((1, n)),) * 3, dpi=dpi))
            chans = [
                np.broadcast_to(_read_affine(np.full(n, float(fp.pixel(np.array(d)))), x, k), (20, n)).copy()
                for k, fp in enumerate(PARAMS)
            ]
            strips.append(FilmScan(red=chans[0], green=chans[1], blue=chans[2], dpi=dpi))
        lc = LateralCorrection.from_strips(strips, bin_mm=5.0, interpolation="polynomial", degree=2)
        lo, hi = lc.fitted_range_mm
        assert lo <= -90 and hi >= 90
        A, B = _affine_ab(np.array([-80.0, 70.0]), 2)
        g = lc.coefficients(np.array([-80.0, 70.0]), 2)
        # Binning averages the curved profile over 5 mm, so allow a small error.
        np.testing.assert_allclose(g[0], A, atol=2e-5)
        np.testing.assert_allclose(g[1], B - 1.0, atol=2e-4)

    def test_profile_bins_are_on_common_grid(self) -> None:
        film = FilmScan(*(np.ones((5, 100)),) * 3, dpi=25.4)
        pos, vals = lateral_profile(film, origin_mm=-37.0, bin_mm=5.0, edge_mm=0.0)
        assert np.allclose(pos % 5.0, 0.0)
        assert vals.shape == (pos.size, 3)


class TestPersistence:
    @pytest.mark.parametrize("interp", ["linear", "pchip", "polynomial"])
    def test_round_trip(self, tmp_path, interp: str) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(noise=1e-4), interpolation=interp)  # type: ignore[arg-type]
        path = tmp_path / "lat.json"
        lc.save(path)
        assert json.loads(path.read_text())["format"] == "chromadose-lateral-1"
        back = LateralCorrection.load(path)
        x = np.linspace(-90, 90, 13)
        for k in range(3):
            np.testing.assert_allclose(back.coefficients(x, k), lc.coefficients(x, k))
            np.testing.assert_allclose(back.correction_std(0.3, x, k), lc.correction_std(0.3, x, k))

    def test_rejects_other_json(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="not a chromadose lateral"):
            LateralCorrection.from_dict({"format": "x"})


def test_no_warning_inside_range() -> None:
    lc = LateralCorrection.fit(POSITIONS, _commissioning())
    film = FilmScan(*(np.full((2, 50), 0.5),) * 3, dpi=25.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lc.apply(film)


class TestLoadErrors:
    def test_not_json(self, tmp_path) -> None:
        path = tmp_path / "lat.json"
        path.write_text("not json {")
        with pytest.raises(ValueError, match="lat.json"):
            LateralCorrection.load(path)

    def test_missing_key(self, tmp_path) -> None:
        lc = LateralCorrection.fit(POSITIONS, _commissioning(noise=1e-4))
        data = lc.to_dict()
        key = "nodes_mm"
        del data[key]
        path = tmp_path / "lat.json"
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=rf"lat.json.*{key}"):
            LateralCorrection.load(path)
