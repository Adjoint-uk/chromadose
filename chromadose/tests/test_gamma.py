"""Tests for the gamma analysis module."""

import warnings

import numpy as np
import pytest

from chromadose.analysis.gamma import gamma_2d
from chromadose.cli import main


class TestGamma2D:
    def test_identical_distributions_pass_100(self) -> None:
        """Identical distributions should give 100% pass rate."""
        dose = np.ones((20, 20)) * 2.0
        result = gamma_2d(dose, dose, dose_criteria=3.0, distance_criteria_mm=3.0)
        assert result.pass_rate == 1.0
        assert result.points_passed == result.points_evaluated

    def test_gamma_zero_for_identical(self) -> None:
        """Gamma should be 0.0 everywhere for identical distributions."""
        dose = np.ones((20, 20)) * 2.0
        result = gamma_2d(dose, dose, dose_criteria=3.0, distance_criteria_mm=3.0)
        valid = result.gamma_map[~np.isnan(result.gamma_map)]
        np.testing.assert_allclose(valid, 0.0, atol=1e-10)

    def test_uniform_dose_difference(self) -> None:
        """A uniform 1% dose difference should pass 3%/3mm."""
        ref = np.ones((30, 30)) * 2.0
        evl = np.ones((30, 30)) * 2.02  # 1% difference
        result = gamma_2d(
            ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0,
            pixel_size_mm=1.0,
        )
        assert result.pass_rate == 1.0

    def test_large_dose_difference_fails(self) -> None:
        """A 5% uniform dose difference should fail 3%/3mm."""
        ref = np.ones((30, 30)) * 2.0
        evl = np.ones((30, 30)) * 2.10  # 5% difference
        result = gamma_2d(
            ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0,
            pixel_size_mm=1.0,
        )
        assert result.pass_rate < 1.0

    def test_shifted_distribution_within_dta(self) -> None:
        """A shifted gradient should pass if shift is within DTA criterion."""
        x = np.arange(50, dtype=np.float64)
        ref = np.broadcast_to(x * 0.1, (20, 50)).copy()  # 0 to 4.9 Gy
        # Shift by 2 pixels = 2mm
        evl = np.zeros_like(ref)
        evl[:, 2:] = ref[:, :-2]
        evl[:, :2] = ref[:, 0:1]

        result = gamma_2d(
            ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0,
            pixel_size_mm=1.0, dose_threshold_pct=10.0,
        )
        # Most points should pass (shift is within 3mm DTA)
        assert result.pass_rate > 0.80

    def test_dose_threshold_excludes_low_dose(self) -> None:
        """Points below threshold should be excluded (NaN in gamma map)."""
        ref = np.zeros((20, 20))
        ref[5:15, 5:15] = 2.0  # Only central region has dose
        evl = ref.copy()

        result = gamma_2d(
            ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0,
            dose_threshold_pct=10.0,
        )
        # Corners should be NaN (below threshold)
        assert np.isnan(result.gamma_map[0, 0])
        # Center should be valid
        assert not np.isnan(result.gamma_map[10, 10])

    def test_shape_mismatch_raises(self) -> None:
        """Mismatched shapes should raise ValueError."""
        ref = np.ones((10, 10))
        evl = np.ones((10, 20))
        try:
            gamma_2d(ref, evl)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_criteria_string(self) -> None:
        """Result should contain a human-readable criteria string."""
        dose = np.ones((10, 10)) * 2.0
        result = gamma_2d(dose, dose, dose_criteria=3.0, distance_criteria_mm=3.0)
        assert "3%/3mm" in result.criteria

    def test_local_dose_criteria(self) -> None:
        """Local dose criteria should use per-point normalization."""
        ref = np.ones((20, 20)) * 2.0
        evl = np.ones((20, 20)) * 2.02
        result = gamma_2d(
            ref, evl, dose_criteria=3.0, distance_criteria_mm=3.0,
            dose_criteria_is_global=False,
        )
        assert "local" in result.criteria
        assert result.pass_rate == 1.0

    def test_metadata_contains_parameters(self) -> None:
        """Metadata should store the analysis parameters."""
        dose = np.ones((10, 10)) * 2.0
        result = gamma_2d(dose, dose, dose_criteria=2.0, distance_criteria_mm=2.0)
        assert result.metadata["dose_criteria_pct"] == 2.0
        assert result.metadata["distance_criteria_mm"] == 2.0


@pytest.mark.parametrize("name", ["dose_criteria", "distance_criteria_mm", "pixel_size_mm"])
@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_gamma_scale(name, value):
    grid = np.ones((3, 4))
    with pytest.raises(ValueError, match=name):
        gamma_2d(grid, grid, **{name: value})


@pytest.mark.parametrize("threshold", [-1, 101, np.nan])
def test_invalid_threshold(threshold):
    grid = np.ones((3, 4))
    with pytest.raises(ValueError, match="dose_threshold_pct"):
        gamma_2d(grid, grid, dose_threshold_pct=threshold)


def test_gamma_dimensions_and_labels():
    grid = np.ones((3, 4))
    with pytest.raises(ValueError, match="reference"):
        gamma_2d(grid[None], grid)
    with pytest.raises(ValueError, match="evaluated"):
        gamma_2d(grid, grid[None])
    assert gamma_2d(grid, grid).criteria == "3%/3mm global"
    result = gamma_2d(grid, grid, dose_criteria=2.5, distance_criteria_mm=1.5)
    assert result.criteria == "2.5%/1.5mm global"


class TestNoEvaluablePoints:
    def test_zero_reference_warns_and_reports_nothing_evaluated(self):
        zeros = np.zeros((10, 10))
        with pytest.warns(UserWarning, match="no points.*zero"):
            result = gamma_2d(zeros, zeros, pixel_size_mm=1.0)
        assert result.points_evaluated == 0
        assert result.pass_rate == 0.0
        assert np.all(np.isnan(result.gamma_map))

    def test_infinite_reference_warns(self):
        ref = np.full((10, 10), 2.0)
        ref[0, 0] = np.inf
        with pytest.warns(UserWarning, match="no finite maximum"):
            result = gamma_2d(ref, np.full((10, 10), 2.0), pixel_size_mm=1.0)
        assert result.points_evaluated == 0

    def test_no_numpy_runtime_warning_for_zero_reference(self):
        import warnings

        zeros = np.zeros((6, 6))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.warns(UserWarning):
                gamma_2d(zeros, zeros, pixel_size_mm=1.0)

    def test_valid_input_unchanged_and_silent(self):
        import warnings

        ref = np.full((12, 12), 2.0)
        ev = ref * 1.02  # 2% difference, inside 3%/3mm
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gamma_2d(ref, ev, dose_criteria=3.0, distance_criteria_mm=3.0, pixel_size_mm=1.0)
        assert result.points_evaluated == 144
        assert result.pass_rate == 1.0
        # global 3% of 2 Gy = 0.06 Gy; difference 0.04 Gy -> gamma = 0.04/0.06
        assert result.gamma_map[6, 6] == pytest.approx(0.04 / 0.06)
        assert result.criteria == "3%/3mm global"

    def test_threshold_excluding_everything_warns(self):
        ref = np.full((6, 6), 2.0)
        # 100% threshold keeps only points equal to the maximum, so all remain; force empty via local criterion
        with pytest.warns(UserWarning, match="threshold"):
            result = gamma_2d(
                ref - 3.0, ref, dose_criteria_is_global=False, dose_threshold_pct=50.0,
                pixel_size_mm=1.0,
            )
        assert result.points_evaluated == 0


class TestNaNReference:
    @staticmethod
    def _grids():
        y, x = np.mgrid[0:30, 0:30]
        ref = 2.0 * np.exp(-((x - 15) ** 2 + (y - 15) ** 2) / 150.0)
        evl = 1.03 * np.roll(ref, 1, axis=1)
        return ref, evl

    @pytest.mark.parametrize("is_global", [True, False])
    def test_nan_voxels_ignored_like_masked(self, is_global):
        ref, evl = self._grids()
        nan_ref = ref.copy()
        # Include the position of the global maximum so a plain max would be NaN.
        nan_ref[15, 15] = np.nan
        nan_ref[0:3, 0:3] = np.nan
        nan_ref[20, 5] = np.nan
        nan_mask = np.isnan(nan_ref)
        # Same arrays with those voxels removed: below any threshold, so unevaluated.
        masked = np.where(nan_mask, -1.0, nan_ref)
        kwargs = {"dose_criteria_is_global": is_global}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = gamma_2d(nan_ref, evl, **kwargs)
        want = gamma_2d(masked, evl, **kwargs)
        assert got.points_evaluated == want.points_evaluated
        assert got.points_passed == want.points_passed
        assert got.pass_rate == want.pass_rate
        np.testing.assert_array_equal(got.gamma_map, want.gamma_map)
        assert np.all(np.isnan(got.gamma_map[nan_mask]))
        assert got.points_evaluated > 0

    def test_nan_excluded_from_denominator_and_max(self):
        ref = np.full((10, 10), 2.0)
        ref[0, :] = np.nan
        result = gamma_2d(ref, np.full((10, 10), 2.0), pixel_size_mm=1.0)
        assert result.points_evaluated == 90
        assert result.pass_rate == 1.0

    def test_all_nan_reference_raises(self):
        ref = np.full((10, 10), np.nan)
        with pytest.raises(ValueError, match="only NaN"):
            gamma_2d(ref, np.full((10, 10), 2.0))



def _shifted_ramp(pixel_size_mm: float, shift_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Two linear dose ramps along x (1 Gy per 10 mm), the second moved by ``shift_mm``."""
    x = np.arange(41) * pixel_size_mm
    ref = np.tile(10.0 + 0.1 * x, (21, 1))
    return ref, np.tile(10.0 + 0.1 * (x - shift_mm), (21, 1))


class TestInterpolation:
    """The evaluated dose is searched between pixels, not only at pixel centres."""

    @pytest.mark.parametrize("pixel_size_mm", [0.35, 1.0, 2.5, 5.0])
    def test_ramp_matches_analytic_gamma(self, pixel_size_mm: float) -> None:
        # For a ramp of slope G moved by s, gamma = G s / sqrt(dD^2 + G^2 d^2): the
        # distance from a point to a line. It does not depend on the pixel size.
        ref, evl = _shifted_ramp(pixel_size_mm, shift_mm=2.0)
        result = gamma_2d(
            ref, evl, dose_criteria=1.0, distance_criteria_mm=2.0,
            pixel_size_mm=pixel_size_mm, dose_criteria_is_global=True,
        )
        dose_tol = 0.01 * ref.max()
        expected = 0.1 * 2.0 / np.hypot(dose_tol, 0.1 * 2.0)
        inner = result.gamma_map[5:-5, 10:-10]
        np.testing.assert_allclose(inner, expected, atol=0.01)

    def test_sub_pixel_shift_passes_on_a_coarse_grid(self) -> None:
        # A steep 1 mm error is inside 2 mm, but no 2.5 mm pixel centre is.
        x = (np.arange(40) - 20) * 2.5
        ref = np.tile(2.0 / (1 + np.exp(x / 3.0)), (20, 1))
        evl = np.tile(2.0 / (1 + np.exp((x - 1.0) / 3.0)), (20, 1))
        args = {"dose_criteria": 2.0, "distance_criteria_mm": 2.0, "pixel_size_mm": 2.5}
        assert gamma_2d(ref, evl, **args).pass_rate == 1.0
        assert gamma_2d(ref, evl, **args, interp_fraction=0).pass_rate < 0.9

    @pytest.mark.parametrize("is_global", [True, False])
    def test_never_above_the_pixel_centre_gamma(self, is_global: bool) -> None:
        rng = np.random.default_rng(0)
        ref = 1.0 + rng.random((25, 30))
        evl = ref + rng.normal(0, 0.1, ref.shape)
        args = {"pixel_size_mm": 1.5, "dose_criteria_is_global": is_global}
        fine = gamma_2d(ref, evl, **args).gamma_map
        centres = gamma_2d(ref, evl, **args, interp_fraction=0).gamma_map
        assert np.all(fine <= centres + 1e-12)
        assert np.any(fine < centres - 0.05)

    def test_large_error_still_fails(self) -> None:
        ref = np.full((20, 20), 2.0)
        result = gamma_2d(ref, ref * 1.1, dose_criteria=3.0, pixel_size_mm=2.0)
        assert result.pass_rate == 0.0
        np.testing.assert_allclose(result.gamma_map, 2.0)

    @pytest.mark.parametrize("interp_fraction", [0, 5])
    def test_nan_in_evaluated_removes_only_its_own_points(self, interp_fraction: int) -> None:
        y, x = np.mgrid[:40, :40]
        ref = 2.0 * np.exp(-((x - 20) ** 2 + (y - 20) ** 2) / 200.0)
        film = 1.2 * ref  # fails around the edge of the field
        whole = gamma_2d(ref, film, interp_fraction=interp_fraction)
        film[::7, ::7] = np.nan
        with pytest.warns(UserWarning, match=r"have no evaluated dose \(NaN\)"):
            holes = gamma_2d(ref, film, interp_fraction=interp_fraction)

        lost = ~np.isnan(whole.gamma_map) & np.isnan(holes.gamma_map)
        np.testing.assert_array_equal(lost, ~np.isnan(whole.gamma_map) & np.isnan(film))
        assert holes.points_evaluated == whole.points_evaluated - np.count_nonzero(lost)
        # Fewer places to match, so gamma can only go up.
        kept = ~np.isnan(holes.gamma_map)
        assert np.all(holes.gamma_map[kept] >= whole.gamma_map[kept] - 1e-12)
        assert holes.pass_rate == pytest.approx(whole.pass_rate, abs=0.02)

    def test_all_nan_evaluated_evaluates_nothing(self) -> None:
        with pytest.warns(UserWarning, match="100 of the 100 points") as caught:
            result = gamma_2d(np.ones((10, 10)), np.full((10, 10), np.nan))
        assert result.points_evaluated == 0
        assert len(caught) == 1

    def test_nan_in_evaluated_does_not_spread(self) -> None:
        rng = np.random.default_rng(0)
        ref = 1.0 + rng.random((25, 25))
        evl = ref + rng.normal(0, 0.05, ref.shape)
        evl[12, 12] = np.nan
        fine = gamma_2d(ref, evl, pixel_size_mm=1.0).gamma_map
        centres = gamma_2d(ref, evl, pixel_size_mm=1.0, interp_fraction=0).gamma_map
        np.testing.assert_array_equal(np.isnan(fine), np.isnan(centres))

    @pytest.mark.parametrize("value", [-1, 2.5, True])
    def test_invalid_interp_fraction(self, value: object) -> None:
        with pytest.raises(ValueError, match="interp_fraction"):
            gamma_2d(np.ones((3, 3)), np.ones((3, 3)), interp_fraction=value)  # type: ignore[arg-type]


class TestGammaSummary:
    """mean_gamma and max_gamma_found."""

    def test_uniform_difference(self) -> None:
        # 1.5 % everywhere against 3 %: gamma is 0.5 at every point.
        ref = np.full((20, 20), 2.0)
        result = gamma_2d(ref, ref * 1.015)
        assert result.mean_gamma == pytest.approx(0.5)
        assert result.max_gamma_found == pytest.approx(0.5)

    def test_ignores_points_not_evaluated(self) -> None:
        ref = np.full((20, 20), 2.0)
        ref[:, :5] = np.nan
        ref[:, 5:8] = 0.01  # below the threshold
        result = gamma_2d(ref, np.full((20, 20), 2.03))
        evaluated = result.gamma_map[:, 8:]
        assert result.mean_gamma == pytest.approx(evaluated.mean())
        assert result.max_gamma_found == evaluated.max()

    def test_maximum_is_the_cap(self) -> None:
        ref = np.full((20, 20), 2.0)
        result = gamma_2d(ref, ref * 2, max_gamma=1.5)
        assert result.max_gamma_found == result.metadata["max_gamma"] == 1.5

    def test_nan_without_a_numpy_warning_when_nothing_was_evaluated(self) -> None:
        with pytest.warns(UserWarning, match="evaluated no points"):
            result = gamma_2d(np.zeros((5, 5)), np.zeros((5, 5)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isnan(result.mean_gamma)
            assert np.isnan(result.max_gamma_found)

    @pytest.mark.parametrize(
        ("factor", "line"),
        [(1.015, "Mean gamma: 0.50, maximum: 0.50\n"), (2.0, "Mean gamma: 2.00, maximum: >= 2.00\n")],
    )
    def test_cli_prints_both(self, tmp_path, capsys, factor: float, line: str) -> None:  # type: ignore[no-untyped-def]
        ref = np.full((20, 20), 2.0)
        np.save(tmp_path / "ref.npy", ref)
        np.save(tmp_path / "meas.npy", ref * factor)
        args = ["--measured", str(tmp_path / "meas.npy"), "--reference", str(tmp_path / "ref.npy")]
        assert main(["gamma", *args, "--pixel-size", "1"]) == 0
        assert line in capsys.readouterr().out
