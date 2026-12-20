"""Tests for the gamma analysis module."""

import numpy as np
import pytest

from chromadose.analysis.gamma import gamma_2d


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

    def test_nan_reference_warns(self):
        ref = np.full((10, 10), 2.0)
        ref[0, 0] = np.nan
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
