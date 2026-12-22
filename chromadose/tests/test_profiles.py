"""Tests for the dose profiles module."""

import numpy as np
import pytest

from chromadose.analysis.profiles import (
    DoseProfile,
    ProfileComparison,
    compare_profiles,
    extract_col_profile,
    extract_line_profile,
    extract_row_profile,
)


class TestDoseProfile:
    def test_max_dose(self) -> None:
        pos = np.array([0.0, 1.0, 2.0, 3.0])
        dose = np.array([1.0, 2.0, 3.0, 2.0])
        p = DoseProfile(position_mm=pos, dose=dose)
        assert p.max_dose == 3.0

    def test_length_mm(self) -> None:
        pos = np.array([0.0, 1.0, 2.0, 5.0])
        dose = np.ones(4)
        p = DoseProfile(position_mm=pos, dose=dose)
        assert p.length_mm == 5.0

    def test_interpolation(self) -> None:
        pos = np.array([0.0, 1.0, 2.0, 3.0])
        dose = np.array([0.0, 1.0, 2.0, 3.0])
        p = DoseProfile(position_mm=pos, dose=dose)
        interp = p.interpolated(np.array([0.5, 1.5, 2.5]))
        np.testing.assert_allclose(interp, [0.5, 1.5, 2.5])


class TestExtractProfiles:
    def test_row_profile(self) -> None:
        dose = np.arange(20, dtype=np.float64).reshape(4, 5)
        p = extract_row_profile(dose, row=2, pixel_size_mm=0.5)
        np.testing.assert_array_equal(p.dose, dose[2, :])
        assert len(p.position_mm) == 5
        np.testing.assert_allclose(p.position_mm, [0, 0.5, 1.0, 1.5, 2.0])

    def test_col_profile(self) -> None:
        dose = np.arange(20, dtype=np.float64).reshape(4, 5)
        p = extract_col_profile(dose, col=3, pixel_size_mm=1.0)
        np.testing.assert_array_equal(p.dose, dose[:, 3])
        assert len(p.position_mm) == 4

    def test_line_profile_horizontal(self) -> None:
        """A horizontal line profile should match a row profile."""
        dose = np.arange(50, dtype=np.float64).reshape(5, 10)
        p = extract_line_profile(
            dose, start=(2.0, 0.0), end=(2.0, 9.0),
            n_points=10, pixel_size_mm=1.0,
        )
        # Should approximate dose[2, :] closely
        np.testing.assert_allclose(p.dose, dose[2, :], atol=0.01)

    def test_line_profile_length(self) -> None:
        dose = np.ones((10, 10))
        p = extract_line_profile(
            dose, start=(0.0, 0.0), end=(9.0, 0.0),
            n_points=100, pixel_size_mm=0.5,
        )
        # Length should be 9 pixels * 0.5 mm/px = 4.5 mm
        np.testing.assert_allclose(p.length_mm, 4.5, atol=0.1)

    def test_row_profile_label(self) -> None:
        dose = np.ones((5, 5))
        p = extract_row_profile(dose, row=2, pixel_size_mm=1.0)
        assert "Row 2" in p.label

    def test_custom_label(self) -> None:
        dose = np.ones((5, 5))
        p = extract_row_profile(dose, row=0, label="Crossline")
        assert p.label == "Crossline"


class TestCompareProfiles:
    def test_identical_profiles(self) -> None:
        pos = np.linspace(0, 10, 50)
        dose = np.sin(pos) + 2.0
        ref = DoseProfile(position_mm=pos, dose=dose, label="TPS")
        evl = DoseProfile(position_mm=pos, dose=dose, label="Film")
        comp = compare_profiles(ref, evl)
        assert comp.mean_abs_diff_pct < 0.01
        assert comp.max_abs_diff_pct < 0.01

    def test_offset_profiles(self) -> None:
        pos = np.linspace(0, 10, 50)
        dose_ref = np.ones(50) * 2.0
        dose_evl = np.ones(50) * 2.06  # 3% of max (2.0)
        ref = DoseProfile(position_mm=pos, dose=dose_ref, label="TPS")
        evl = DoseProfile(position_mm=pos, dose=dose_evl, label="Film")
        comp = compare_profiles(ref, evl)
        np.testing.assert_allclose(comp.mean_abs_diff_pct, 3.0, atol=0.1)

    def test_warns_when_evaluated_range_is_shorter(self) -> None:
        ref = DoseProfile(position_mm=np.linspace(0, 10, 11), dose=np.ones(11))
        evl = DoseProfile(position_mm=np.linspace(0, 8, 9), dose=np.ones(9))
        with pytest.warns(UserWarning, match=r"2 of 11 reference positions.*up to 2 mm"):
            comp = compare_profiles(ref, evl)
        np.testing.assert_allclose(comp.evaluated.dose, 1.0)

    def test_no_warning_when_evaluated_range_covers_reference(self) -> None:
        import warnings

        ref = DoseProfile(position_mm=np.linspace(1, 9, 9), dose=np.ones(9))
        evl = DoseProfile(position_mm=np.linspace(0, 10, 11), dose=np.ones(11))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compare_profiles(ref, evl)

    def test_diff_shape(self) -> None:
        pos = np.linspace(0, 10, 50)
        dose = np.ones(50) * 2.0
        ref = DoseProfile(position_mm=pos, dose=dose, label="TPS")
        evl = DoseProfile(position_mm=pos, dose=dose, label="Film")
        comp = compare_profiles(ref, evl)
        assert comp.dose_diff.shape == (50,)
        assert comp.dose_diff_pct.shape == (50,)


@pytest.mark.parametrize("extract, size", [(extract_row_profile, 3), (extract_col_profile, 4)])
def test_profile_bounds(extract, size):
    grid = np.arange(12.).reshape(3, 4)
    for index in (-1, size):
        with pytest.raises(IndexError, match=f"0[.][.]{size - 1}"):
            extract(grid, index)
    for index in (0, size - 1):
        expected = grid[index] if size == 3 else grid[:, index]
        np.testing.assert_array_equal(extract(grid, index).dose, expected)


def test_line_bounds():
    grid = np.arange(12.).reshape(3, 4)
    for point in [(-0.1, 0), (0, -1), (2.1, 0), (0, 4)]:
        with pytest.raises(ValueError):
            extract_line_profile(grid, point, (0, 0))
        with pytest.raises(ValueError):
            extract_line_profile(grid, (0, 0), point)
    with pytest.raises(ValueError, match="n_points"):
        extract_line_profile(grid, (0, 0), (2, 3), n_points=1)
    line = extract_line_profile(grid, (0, 0), (2, 3), n_points=3)
    np.testing.assert_allclose(line.dose, [0, 5.5, 11])


def test_dose_profile_rejects_bad_arrays() -> None:
    with pytest.raises(ValueError, match="same length"):
        DoseProfile(position_mm=np.arange(3.0), dose=np.arange(4.0))
    with pytest.raises(ValueError, match="1-D"):
        DoseProfile(position_mm=np.zeros((2, 2)), dose=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="at least one point"):
        DoseProfile(position_mm=np.array([]), dose=np.array([]))


def test_compare_profiles_needs_two_evaluated_points() -> None:
    ref = DoseProfile(position_mm=np.arange(3.0), dose=np.ones(3))
    ev = DoseProfile(position_mm=np.array([0.0]), dose=np.array([1.0]))
    with pytest.raises(ValueError, match="at least 2 points"):
        compare_profiles(ref, ev)


@pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf")])
def test_extractors_reject_bad_pixel_size(size: float) -> None:
    dose = np.ones((5, 5))
    with pytest.raises(ValueError, match="pixel_size_mm"):
        extract_row_profile(dose, 1, pixel_size_mm=size)
    with pytest.raises(ValueError, match="pixel_size_mm"):
        extract_col_profile(dose, 1, pixel_size_mm=size)
    with pytest.raises(ValueError, match="pixel_size_mm"):
        extract_line_profile(dose, (0, 0), (4, 4), pixel_size_mm=size)


def test_extractors_reject_non_2d_dose() -> None:
    dose = np.ones(5)
    with pytest.raises(ValueError, match="2-D"):
        extract_row_profile(dose, 0)
    with pytest.raises(ValueError, match="2-D"):
        extract_col_profile(dose, 0)
    with pytest.raises(ValueError, match="2-D"):
        extract_line_profile(dose, (0, 0), (0, 4))


class TestCompareProfilesWithNaN:
    def test_nan_points_are_left_out_of_the_summaries(self) -> None:
        pos = np.arange(5.0)
        ref = DoseProfile(position_mm=pos, dose=np.array([np.nan, 2.0, 4.0, 2.0, 1.0]))
        evl = DoseProfile(position_mm=pos, dose=np.array([1.0, 2.0, 4.4, np.nan, 1.2]))
        comp = compare_profiles(ref, evl)
        # The points either side of the measured NaN keep their own dose.
        np.testing.assert_allclose(comp.dose_diff, [np.nan, 0.0, 0.4, np.nan, 0.2])
        assert comp.max_abs_diff_pct == pytest.approx(10.0)  # 0.4 of the maximum, 4 Gy
        assert comp.mean_abs_diff_pct == pytest.approx((0 + 10 + 5) / 3)

    def test_reference_maximum_counts_where_only_the_film_is_nan(self) -> None:
        pos = np.arange(3.0)
        ref = DoseProfile(position_mm=pos, dose=np.array([2.0, 4.0, 2.0]))
        evl = DoseProfile(position_mm=pos, dose=np.array([2.2, np.nan, 2.2]))
        assert compare_profiles(ref, evl).max_abs_diff_pct == pytest.approx(5.0)

    @pytest.mark.parametrize("descending", [False, True])
    def test_a_measured_nan_is_not_interpolated_across(self, descending: bool) -> None:
        pos, dose = np.arange(5.0), np.array([1.0, 1.0, np.nan, 1.0, 1.0])
        if descending:
            pos = pos[::-1]
        ref_pos = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        ref = DoseProfile(position_mm=ref_pos, dose=np.ones(7))
        comp = compare_profiles(ref, DoseProfile(position_mm=pos, dose=dose))
        np.testing.assert_array_equal(comp.evaluated.dose, [1, 1, np.nan, np.nan, np.nan, 1, 1])

    def test_no_usable_point_is_refused(self) -> None:
        pos = np.arange(3.0)
        good = DoseProfile(position_mm=pos, dose=np.ones(3))
        empty = DoseProfile(position_mm=pos, dose=np.full(3, np.nan))
        for ref, evl in ((good, empty), (empty, good)):
            with pytest.raises(ValueError, match="no point has a dose in both"):
                compare_profiles(ref, evl)


class TestDistanceToAgreement:
    @staticmethod
    def _dta(ref_pos, ref_dose, evl_pos, evl_dose) -> np.ndarray:  # type: ignore[no-untyped-def]
        ref = DoseProfile(position_mm=np.asarray(ref_pos, float), dose=np.asarray(ref_dose, float))
        evl = DoseProfile(position_mm=np.asarray(evl_pos, float), dose=np.asarray(evl_dose, float))
        dta = compare_profiles(ref, evl).dta_mm
        assert dta is not None
        return dta

    @pytest.mark.parametrize("shift", [1.3, -1.3])
    def test_shifted_field_gives_the_shift_in_the_penumbra(self, shift: float) -> None:
        pos = np.arange(-40.0, 41.0)

        def field(x: np.ndarray) -> np.ndarray:
            """A 40 mm field whose edges fall linearly over 10 mm."""
            return np.interp(np.abs(x), [15.0, 25.0], [2.0, 0.0])

        dta = self._dta(pos, field(pos), pos, field(pos - shift))
        penumbra = (np.abs(pos) >= 18) & (np.abs(pos) <= 22)
        np.testing.assert_allclose(dta[penumbra], 1.3, atol=0.01)

    def test_identical_profiles_agree_everywhere(self) -> None:
        pos = np.linspace(0, 10, 50)
        dose = np.sin(pos) + 2.0
        np.testing.assert_allclose(self._dta(pos, dose, pos, dose), 0.0, atol=1e-12)

    def test_takes_the_nearest_of_several_crossings(self) -> None:
        # The evaluated dose is 1 at 1 mm and at 9 mm.
        dta = self._dta([0, 7], [1, 1], [0, 2, 8, 10], [0, 2, 2, 0])
        np.testing.assert_allclose(dta, [1.0, 2.0])

    def test_dose_never_reached_is_nan_and_not_extrapolated(self) -> None:
        # Extrapolated, the evaluated line would reach 5 Gy at 5 mm.
        dta = self._dta([1, 2, 3], [0.5, 5.0, -1.0], [0, 1, 2, 3], [0, 1, 2, 3])
        np.testing.assert_allclose(dta, [0.5, np.nan, np.nan])

    @pytest.mark.filterwarnings("ignore:.*lie outside")
    def test_flat_region_with_the_same_dose_agrees_in_place(self) -> None:
        np.testing.assert_allclose(self._dta([2.5, 6], [2, 2], [0, 5], [2, 2]), [0, 1])

    def test_no_crossing_is_invented_across_a_nan(self) -> None:
        dta = self._dta([0, 2, 4], [0, 2, np.nan], [0, 1, 2, 3, 4], [0, 1, np.nan, 3, 4])
        np.testing.assert_allclose(dta, [0, np.nan, np.nan])

    def test_unsorted_evaluated_positions(self) -> None:
        np.testing.assert_allclose(self._dta([1], [1.5], [3, 2, 1, 0], [3, 2, 1, 0]), [0.5])

    def test_comparison_can_be_built_without_it(self) -> None:
        p = DoseProfile(position_mm=np.arange(2.0), dose=np.ones(2))
        assert ProfileComparison(p, p, np.zeros(2), np.zeros(2), 0.0, 0.0).dta_mm is None
