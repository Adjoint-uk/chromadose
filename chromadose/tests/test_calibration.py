"""Tests for calibration curve fitting."""

import warnings

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from chromadose.calibration import Calibration
from chromadose.calibration.curves import fit_rational, rational_function
from chromadose.core.types import CalibrationData, FitParams

from .conftest import KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE, CALIBRATION_DOSES


class TestRationalFunction:
    def test_model_shape(self) -> None:
        doses = np.array([0, 1, 2, 3])
        result = rational_function(doses, r=0.6, s=0.04, t=3.0)
        assert result.shape == (4,)

    def test_known_values(self) -> None:
        # pixel(0) = r/t = 0.6/3.0 = 0.2
        result = rational_function(np.array([0.0]), r=0.6, s=0.04, t=3.0)
        np.testing.assert_allclose(result, 0.2, rtol=1e-10)


class TestFitRational:
    def test_recovers_known_params(self) -> None:
        """Fitting noiseless data should recover the original parameters."""
        doses = CALIBRATION_DOSES
        pixels = KNOWN_RED.pixel(doses)

        fitted = fit_rational(doses, pixels)

        np.testing.assert_allclose(fitted.r, KNOWN_RED.r, rtol=1e-3)
        np.testing.assert_allclose(fitted.s, KNOWN_RED.s, rtol=1e-3)
        np.testing.assert_allclose(fitted.t, KNOWN_RED.t, rtol=1e-3)

    def test_fit_with_noise(self) -> None:
        """Fitting noisy data should still get close."""
        rng = np.random.default_rng(42)
        doses = CALIBRATION_DOSES
        pixels = KNOWN_RED.pixel(doses) + rng.normal(0, 0.002, size=len(doses))

        fitted = fit_rational(doses, pixels)

        # With small noise, should be within 10%
        # (s is the asymptotic value at high dose — small absolute value,
        # so relative tolerance needs to be more generous)
        np.testing.assert_allclose(fitted.r, KNOWN_RED.r, rtol=0.10)
        np.testing.assert_allclose(fitted.s, KNOWN_RED.s, rtol=0.10)
        np.testing.assert_allclose(fitted.t, KNOWN_RED.t, rtol=0.10)


class TestCalibration:
    def test_from_arrays(self) -> None:
        doses = CALIBRATION_DOSES
        cal = Calibration.from_arrays(
            doses=doses,
            red_pixels=KNOWN_RED.pixel(doses),
            green_pixels=KNOWN_GREEN.pixel(doses),
            blue_pixels=KNOWN_BLUE.pixel(doses),
        )
        # Should recover params for all channels
        np.testing.assert_allclose(cal.result.red.r, KNOWN_RED.r, rtol=1e-3)
        np.testing.assert_allclose(cal.result.green.r, KNOWN_GREEN.r, rtol=1e-3)
        np.testing.assert_allclose(cal.result.blue.r, KNOWN_BLUE.r, rtol=1e-3)

    def test_save_load_roundtrip(self) -> None:
        doses = CALIBRATION_DOSES
        cal = Calibration.from_arrays(
            doses=doses,
            red_pixels=KNOWN_RED.pixel(doses),
            green_pixels=KNOWN_GREEN.pixel(doses),
            blue_pixels=KNOWN_BLUE.pixel(doses),
        )

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            cal.save(f.name)
            loaded = Calibration.load(f.name)

        np.testing.assert_allclose(loaded.result.red.r, cal.result.red.r, rtol=1e-10)
        np.testing.assert_allclose(loaded.result.green.s, cal.result.green.s, rtol=1e-10)
        np.testing.assert_allclose(loaded.result.blue.t, cal.result.blue.t, rtol=1e-10)

    def test_summary(self) -> None:
        doses = CALIBRATION_DOSES
        cal = Calibration.from_arrays(
            doses=doses,
            red_pixels=KNOWN_RED.pixel(doses),
            green_pixels=KNOWN_GREEN.pixel(doses),
            blue_pixels=KNOWN_BLUE.pixel(doses),
        )
        summary = cal.summary()
        assert "Dose range: 0.00 - 9.00 Gy" in summary
        assert "Red:" in summary


class TestResiduals:
    @staticmethod
    def _pixels() -> np.ndarray:
        known = (KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE)
        return np.column_stack([rational_function(CALIBRATION_DOSES, p.r, p.s, p.t) for p in known])

    def test_exact_curves_leave_nothing(self) -> None:
        cal = Calibration(CalibrationData(doses=CALIBRATION_DOSES, pixel_values=self._pixels()))
        assert cal.residuals().shape == (len(CALIBRATION_DOSES), 3)
        np.testing.assert_allclose(cal.residuals(), 0, atol=1e-6)

    @pytest.mark.parametrize("index", range(1, len(CALIBRATION_DOSES) - 1))
    def test_summary_names_the_film_that_does_not_fit(self, index: int) -> None:
        pixels = self._pixels()
        pixels[index] += 0.02
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the changed film may not darken
            cal = Calibration(CalibrationData(doses=CALIBRATION_DOSES, pixel_values=pixels))
        largest = next(line for line in cal.summary().splitlines() if "Largest" in line)
        assert f" at {CALIBRATION_DOSES[index]:g} Gy " in largest

    def test_summary_is_the_same_after_save_and_load(self, tmp_path: Path) -> None:
        pixels = self._pixels()
        pixels[2, 0] += 0.01
        cal = Calibration(CalibrationData(doses=CALIBRATION_DOSES, pixel_values=pixels))
        cal.save(tmp_path / "cal.json")
        assert Calibration.load(tmp_path / "cal.json").summary() == cal.summary()


class TestFromArraysValidation:
    def test_nan_pixel_raises(self) -> None:
        with pytest.raises(ValueError, match="row .*channel 1"):
            Calibration.from_arrays(
                [0.0, 1.0, 2.0], [0.9, 0.8, 0.7], [0.9, np.nan, 0.7], [0.9, 0.8, 0.7]
            )

    def test_negative_dose_raises(self) -> None:
        with pytest.raises(ValueError, match="at index 0"):
            Calibration.from_arrays(
                [-1.0, 1.0, 2.0], [0.9, 0.8, 0.7], [0.9, 0.8, 0.7], [0.9, 0.8, 0.7]
            )

    def test_negative_dose_reports_caller_index(self) -> None:
        p = [0.9, 0.8, 0.7, 0.6]
        with pytest.raises(ValueError, match=r"-2.*at index 2"):
            Calibration.from_arrays([0.0, 1.0, -2.0, 3.0], p, p, p)

    def test_nan_dose_reports_caller_index(self) -> None:
        p = [0.9, 0.8, 0.7, 0.6]
        with pytest.raises(ValueError, match=r"nan.*at index 1"):
            Calibration.from_arrays([0.0, np.nan, 2.0, 3.0], p, p, p)

    @pytest.mark.parametrize("channel", [0, 1, 2])
    def test_nan_pixel_reports_caller_row(self, channel: int) -> None:
        good = [0.9, 0.8, 0.7, 0.6]
        bad = [0.9, 0.8, np.nan, 0.6]
        chans = [bad if c == channel else good for c in range(3)]
        with pytest.raises(ValueError, match=rf"at row 2, channel {channel}"):
            Calibration.from_arrays([3.0, 1.0, 2.0, 0.0], *chans)

    def test_length_mismatch_names_lengths(self) -> None:
        with pytest.raises(ValueError, match=r"4 entries.*3, 4, 4"):
            Calibration.from_arrays(
                [0.0, 1.0, 2.0, 3.0], [0.9, 0.8, 0.7], [0.9] * 4, [0.9] * 4
            )

    def test_unsorted_with_zero_dose_unchanged(self) -> None:
        doses = [3.0, 0.0, 2.0, 1.0]
        r = [0.5, 0.9, 0.6, 0.8]
        g = [0.45, 0.85, 0.55, 0.75]
        b = [0.4, 0.8, 0.5, 0.7]
        cal = Calibration.from_arrays(doses, r, g, b)
        np.testing.assert_array_equal(cal.cal_data.doses, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(cal.cal_data.pixel_values[:, 0], [0.9, 0.8, 0.6, 0.5])
        ref = Calibration.from_arrays(sorted(doses), [0.9, 0.8, 0.6, 0.5],
                                      [0.85, 0.75, 0.55, 0.45], [0.8, 0.7, 0.5, 0.4])
        assert cal.result.red == ref.result.red


class TestFilmMustDarken:
    """Doses given in the wrong order used to give a wrong calibration with no message."""

    DOSES = np.array([0.0, 0.7, 1.4, 3.7])
    RED = np.array([0.67, 0.56, 0.48, 0.33])

    def _calibrate(self, doses, red=None, blue=None) -> None:  # type: ignore[no-untyped-def]
        red = self.RED if red is None else red
        Calibration.from_arrays(doses, red, red * 0.95, red * 0.5 if blue is None else blue)

    def test_swapped_doses_warn(self) -> None:
        with pytest.warns(UserWarning, match=r"1\.4 Gy film is not darker than the 0\.7 Gy film in the red channel"):
            self._calibrate(self.DOSES[[0, 2, 1, 3]])

    @pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 0, 2]])
    def test_right_doses_in_any_order_do_not_warn(self, order: list[int]) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self._calibrate(self.DOSES[order], self.RED[order])

    def test_repeated_doses_are_averaged(self) -> None:
        """Two films at one dose differ by noise, which is not a mistake."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self._calibrate(np.append(self.DOSES, 0.7), np.append(self.RED, 0.562))

    def test_noise_in_blue_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self._calibrate(self.DOSES, blue=np.array([0.360, 0.361, 0.35, 0.33]))


def test_shared_test_curves_look_like_film() -> None:
    """Every channel of the shared fixtures darkens with dose and starts between 0.3 and 0.7."""
    doses = np.linspace(0, 10, 21)
    for curve in (KNOWN_RED, KNOWN_GREEN, KNOWN_BLUE):
        assert np.all(np.diff(curve.pixel(doses)) < 0)
        assert 0.3 < float(curve.pixel(np.array(0.0))) < 0.7


class TestSomeFilmsGrey:
    """One greyscale film among colour films used to bend the green and blue curves with no message."""

    DOSES = np.array([0.0, 0.7, 1.4, 3.7])
    RED = np.array([0.67, 0.56, 0.48, 0.33])

    def _pixels(self, *grey: int) -> list[np.ndarray]:
        factors = np.array([[1.0, 0.95, 0.5]] * 4)
        factors[list(grey)] = 1.0
        return list((self.RED[:, None] * factors).T)

    def test_mixed_films_warn(self) -> None:
        with pytest.warns(UserWarning, match=r"of the 1\.4 Gy film are the same, so it is a greyscale scan"):
            Calibration.from_arrays(self.DOSES, *self._pixels(2))

    @pytest.mark.parametrize("grey", [(), (0, 1, 2, 3)])
    def test_one_kind_of_film_is_silent(self, grey: tuple[int, ...]) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Calibration.from_arrays(self.DOSES, *self._pixels(*grey))
