"""Tests for the film-to-TPS registration module."""

import numpy as np
import pytest
from numpy.typing import NDArray

from chromadose.analysis.registration import (
    apply_rigid_transform,
    register_auto,
    register_manual,
)


def _band_with_cold_spots(
    dx: float, dy: float, angle_deg: float, reaches_edge: bool
) -> NDArray[np.floating]:
    """2 Gy band with two cold spots, moved analytically so nothing is lost at the edges."""
    yy, xx = np.mgrid[0:120, 0:100].astype(np.float64)
    t = np.deg2rad(angle_deg)
    x = np.cos(t) * (xx - 50 - dx) + np.sin(t) * (yy - 60 - dy)
    y = -np.sin(t) * (xx - 50 - dx) + np.cos(t) * (yy - 60 - dy)
    dose = 2.0 * np.exp(-((y / 25) ** 4))
    if not reaches_edge:
        dose = dose * np.exp(-((x / 30) ** 4))
    cold = 0.4 * np.exp(-((x - 12) ** 2 + (y - 8) ** 2) / 60)
    cold = cold + 0.3 * np.exp(-((x + 15) ** 2 + (y + 5) ** 2) / 90)
    return np.asarray(dose * (1 - cold))


class TestRigidTransform:
    def test_identity_transform(self) -> None:
        """Zero translation and rotation should return the same image."""
        image = np.random.default_rng(42).random((20, 30))
        result = apply_rigid_transform(image, dx_px=0, dy_px=0, angle_deg=0)
        np.testing.assert_allclose(result, image, atol=1e-10)

    def test_translation_shifts_image(self) -> None:
        """A known translation should shift content predictably."""
        image = np.zeros((30, 30))
        image[10:20, 10:20] = 1.0  # square block in center

        # Shift right by 5 pixels
        shifted = apply_rigid_transform(image, dx_px=5, dy_px=0, angle_deg=0)
        # The block should now be at columns 15:25
        assert np.mean(shifted[10:20, 15:25]) > 0.8
        assert np.mean(shifted[10:20, 5:10]) < 0.2

    @pytest.mark.parametrize("width", [5, 6])
    def test_half_turn_is_exact(self, width: int) -> None:
        """A film scanned upside down: the edge rows were lost and the rest moved by a pixel."""
        image = np.arange(1.0, 5 * width + 1).reshape(5, width)
        np.testing.assert_allclose(apply_rigid_transform(image, 0, 0, 180), image[::-1, ::-1])

    def test_quarter_turn_is_counter_clockwise(self) -> None:
        image = np.arange(1.0, 26.0).reshape(5, 5)
        np.testing.assert_allclose(apply_rigid_transform(image, 0, 0, 90), np.rot90(image))

    def test_rotation_preserves_total_mass(self) -> None:
        """Small rotation should approximately preserve total sum."""
        image = np.zeros((40, 40))
        image[15:25, 15:25] = 2.0

        rotated = apply_rigid_transform(image, dx_px=0, dy_px=0, angle_deg=5)
        # Total should be similar (small angle, all content stays in frame)
        np.testing.assert_allclose(np.sum(rotated), np.sum(image), rtol=0.05)


class TestAutoRegistration:
    def test_recovers_known_translation(self) -> None:
        """Auto-registration should recover a known translation."""
        # Create a 2D Gaussian blob pattern (rich spatial info in both axes)
        y, x = np.mgrid[0:60, 0:60].astype(np.float64)
        ref = 3.0 * np.exp(-((x - 30)**2 + (y - 30)**2) / (2 * 8**2))

        # Shift by 3px in x = 3mm (pixel_size=1mm)
        evaluated = apply_rigid_transform(ref, dx_px=3, dy_px=2, angle_deg=0)

        result = register_auto(
            ref, evaluated,
            pixel_size_mm=1.0,
            max_shift_mm=10.0,
        )

        # Should recover approximately -3mm, -2mm shift
        np.testing.assert_allclose(result.dx_mm, -3.0, atol=1.0)
        np.testing.assert_allclose(result.dy_mm, -2.0, atol=1.0)

    @pytest.mark.parametrize("shift", [(2.3, 1.5, 0.8), (-4.0, 3.0, -2.0), (0.6, -5.0, 1.5)])
    @pytest.mark.parametrize("field_reaches_edge", [False, True])
    def test_recovers_shift_when_field_reaches_the_edge(
        self, field_reaches_edge: bool, shift: tuple[float, float, float]
    ) -> None:
        """A dose band cut off by the film edge must not stop the optimizer at zero shift."""
        ref = _band_with_cold_spots(0.0, 0.0, 0.0, field_reaches_edge)
        evaluated = _band_with_cold_spots(*shift, field_reaches_edge)

        result = register_auto(ref, evaluated, max_shift_mm=10.0)

        assert (result.dx_mm, result.dy_mm, result.angle_deg) != (0.0, 0.0, 0.0)
        inner = (slice(10, -10), slice(10, -10))
        assert np.abs(evaluated - ref)[inner].max() > 0.2
        assert np.abs(result.registered - ref)[inner].max() < 0.02

    @pytest.mark.parametrize("scale", [1e-13, 0.05, 0.25, 100.0])
    def test_result_does_not_depend_on_the_dose_level(self, scale: float) -> None:
        """At 0.1 Gy the optimizer used to stop at zero shift, since its limits are absolute."""
        ref = _band_with_cold_spots(0.0, 0.0, 0.0, False)
        evaluated = _band_with_cold_spots(2.3, 1.5, 0.8, False)
        at_2_gy = register_auto(ref, evaluated)

        result = register_auto(scale * ref, scale * evaluated)

        assert abs(at_2_gy.dx_mm) > 2
        got = (result.dx_mm, result.dy_mm, result.angle_deg)
        np.testing.assert_allclose(got, (at_2_gy.dx_mm, at_2_gy.dy_mm, at_2_gy.angle_deg), atol=0.01)
        assert result.cost == pytest.approx(scale**2 * at_2_gy.cost, rel=0.05)

    def test_shape_mismatch_raises(self) -> None:
        ref = np.ones((10, 10))
        evl = np.ones((10, 20))
        try:
            register_auto(ref, evl)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestManualRegistration:
    def test_returns_transformed_image(self) -> None:
        image = np.ones((20, 20)) * 2.0
        result = register_manual(image, dx_mm=1.0, dy_mm=0.0, pixel_size_mm=0.5)
        assert result.registered.shape == (20, 20)
        assert result.dx_mm == 1.0

    def test_zero_transform_preserves_image(self) -> None:
        image = np.random.default_rng(42).random((15, 15))
        result = register_manual(image, dx_mm=0, dy_mm=0, angle_deg=0)
        np.testing.assert_allclose(result.registered, image, atol=1e-10)


class TestInputValidation:
    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_pixel_size_must_be_positive_and_finite(self, bad: float) -> None:
        img = np.ones((8, 8))
        with pytest.raises(ValueError, match="pixel_size_mm"):
            register_auto(img, img, pixel_size_mm=bad)
        with pytest.raises(ValueError, match="pixel_size_mm"):
            register_manual(img, 1.0, 1.0, pixel_size_mm=bad)

    @pytest.mark.parametrize("name", ["max_shift_mm", "max_angle_deg"])
    @pytest.mark.parametrize("bad", [-1.0, float("nan")])
    def test_limits_must_be_non_negative(self, name: str, bad: float) -> None:
        img = np.ones((8, 8))
        with pytest.raises(ValueError, match=name):
            register_auto(img, img, **{name: bad})

    @pytest.mark.parametrize("bad", [-1.0, 101.0, float("nan")])
    def test_threshold_must_be_a_percentage(self, bad: float) -> None:
        img = np.ones((8, 8))
        with pytest.raises(ValueError, match="dose_threshold_pct"):
            register_auto(img, img, dose_threshold_pct=bad)

    def test_zero_limits_are_allowed(self) -> None:
        img = np.ones((8, 8))
        result = register_auto(img, img, max_shift_mm=0.0, max_angle_deg=0.0)
        assert result.dx_mm == 0.0 and result.angle_deg == 0.0

    def test_images_must_be_2d(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            apply_rigid_transform(np.ones((4, 4, 3)), 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="2-D"):
            register_manual(np.ones(5), 0.0, 0.0)
        with pytest.raises(ValueError, match="reference must be a 2-D"):
            register_auto(np.ones(5), np.ones(5))

    @pytest.mark.parametrize("which", ["reference", "evaluated"])
    def test_non_finite_doses_rejected(self, which: str) -> None:
        good = np.ones((8, 8))
        bad = good.copy()
        bad[2, 3] = np.nan
        ref, ev = (bad, good) if which == "reference" else (good, bad)
        with pytest.raises(ValueError, match="finite"):
            register_auto(ref, ev)


def test_whole_number_maps_are_not_rounded() -> None:
    y, x = np.mgrid[:40, :40]
    dose = np.round(5 * np.exp(-((x - 20) ** 2 + (y - 18) ** 2) / 60.0))
    whole = dose.astype(np.uint8)
    np.testing.assert_allclose(
        register_manual(whole, 0.5, 0.0).registered, register_manual(dose, 0.5, 0.0).registered
    )
    moved = np.roll(whole, 2, axis=1)
    got, expected = register_auto(whole, moved), register_auto(dose, moved.astype(float))
    assert got.dx_mm == pytest.approx(expected.dx_mm)
    assert got.dx_mm == pytest.approx(-2, abs=0.1)
