"""Tests for TIFF loading, in particular where the film's DPI comes from."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile

from chromadose.core.image import _array_to_film_scan, load_tiff, load_tiff_averaged


def _write(path: Path, **kwargs: object) -> Path:
    """Write a small RGB TIFF with the given resolution tags."""
    tifffile.imwrite(path, np.zeros((8, 8, 3), np.uint16), photometric="rgb", **kwargs)
    return path


class TestFilmDpi:
    def test_inches(self, tmp_path: Path) -> None:
        scan = load_tiff(_write(tmp_path / "a.tif", resolution=(150, 150), resolutionunit="INCH"))
        assert scan.dpi == pytest.approx(150.0)
        assert not scan.dpi_assumed
        assert scan.pixel_size_mm == pytest.approx(25.4 / 150)

    def test_centimetres_are_converted(self, tmp_path: Path) -> None:
        """Pixels per centimetre used to be read as pixels per inch (2.54x too coarse)."""
        per_cm = 150 / 2.54
        scan = load_tiff(
            _write(tmp_path / "a.tif", resolution=(per_cm, per_cm), resolutionunit="CENTIMETER")
        )
        assert scan.dpi == pytest.approx(150.0, rel=1e-3)
        assert not scan.dpi_assumed
        assert scan.pixel_size_mm == pytest.approx(25.4 / 150, rel=1e-3)

    def test_pixels_that_are_not_square_give_a_warning(self, tmp_path: Path) -> None:
        """Only the resolution across was read, so distances down the film were wrong in silence."""
        path = _write(tmp_path / "a.tif", resolution=(150, 75), resolutionunit="INCH")
        with pytest.warns(UserWarning, match=r"a\.tif was scanned at 150 x 75 .*not square"):
            assert load_tiff(path).dpi == pytest.approx(150.0)

    @pytest.mark.parametrize("resolution", [(150, 150), (150, 150.3), (0, 150)])
    def test_equal_or_missing_resolution_gives_no_warning(
        self, tmp_path: Path, resolution: tuple[float, float]
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_tiff(_write(tmp_path / "a.tif", resolution=resolution, resolutionunit="INCH"))

    def test_no_resolution_is_assumed_72(self, tmp_path: Path) -> None:
        """tifffile writes 1/1 with unit NONE by default; that used to read as 1 dpi (25.4 mm)."""
        scan = load_tiff(_write(tmp_path / "a.tif"))
        assert scan.dpi == 72.0
        assert scan.dpi_assumed
        assert scan.pixel_size_mm == pytest.approx(25.4 / 72)

    def test_unit_none_carries_no_scale(self, tmp_path: Path) -> None:
        """With unit NONE the numbers are only an aspect ratio, so the value is not trusted."""
        scan = load_tiff(_write(tmp_path / "a.tif", resolution=(150, 150), resolutionunit="NONE"))
        assert scan.dpi == 72.0
        assert scan.dpi_assumed

    def test_grayscale_scan_carries_the_flag(self, tmp_path: Path) -> None:
        path = tmp_path / "gray.tif"
        tifffile.imwrite(path, np.zeros((8, 8), np.uint16), resolution=(300, 300), resolutionunit="INCH")
        scan = load_tiff(path)
        assert scan.dpi == pytest.approx(300.0)
        assert not scan.dpi_assumed

    def test_a_directly_built_scan_is_not_flagged(self) -> None:
        from chromadose.core.types import FilmScan

        ones = np.ones((4, 4))
        assert not FilmScan(red=ones, green=ones, blue=ones, dpi=150).dpi_assumed


class TestAveraged:
    def test_keeps_dpi_and_flag(self, tmp_path: Path) -> None:
        paths = [
            _write(tmp_path / f"{i}.tif", resolution=(150, 150), resolutionunit="INCH")
            for i in range(2)
        ]
        scan = load_tiff_averaged(list(paths))
        assert scan.dpi == pytest.approx(150.0)
        assert not scan.dpi_assumed

    def test_assumed_flag_survives_averaging(self, tmp_path: Path) -> None:
        scan = load_tiff_averaged([_write(tmp_path / f"{i}.tif") for i in range(2)])
        assert scan.dpi_assumed

    def test_mixed_dpi_raises_naming_files_and_values(self, tmp_path: Path) -> None:
        a = _write(tmp_path / "a.tif", resolution=(72, 72), resolutionunit="INCH")
        b = _write(tmp_path / "b.tif", resolution=(150, 150), resolutionunit="INCH")
        with pytest.raises(ValueError, match=r"a\.tif: 72 dpi.*b\.tif: 150 dpi"):
            load_tiff_averaged([a, b])

    def test_tiny_dpi_difference_is_tolerated(self, tmp_path: Path) -> None:
        a = _write(tmp_path / "a.tif", resolution=(150, 150), resolutionunit="INCH")
        b = _write(tmp_path / "b.tif", resolution=(150.2, 150.2), resolutionunit="INCH")
        assert load_tiff_averaged([a, b]).dpi == pytest.approx(150.0, rel=1e-2)

    def test_assumed_flag_if_any_input_assumed(self, tmp_path: Path) -> None:
        # one scan carries 72 dpi, the other has no resolution (assumed 72)
        a = _write(tmp_path / "a.tif", resolution=(72, 72), resolutionunit="INCH")
        b = _write(tmp_path / "b.tif")
        scan = load_tiff_averaged([a, b])
        assert scan.dpi == pytest.approx(72.0)
        assert scan.dpi_assumed


class TestChannelCount:
    def test_single_channel_axis_is_grayscale(self, tmp_path: Path) -> None:
        path = tmp_path / "g.tif"
        tifffile.imwrite(path, np.full((6, 7, 1), 255, np.uint8), photometric="minisblack")
        scan = load_tiff(path)
        assert scan.shape == (6, 7)
        assert np.array_equal(scan.red, scan.green)
        assert np.allclose(scan.blue, 1.0)

    def test_two_channels_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"\(5, 6, 2\).*RGB or grayscale"):
            _array_to_film_scan(np.zeros((5, 6, 2), np.uint8), None)

    def test_two_channel_file_raises_from_load_tiff(self, tmp_path: Path) -> None:
        path = tmp_path / "ga.tif"
        tifffile.imwrite(path, np.zeros((5, 6, 2), np.uint8), photometric="minisblack")
        with pytest.raises(ValueError, match="RGB or grayscale"):
            load_tiff(path)
        with pytest.raises(ValueError, match="RGB or grayscale"):
            load_tiff_averaged([path])

    @pytest.mark.parametrize("channels", [3, 4])
    def test_rgb_and_rgba_use_first_three_channels(self, channels: int) -> None:
        data = np.zeros((4, 5, channels), np.uint8)
        data[..., 0], data[..., 1], data[..., 2] = 255, 0, 51
        scan = _array_to_film_scan(data, 100.0)
        assert np.allclose(scan.red, 1.0)
        assert np.allclose(scan.green, 0.0)
        assert np.allclose(scan.blue, 0.2)


class TestPages:
    @pytest.mark.parametrize("pages", [2, 5])
    def test_greyscale_pages_are_not_read_as_colours(self, tmp_path: Path, pages: int) -> None:
        path = tmp_path / "pages.tif"
        tifffile.imwrite(path, np.zeros((pages, 20, 30), dtype=np.uint16), photometric="minisblack")
        with tifffile.TiffFile(path) as tif:
            assert len(tif.pages) == pages
        with pytest.raises(ValueError, match=rf"\({pages}, 20, 30\).*load_tiff_averaged"):
            load_tiff(path)

    @pytest.mark.parametrize("channels", [3, 4])
    def test_channels_first_is_still_read(self, channels: int) -> None:
        data = np.stack([np.full((20, 30), 1000 * (c + 1), dtype=np.uint16) for c in range(channels)])
        scan = _array_to_film_scan(data, 72.0)
        assert scan.shape == (20, 30)
        for i, channel in enumerate((scan.red, scan.green, scan.blue)):
            np.testing.assert_allclose(channel, 1000 * (i + 1) / 65535)


class TestColourKinds:
    """A file whose numbers are not RGB used to be read as if they were, with no message."""

    @pytest.mark.parametrize(
        ("kind", "channels", "name"),
        [("miniswhite", 1, "0 as white"), ("separated", 4, "CMYK"), ("ycbcr", 3, "YCbCr"), ("cielab", 3, "CIELAB")],
    )
    def test_other_colours_are_refused(self, tmp_path: Path, kind: str, channels: int, name: str) -> None:
        path = tmp_path / "scan.tif"
        shape = (8, 10) if channels == 1 else (8, 10, channels)
        tifffile.imwrite(path, np.full(shape, 90, np.uint8), photometric=kind)
        with pytest.raises(ValueError, match=f"{name}.*48-bit RGB"):
            load_tiff(path)

    def test_a_palette_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "scan.tif"
        colormap = np.zeros((3, 256), np.uint16)
        tifffile.imwrite(path, np.full((8, 10), 3, np.uint8), photometric="palette", colormap=colormap)
        with pytest.raises(ValueError, match="palette colour"):
            load_tiff(path)

    def test_rgb_with_alpha_is_still_read(self, tmp_path: Path) -> None:
        path = tmp_path / "scan.tif"
        data = np.full((8, 10, 4), [200, 120, 60, 255], np.uint8)
        tifffile.imwrite(path, data, photometric="rgb", extrasamples=["unassalpha"])
        scan = load_tiff(path)
        assert [round(float(c.mean()) * 255) for c in (scan.red, scan.green, scan.blue)] == [200, 120, 60]


def test_float_rgb_scale_is_shared_across_channels():
    """A float scan in 16-bit counts is scaled in every channel, even a dark one."""
    from chromadose.core.image import _array_to_film_scan

    data = np.zeros((4, 4, 3), dtype=np.float32)
    data[..., 0] = 0.5  # red never exceeds 1.0 on its own
    data[..., 1] = 30000.0
    data[..., 2] = 60000.0
    scan = _array_to_film_scan(data, 72.0)
    np.testing.assert_allclose(scan.red, 0.5 / 65535.0, rtol=1e-6)
    np.testing.assert_allclose(scan.green, 30000.0 / 65535.0, rtol=1e-6)


def test_float_rgb_in_unit_range_is_unchanged():
    from chromadose.core.image import _array_to_film_scan

    data = np.full((3, 3, 3), 0.25, dtype=np.float32)
    scan = _array_to_film_scan(data, 72.0)
    np.testing.assert_allclose(scan.red, 0.25)


class TestPixelTypes:
    @pytest.mark.parametrize("dtype", [np.uint32, np.int16, np.bool_])
    def test_unknown_scale_is_refused_by_name(self, dtype: type) -> None:
        data = np.ones((20, 30, 3), dtype=dtype)
        with pytest.raises(ValueError, match=np.dtype(dtype).name):
            _array_to_film_scan(data, 72.0)
        with pytest.raises(ValueError, match=np.dtype(dtype).name):
            _array_to_film_scan(data[:, :, 0], 72.0)

    def test_uint32_file_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "scan32.tif"
        tifffile.imwrite(path, np.full((20, 30, 3), 2**32 - 1, dtype=np.uint32), photometric="rgb")
        with pytest.raises(ValueError, match="uint32.*16-bit"):
            load_tiff(path)

    @pytest.mark.parametrize("value", [-5.0, 70000.0])
    @pytest.mark.parametrize("channel", [0, 2])
    def test_float_outside_16_bit_range_is_refused_with_the_value(self, value: float, channel: int) -> None:
        data = np.full((20, 30, 3), 100.0, dtype=np.float32)
        data[4, 5, channel] = value
        with pytest.raises(ValueError, match=f"{value:g} is outside"):
            _array_to_film_scan(data, 72.0)

    @pytest.mark.parametrize(
        ("dtype", "value", "expected"),
        [
            (np.uint8, 255, 1.0),
            (np.uint16, 65535, 1.0),
            (np.float32, 0.5, 0.5),
            (np.float64, 65535.0, 1.0),
        ],
    )
    def test_known_types_keep_their_scale(self, dtype: type, value: float, expected: float) -> None:
        scan = _array_to_film_scan(np.full((20, 30, 3), value, dtype=dtype), 72.0)
        np.testing.assert_allclose(scan.green, expected)

    def test_nan_still_passes_through(self) -> None:
        data = np.full((20, 30, 3), 0.5)
        data[0, 0, 1] = np.nan
        scan = _array_to_film_scan(data, 72.0)
        assert np.isnan(scan.green[0, 0])
        np.testing.assert_allclose(scan.red, 0.5)


class TestIgnoredParts:
    """A file can say more than a FilmScan follows; it used to be left out without a word."""

    @staticmethod
    def _pages(path: Path, *shapes: tuple[int, int], **last: object) -> Path:
        with tifffile.TiffWriter(path) as tif:
            for i, shape in enumerate(shapes):
                extra = last if i == len(shapes) - 1 else {}
                tif.write(np.full((*shape, 3), 1000 * (i + 1), np.uint16), photometric="rgb", **extra)
        return path

    @pytest.mark.parametrize("second", [(8, 8), (6, 5)])
    def test_further_pages_give_a_warning(self, tmp_path: Path, second: tuple[int, int]) -> None:
        path = self._pages(tmp_path / "a.tif", (8, 8), second)
        with pytest.warns(UserWarning, match=r"a\.tif has 2 pages, and only the first is read"):
            scan = load_tiff(path)
        assert scan.shape == (8, 8)
        assert scan.red.max() == pytest.approx(1000 / 65535)

    def test_a_preview_gives_no_warning(self, tmp_path: Path) -> None:
        path = self._pages(tmp_path / "a.tif", (8, 8), (4, 4), subfiletype=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_tiff(path)

    def test_colours_in_separate_planes_give_no_warning(self, tmp_path: Path) -> None:
        path = tmp_path / "a.tif"
        tifffile.imwrite(path, np.zeros((3, 8, 8), np.uint16), photometric="rgb", planarconfig="separate")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_tiff(path)

    def test_orientation(self, tmp_path: Path) -> None:
        turned = _write(tmp_path / "a.tif", extratags=[(274, "H", 1, 6, True)])
        with pytest.warns(UserWarning, match=r"a\.tif asks .* turned by 90 degrees \(TIFF Orientation 6\)"):
            load_tiff(turned)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_tiff(_write(tmp_path / "b.tif", extratags=[(274, "H", 1, 1, True)]))
