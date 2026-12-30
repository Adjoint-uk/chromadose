"""TIFF image loading and RGB channel separation."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import tifffile
from numpy.typing import NDArray

from chromadose.core.types import FilmScan

# 16-bit max value for normalization
_UINT16_MAX = 65535.0

# Used when a TIFF carries no usable resolution; FilmScan.dpi_assumed is then True.
_DEFAULT_DPI = 72.0

# Relative tolerance when checking that averaged scans share one DPI.
_DPI_RTOL = 0.005

# TIFF ResolutionUnit values (tag 296).
_RESUNIT_INCH = 2
_RESUNIT_CENTIMETER = 3
_CM_PER_INCH = 2.54

# TIFF colour kinds (PhotometricInterpretation, tag 262) whose numbers are not red, green and
# blue brightness, or grey brightness with 0 as black. Read as if they were, they give a wrong dose.
_UNREADABLE_COLOURS = {
    0: "greyscale with 0 as white",
    3: "palette colour",
    5: "CMYK",
    6: "YCbCr",
    8: "CIELAB",
    9: "ICCLAB",
    10: "ITULAB",
}
# TIFF Orientation (tag 274) values other than 1, which is "as stored".
_TURNED = {
    2: "mirrored left to right",
    3: "turned by 180 degrees",
    4: "mirrored top to bottom",
    5: "mirrored and turned by 90 degrees",
    6: "turned by 90 degrees",
    7: "mirrored and turned by 90 degrees",
    8: "turned by 90 degrees",
}
_YCBCR = 6
# tifffile turns YCbCr into RGB when it decodes JPEG (old style, current, and lossy DNG).
_JPEG_COMPRESSIONS = (6, 7, 34892)


def load_tiff(path: str | Path) -> FilmScan:
    """Load a scanned TIFF image and return a FilmScan with normalized RGB channels.

    Handles 8-bit, 16-bit, and float TIFF images. Pixel values are normalized
    to [0, 1] range. Other pixel types, and float values below 0 or above 65535,
    raise ``ValueError``.

    Parameters:
        path: Path to a TIFF file (RGB, scanned film).

    Returns:
        FilmScan with separated R, G, B channels and DPI metadata.

    Raises:
        ValueError: If the file does not hold one RGB or greyscale image, such as
            a file with several greyscale pages, or holds its colours in another
            form, such as CMYK or a palette.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TIFF file not found: {path}")

    with tifffile.TiffFile(path) as tif:
        _check_colours(tif)
        data = tif.asarray()
        # Extract DPI from TIFF tags if available
        dpi = _extract_dpi(tif)
        uneven = _uneven_resolution(tif)
        ignored = _ignored_parts(tif)

    for note in ignored:
        warnings.warn(f"{path.name} {note}", UserWarning, stacklevel=2)
    if uneven is not None:
        across, down = uneven
        warnings.warn(
            f"{path.name} was scanned at {across:g} x {down:g} pixels per unit, so its pixels are not square. "
            "Distances down the film, and so gamma and DICOM exports, will be wrong. "
            "Scan it again with the same resolution both ways.",
            UserWarning,
            stacklevel=2,
        )
    return _array_to_film_scan(data, dpi)


def load_tiff_averaged(paths: list[str | Path]) -> FilmScan:
    """Load multiple TIFF scans and average them to reduce noise.

    All images must have the same dimensions and the same DPI (within 0.5 %);
    scans at different resolutions would give a wrong pixel size, so they raise
    ``ValueError`` rather than being resampled. The result is marked
    ``dpi_assumed`` if any input was.

    Parameters:
        paths: List of paths to TIFF files of the same film.

    Returns:
        FilmScan with averaged RGB channels.
    """
    if not paths:
        raise ValueError("At least one path is required")

    scans = [load_tiff(p) for p in paths]

    # Verify all same shape
    shapes = {s.shape for s in scans}
    if len(shapes) > 1:
        raise ValueError(f"All scans must have the same dimensions, got: {shapes}")

    # Verify all same resolution (a mixed set would give a wrong mm per pixel)
    ref_dpi = scans[0].dpi
    if any(not np.isclose(s.dpi, ref_dpi, rtol=_DPI_RTOL) for s in scans):
        listing = ", ".join(f"{Path(p).name}: {s.dpi:g} dpi" for p, s in zip(paths, scans))
        raise ValueError(f"All scans must have the same DPI, got: {listing}")

    red = np.mean([s.red for s in scans], axis=0)
    green = np.mean([s.green for s in scans], axis=0)
    blue = np.mean([s.blue for s in scans], axis=0)

    return FilmScan(
        red=red,
        green=green,
        blue=blue,
        dpi=scans[0].dpi,
        dpi_assumed=any(s.dpi_assumed for s in scans),
    )


def _check_colours(tif: tifffile.TiffFile) -> None:
    """Raise ``ValueError`` if the file's numbers are not RGB or black-is-zero greyscale."""
    page = tif.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        return
    kind = int(page.photometric)
    if kind == _YCBCR and int(page.compression) in _JPEG_COMPRESSIONS:
        return
    if kind in _UNREADABLE_COLOURS:
        raise ValueError(
            f"The TIFF is {_UNREADABLE_COLOURS[kind]}, not RGB. Scan the film again as 48-bit RGB with colour "
            "correction off: converting the file changes the pixel values the dose is calculated from."
        )


def _array_to_film_scan(data: NDArray, dpi: float | None) -> FilmScan:  # type: ignore[type-arg]
    """Convert a raw numpy array from TIFF to a FilmScan.

    ``dpi=None`` means the file gave no usable resolution: the default is used
    and the scan is marked ``dpi_assumed``.
    """
    assumed = dpi is None
    dpi = _DEFAULT_DPI if dpi is None else dpi
    if data.ndim == 2:
        # Grayscale — treat as single channel replicated
        normalized = _normalize(data)
        return FilmScan(
            red=normalized, green=normalized, blue=normalized, dpi=dpi, dpi_assumed=assumed
        )

    if data.ndim == 3:
        if data.shape[2] == 1:
            # (H, W, 1): a single channel, same as a 2-D grayscale scan
            normalized = _normalize(data[:, :, 0])
            return FilmScan(
                red=normalized, green=normalized, blue=normalized, dpi=dpi, dpi_assumed=assumed
            )
        if data.shape[2] == 2:
            raise ValueError(
                f"Unsupported TIFF shape {data.shape}: 2 channels. "
                "An RGB or grayscale scan is needed."
            )
        if data.shape[2] <= 4:
            # (H, W, C) layout — standard (alpha, if any, is ignored)
            peak = _float_peak(data[:, :, :3])
            red = _normalize(data[:, :, 0], peak)
            green = _normalize(data[:, :, 1], peak)
            blue = _normalize(data[:, :, 2], peak)
        elif data.shape[0] in (3, 4):
            # (C, H, W) layout — some scanners
            peak = _float_peak(data[:3])
            red = _normalize(data[0, :, :], peak)
            green = _normalize(data[1, :, :], peak)
            blue = _normalize(data[2, :, :], peak)
        else:
            raise ValueError(
                f"Unsupported TIFF shape {data.shape}: {data.shape[0]} greyscale pages. "
                "One RGB or greyscale image per file is needed. To average repeat scans, "
                "save each as its own file and use load_tiff_averaged."
            )

        return FilmScan(red=red, green=green, blue=blue, dpi=dpi, dpi_assumed=assumed)

    raise ValueError(f"Unexpected TIFF array shape: {data.shape}")


def _float_peak(data: NDArray) -> float | None:  # type: ignore[type-arg]
    """Largest value across the colour channels of a float scan, or None for other dtypes.

    The scale of a float scan (0-1 or 16-bit counts) is decided once for the whole
    image, so a dark channel that stays below 1.0 is not left unscaled next to
    channels that are divided by 65535.
    """
    if not np.issubdtype(data.dtype, np.floating) or data.size == 0:
        return None
    peak = np.nanmax(data) if not np.all(np.isnan(data)) else 0.0
    return float(peak)


def _normalize(
    channel: NDArray,  # type: ignore[type-arg]
    peak: float | None = None,
) -> NDArray[np.floating]:
    """Normalize pixel values to [0, 1].

    ``peak`` is the maximum over all colour channels of a float scan; it defaults
    to this channel's own maximum.

    Raises:
        ValueError: For a pixel type other than uint8, uint16 or float, and for a
            float value below 0 or above 65535: their scale is not known.
    """
    if channel.dtype == np.uint16:
        return channel.astype(np.float64) / _UINT16_MAX
    elif channel.dtype == np.uint8:
        return channel.astype(np.float64) / 255.0
    elif np.issubdtype(channel.dtype, np.floating):
        # NaN fails both comparisons, so it passes through
        outside = channel[(channel < 0) | (channel > _UINT16_MAX)]
        if outside.size:
            raise ValueError(
                f"Pixel value {outside[0]:g} is outside 0 to 65535, so the scan can't be scaled. "
                "Save it as a 16-bit TIFF."
            )
        if (channel.max() if peak is None else peak) > 1.0:
            return channel.astype(np.float64) / _UINT16_MAX
        return channel.astype(np.float64)
    raise ValueError(
        f"Unsupported pixel type {channel.dtype}: its scale is not known. Save the scan as a 16-bit TIFF."
    )


def _ignored_parts(tif: tifffile.TiffFile) -> list[str]:
    """What the file says that a FilmScan does not follow: further pages, and a turned or mirrored display."""
    notes = []
    # A reduced copy (NewSubfileType, tag 254, bit 0) is a preview of the scan, not another film.
    pages = [p for p in tif.pages if not (isinstance(p, tifffile.TiffPage) and p.is_reduced)]
    read = len(tif.series[0].pages)
    if len(pages) > read:
        notes.append(
            f"has {len(pages)} pages, and only the first {'is' if read == 1 else f'{read} are'} read. "
            "If they are different films or repeat scans, save each as its own file."
        )
    page = tif.pages[0]
    orientation = page.tags.get("Orientation") if isinstance(page, tifffile.TiffPage) else None
    if orientation is not None and int(orientation.value) in _TURNED:
        notes.append(
            f"asks for the image to be shown {_TURNED[int(orientation.value)]} (TIFF Orientation "
            f"{int(orientation.value)}). It is read as stored, so the dose map is not laid out as image "
            "viewers show the film. Check that it matches the reference."
        )
    return notes


def _uneven_resolution(tif: tifffile.TiffFile) -> tuple[float, float] | None:
    """The file's (across, down) resolution if the two differ, else None.

    A FilmScan has one pixel size, taken from the resolution across. The ratio also
    counts when the unit is "none", where it is the shape of a pixel.
    """
    page = tif.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        return None
    try:
        (xn, xd), (yn, yd) = page.tags["XResolution"].value, page.tags["YResolution"].value
        across, down = float(xn) / float(xd), float(yn) / float(yd)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if across <= 0 or down <= 0 or np.isclose(across, down, rtol=_DPI_RTOL):
        return None
    return across, down


def _extract_dpi(tif: tifffile.TiffFile) -> float | None:
    """DPI from the TIFF's resolution tags, or None if it can't be determined.

    Honours ``ResolutionUnit``: inches (also the TIFF default when the tag is
    absent) are used as is, and centimetres are converted. A unit of "none"
    means the numbers carry no physical scale (tifffile writes 1/1 with that
    unit when no resolution is given), so it is treated as unknown rather than
    read as 1 dpi.
    """
    try:
        page = tif.pages[0]
        # Only TiffPage carries .tags — TiffFrame is a lightweight view.
        if not isinstance(page, tifffile.TiffPage):
            return None
        tags = page.tags
        if "XResolution" not in tags:
            return None
        res = tags["XResolution"].value
        if isinstance(res, tuple) and len(res) == 2:
            per_unit = float(res[0]) / float(res[1])
        else:
            per_unit = float(res)
        unit = int(tags["ResolutionUnit"].value) if "ResolutionUnit" in tags else _RESUNIT_INCH
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None

    if not np.isfinite(per_unit) or per_unit <= 0:
        return None
    if unit == _RESUNIT_INCH:
        return per_unit
    if unit == _RESUNIT_CENTIMETER:
        return per_unit * _CM_PER_INCH
    return None
