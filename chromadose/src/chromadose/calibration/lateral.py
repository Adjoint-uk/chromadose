"""Lateral scanner response correction.

Flatbed scanners read the same film differently depending on where it lies
across the bed, perpendicular to the scan direction (the "lateral response
artefact"). The effect grows towards the edges of the bed, grows with dose,
and differs between colour channels: it is largest in blue and smallest in red
for EBT3/EBT4 film. Uncorrected, it biases dose by several percent 5-10 cm off
centre, and multichannel methods do not remove it, because it is not the same
in every channel.

Model
-----
Lewis and Chan (2015) showed that, for each channel k, the pixel value a film
would give at the scanner centre is an affine function of the value it gives
at lateral position x, with coefficients that depend on x but not on dose:

    p_centre = A_k(x) + B_k(x) * p(x),        A_k(0) = 0, B_k(0) = 1.

Here that is written as an additive correction, p_centre = p + g_0(x) + g_1(x) p,
with g_0 = A and g_1 = B - 1. ``response_order=2`` adds a term g_2(x) p^2 for
scanners whose correction is not affine in pixel value; it is an extension of
the published model, in the spirit of the "full" correction of Guo and Wang
(2026), and needs at least three dose levels.

Fitting
-------
The coefficients are found from films at two or more dose levels, each read at
several lateral positions. Doses need not be known: only that each film is
uniform. All films and positions are fitted together by linear least squares,
with the unknown centre value of each film as a free parameter, so every
measurement is used rather than two anchor films (Lewis and Chan used an
unexposed film and one at 8-16 Gy). Between the measured positions the
coefficients are interpolated linearly, as Lewis and Chan did, or with PCHIP,
as Guo and Wang did; ``interpolation="polynomial"`` instead fits each g_m(x)
as a polynomial in x with no constant term.

Two measurement protocols fit this:

- *Moved pieces* (Lewis and Chan; Guo and Wang): small uniformly exposed film
  pieces scanned at each of several lateral positions, ideally in a cyclic
  shift so each piece is read everywhere. Beam and film nonuniformity cancel.
  Build the arrays yourself and call :meth:`LateralCorrection.fit`.
- *Long strips* (as in OMG Dosimetry): strips exposed to a large uniform field
  and laid across the bed. Use :meth:`LateralCorrection.from_strips`. Any
  nonuniformity of the exposure along the strip is read as scanner response,
  so use a flat field or correct for its profile first.

Apply the correction to every film before calibration and dose solving,
including calibration films, so that all pixel values refer to the scanner
centre. It is a property of the scanner (and film model and orientation), not
of the film lot, so one correction serves many calibrations.

References
----------
Lewis D, Chan MF. Correcting lateral response artifacts from flatbed scanners
for radiochromic film dosimetry. Med Phys. 2015;42(1):416-429.
PMID: 25563282.

Guo L, Wang KK-H. Explicit pixel-value correction of lateral response
artifacts in radiochromic film dosimetry: evaluation of single-, double-, and
triple-channel methods. arXiv:2609.27224 (2026).

van Battum LJ, Huizenga H, Verdaasdonk RM, Heukelom S. How flatbed scanners
upset accurate film dosimetry. Phys Med Biol. 2016;61(2):625-649.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from chromadose.core.types import FilmScan

Interpolation = Literal["linear", "pchip", "polynomial"]

CHANNEL_NAMES = ("red", "green", "blue")
_FORMAT = "chromadose-lateral-1"
_POSITION_TOL_MM = 1e-6


@dataclass(frozen=True)
class ChannelFit:
    """Fitted lateral correction for one colour channel.

    Attributes:
        values: For ``linear``/``pchip``: g_m at each node, shape
            (response_order + 1, n_nodes), zero at the reference node. For
            ``polynomial``: coefficients of x^1..x^degree, shape
            (response_order + 1, degree).
        cov: Covariance of ``values.ravel()`` from the least-squares fit, or
            None when the fit had no residual degrees of freedom.
        rms_residual: RMS misfit of the model to the measurements, in pixel
            value. Compare with the noise of a single ROI mean: a much larger
            value means the model does not describe the scanner (try
            ``response_order=2`` or check the data).
        n_measurements: Number of (film, position) values used.
    """

    values: NDArray[np.floating]
    cov: NDArray[np.floating] | None
    rms_residual: float
    n_measurements: int


class LateralCorrection:
    """Per-channel lateral response correction to the scanner centre.

    Use :meth:`fit` or :meth:`from_strips` to create one, :meth:`apply` to
    correct a film, and :meth:`save`/:meth:`load` to keep it.

    Lateral positions are in mm, measured across the scanner bed (along the
    CCD array, perpendicular to the scan direction) from the reference
    position, normally the bed centre.
    """

    def __init__(
        self,
        channels: Sequence[ChannelFit],
        *,
        interpolation: Interpolation,
        response_order: int,
        nodes_mm: NDArray[np.floating],
        reference_mm: float = 0.0,
    ) -> None:
        if len(channels) != 3:
            raise ValueError("a lateral correction needs one fit per RGB channel")
        if interpolation not in ("linear", "pchip", "polynomial"):
            raise ValueError(f"unknown interpolation {interpolation!r}")
        self.channels = tuple(channels)
        self.interpolation: Interpolation = interpolation
        self.response_order = int(response_order)
        self.nodes_mm = np.asarray(nodes_mm, dtype=np.float64)
        self.reference_mm = float(reference_mm)
        self._pchip: list[list[PchipInterpolator]] | None = None
        if interpolation == "pchip":
            self._pchip = [
                [PchipInterpolator(self.nodes_mm, ch.values[m]) for m in range(self.response_order + 1)]
                for ch in self.channels
            ]

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(
        cls,
        positions_mm: NDArray[np.floating] | Sequence[float],
        pixel_values: NDArray[np.floating],
        *,
        interpolation: Interpolation = "linear",
        degree: int = 4,
        response_order: int = 1,
        reference_mm: float = 0.0,
    ) -> LateralCorrection:
        """Fit the correction from uniform films read at several lateral positions.

        Parameters:
            positions_mm: Lateral positions in mm, shape (n_positions,).
            pixel_values: Mean pixel values, shape (n_films, n_positions, 3),
                normalised to [0, 1]. Each film is one uniform dose level.
                NaN marks a position where a film was not measured.
            interpolation: ``"linear"`` (Lewis and Chan 2015), ``"pchip"``
                (Guo and Wang 2026) or ``"polynomial"``. The first two need a
                measurement at ``reference_mm``.
            degree: Polynomial degree in x for ``"polynomial"``.
            response_order: 1 for the published affine model; 2 adds a
                quadratic term in pixel value.
            reference_mm: The position all values are mapped to (the bed centre
                in the published method).

        Returns:
            The fitted correction.
        """
        x = np.asarray(positions_mm, dtype=np.float64)
        pv = np.asarray(pixel_values, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("positions_mm must be one-dimensional")
        if pv.ndim != 3 or pv.shape[1] != x.shape[0] or pv.shape[2] != 3:
            raise ValueError(
                "pixel_values must have shape (n_films, n_positions, 3), "
                f"got {pv.shape} for {x.shape[0]} positions"
            )
        if response_order not in (1, 2):
            raise ValueError("response_order must be 1 or 2")
        if len(np.unique(x)) != len(x):
            raise ValueError("positions_mm must not repeat; average repeated reads first")
        order = np.argsort(x)
        x, pv = x[order], pv[:, order, :]
        xr = x - reference_mm
        ref_idx: int | None = None

        if interpolation in ("linear", "pchip"):
            ref = np.flatnonzero(np.abs(xr) < _POSITION_TOL_MM)
            if ref.size != 1:
                raise ValueError(
                    f"{interpolation!r} interpolation needs a measurement at the reference "
                    f"position {reference_mm} mm; use interpolation='polynomial' otherwise"
                )
            ref_idx = int(ref[0])

            def basis(xs: NDArray[np.floating]) -> NDArray[np.floating]:
                # Indicator of each non-reference node.
                b = np.zeros((xs.size, x.size))
                b[np.arange(xs.size), np.searchsorted(x, xs)] = 1.0
                return np.delete(b, ref_idx, axis=1)
        elif interpolation == "polynomial":
            if degree < 1:
                raise ValueError("degree must be at least 1")

            def basis(xs: NDArray[np.floating]) -> NDArray[np.floating]:
                return np.stack([(xs - reference_mm) ** k for k in range(1, degree + 1)], axis=1)
        else:
            raise ValueError(f"unknown interpolation {interpolation!r}")

        fits = [
            _fit_channel(x, pv[:, :, k], basis, response_order, ref_idx) for k in range(3)
        ]
        return cls(
            fits,
            interpolation=interpolation,
            response_order=response_order,
            nodes_mm=x,
            reference_mm=reference_mm,
        )

    @classmethod
    def from_strips(
        cls,
        strips: Sequence[FilmScan],
        *,
        origin_mm: float | Sequence[float] | None = None,
        axis: int = 1,
        bin_mm: float = 5.0,
        edge_mm: float = 3.0,
        interpolation: Interpolation = "linear",
        degree: int = 4,
        response_order: int = 1,
    ) -> LateralCorrection:
        """Fit from long uniformly exposed strips laid across the scanner bed.

        Each strip is reduced to a lateral profile: the median along the scan
        direction, then the mean in bins of ``bin_mm`` centred on multiples of
        ``bin_mm`` from the bed centre, so all strips share the same positions
        and the centre is one of them.

        Parameters:
            strips: One scan per dose level (an unexposed strip counts).
            origin_mm: Lateral position of the centre of the first pixel along
                ``axis``, relative to the bed centre; one value for all strips
                or one per strip. None means each strip was centred on the bed.
            axis: Image axis that runs across the bed (1: columns, the default).
            bin_mm: Width of the lateral bins.
            edge_mm: Width dropped at each end of a strip (cut edges read badly).
            interpolation, degree, response_order: As for :meth:`fit`.
        """
        if len(strips) < response_order + 1:
            raise ValueError(f"need at least {response_order + 1} strips at different doses")
        origins = _per_strip(origin_mm, len(strips))
        profiles = [
            lateral_profile(s, origin_mm=o, axis=axis, bin_mm=bin_mm, edge_mm=edge_mm)
            for s, o in zip(strips, origins, strict=True)
        ]
        grid = np.unique(np.concatenate([p[0] for p in profiles]))
        pv = np.full((len(strips), grid.size, 3), np.nan)
        for i, (pos, vals) in enumerate(profiles):
            pv[i, np.searchsorted(grid, pos), :] = vals
        return cls.fit(
            grid, pv, interpolation=interpolation, degree=degree, response_order=response_order
        )

    # ------------------------------------------------------------ evaluate
    @property
    def fitted_range_mm(self) -> tuple[float, float]:
        """Lateral range covered by the measurements. Outside it, the edge values are used."""
        return (float(self.nodes_mm.min()), float(self.nodes_mm.max()))

    def coefficients(self, x_mm: NDArray[np.floating] | float, channel: int | str) -> NDArray[np.floating]:
        """g_m(x) for m = 0..response_order, shape (response_order + 1,) + x.shape.

        For the affine model, A(x) = g_0(x) and B(x) = 1 + g_1(x).
        """
        k = _channel_index(channel)
        x = np.clip(np.asarray(x_mm, dtype=np.float64), *self.fitted_range_mm)
        ch = self.channels[k]
        if self.interpolation == "linear":
            return np.stack([np.interp(x, self.nodes_mm, ch.values[m]) for m in range(self.response_order + 1)])
        if self.interpolation == "pchip":
            assert self._pchip is not None
            return np.stack([np.asarray(f(x)) for f in self._pchip[k]])
        xr = x - self.reference_mm
        powers = np.stack([xr**j for j in range(1, ch.values.shape[1] + 1)])
        return np.tensordot(ch.values, powers, axes=(1, 0))

    def correct_values(
        self,
        values: NDArray[np.floating],
        x_mm: NDArray[np.floating] | float,
        channel: int | str,
    ) -> NDArray[np.floating]:
        """Map pixel values read at lateral position(s) x_mm to the reference position.

        ``values`` and ``x_mm`` broadcast together. Use this for ROI means, for
        example calibration ROIs that were not at the bed centre.
        """
        p = np.asarray(values, dtype=np.float64)
        g = self.coefficients(x_mm, channel)
        out = p.copy()
        for m in range(self.response_order + 1):
            out = out + g[m] * p**m
        return out

    def correction_std(
        self,
        values: NDArray[np.floating],
        x_mm: NDArray[np.floating] | float,
        channel: int | str,
    ) -> NDArray[np.floating]:
        """Standard uncertainty of the corrected pixel value from the fit, in pixel value.

        This is the uncertainty of the correction itself (from the scatter of
        the calibration measurements), not the noise of the pixel being
        corrected. It is exact for linear and polynomial interpolation and uses
        linear-interpolation weights as an approximation for PCHIP. NaN when the
        fit had no residual degrees of freedom.
        """
        k = _channel_index(channel)
        ch = self.channels[k]
        p = np.asarray(values, dtype=np.float64)
        x = np.clip(np.asarray(x_mm, dtype=np.float64), *self.fitted_range_mm)
        p, x = np.broadcast_arrays(p, x)
        if ch.cov is None:
            return np.full(p.shape, np.nan)
        w = self._weights(x)  # (n_basis,) + shape
        n_basis = ch.values.shape[1]
        # v = [w_j(x) * p^m] over (m, j), matching values.ravel().
        v = np.concatenate([w * p[None] ** m for m in range(self.response_order + 1)], axis=0)
        v = v.reshape((self.response_order + 1) * n_basis, -1)
        var = np.einsum("in,ij,jn->n", v, ch.cov, v)
        return np.sqrt(np.maximum(var, 0.0)).reshape(p.shape)

    def _weights(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Basis weights at x, shape (n_basis,) + x.shape, matching ChannelFit.values columns."""
        if self.interpolation == "polynomial":
            n = self.channels[0].values.shape[1]
            xr = x - self.reference_mm
            return np.stack([xr**j for j in range(1, n + 1)])
        nodes = self.nodes_mm
        eye = np.eye(nodes.size)
        return np.stack([np.interp(x, nodes, eye[j]) for j in range(nodes.size)])

    def apply(
        self,
        film: FilmScan,
        *,
        origin_mm: float | None = None,
        axis: int = 1,
    ) -> FilmScan:
        """Return the film with every pixel mapped to the reference position.

        Parameters:
            film: The scan to correct. Its ``dpi`` sets the pixel size, so it
                must be right (``film.dpi_assumed`` triggers a warning).
            origin_mm: Lateral position, relative to the bed centre, of the
                centre of the first pixel along ``axis``. None means the film
                was centred on the bed.
            axis: Image axis that runs across the bed (1: columns, the default).
        """
        if film.dpi_assumed:
            warnings.warn(
                "film resolution was not read from the file; lateral positions use an assumed "
                f"{film.dpi} dpi and may be wrong",
                stacklevel=2,
            )
        x = lateral_positions(film, origin_mm=origin_mm, axis=axis)
        lo, hi = self.fitted_range_mm
        x_lo, x_hi = float(x[0]), float(x[-1])
        if x_lo < lo - 0.5 * film.pixel_size_mm or x_hi > hi + 0.5 * film.pixel_size_mm:
            warnings.warn(
                f"film spans {x_lo:.1f} to {x_hi:.1f} mm but the lateral correction was "
                f"measured over {lo:.1f} to {hi:.1f} mm; edge values are used outside it",
                stacklevel=2,
            )
        shape = [1, 1]
        shape[axis] = x.size
        xb = x.reshape(shape)
        red = self.correct_values(film.red, xb, 0)
        green = self.correct_values(film.green, xb, 1)
        blue = self.correct_values(film.blue, xb, 2)
        return FilmScan(red=red, green=green, blue=blue, dpi=film.dpi, dpi_assumed=film.dpi_assumed)

    # ------------------------------------------------------------- persist
    def to_dict(self) -> dict:  # type: ignore[type-arg]
        return {
            "format": _FORMAT,
            "model": "Lewis & Chan 2015 affine pixel-value map"
            + (" + quadratic term" if self.response_order == 2 else ""),
            "interpolation": self.interpolation,
            "response_order": self.response_order,
            "reference_mm": self.reference_mm,
            "nodes_mm": self.nodes_mm.tolist(),
            "channels": {
                name: {
                    "values": ch.values.tolist(),
                    "cov": None if ch.cov is None else ch.cov.tolist(),
                    "rms_residual": ch.rms_residual,
                    "n_measurements": ch.n_measurements,
                }
                for name, ch in zip(CHANNEL_NAMES, self.channels, strict=True)
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> LateralCorrection:  # type: ignore[type-arg]
        if data.get("format") != _FORMAT:
            raise ValueError(f"not a chromadose lateral correction (format {data.get('format')!r})")
        fits = []
        for name in CHANNEL_NAMES:
            c = data["channels"][name]
            fits.append(
                ChannelFit(
                    values=np.asarray(c["values"], dtype=np.float64),
                    cov=None if c["cov"] is None else np.asarray(c["cov"], dtype=np.float64),
                    rms_residual=float(c["rms_residual"]),
                    n_measurements=int(c["n_measurements"]),
                )
            )
        return cls(
            fits,
            interpolation=data["interpolation"],
            response_order=int(data["response_order"]),
            nodes_mm=np.asarray(data["nodes_mm"], dtype=np.float64),
            reference_mm=float(data.get("reference_mm", 0.0)),
        )

    def save(self, path: str | Path) -> None:
        """Save to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> LateralCorrection:
        """Load from a JSON file written by :meth:`save`.

        Raises:
            ValueError: If the file is not valid JSON or lacks a required key.
        """
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:  # not JSON, or not even text
            raise ValueError(f"{path} is not a valid lateral correction file (not JSON): {exc}") from exc
        try:
            return cls.from_dict(data)
        except KeyError as exc:
            raise ValueError(
                f"{path} is not a valid lateral correction file: missing key {exc.args[0]!r}"
            ) from exc
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"{path} is not a valid lateral correction file: {exc}") from exc

    def summary(self) -> str:
        lo, hi = self.fitted_range_mm
        lines = [
            "Lateral response correction (Lewis & Chan 2015)",
            f"  interpolation: {self.interpolation}, response order: {self.response_order}",
            f"  measured range: {lo:.1f} to {hi:.1f} mm, reference {self.reference_mm:.1f} mm",
        ]
        for name, ch in zip(CHANNEL_NAMES, self.channels, strict=True):
            lines.append(
                f"  {name:5s}: rms residual {ch.rms_residual:.2e} over {ch.n_measurements} values"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers
def _fit_channel(
    x: NDArray[np.floating],
    pv: NDArray[np.floating],
    basis: Callable[[NDArray[np.floating]], NDArray[np.floating]],
    response_order: int,
    ref_idx: int | None,
) -> ChannelFit:
    """Joint least squares for one channel.

    Unknowns: theta (response_order + 1 blocks of basis coefficients) and one
    reference value c_f per film. Each measurement p_fj gives the equation
        sum_m sum_b theta_mb phi_b(x_j) p_fj^m - c_f = -p_fj.
    """
    film_idx, pos_idx = np.nonzero(np.isfinite(pv))
    keep_films = np.unique(film_idx)
    if keep_films.size < response_order + 1:
        raise ValueError(f"need at least {response_order + 1} films with measurements")
    p = pv[film_idx, pos_idx]
    phi = basis(x[pos_idx])  # (n_obs, n_basis)
    n_basis = phi.shape[1]
    theta_cols = [phi * (p**m)[:, None] for m in range(response_order + 1)]
    remap = {f: i for i, f in enumerate(keep_films)}
    film_cols = np.zeros((p.size, keep_films.size))
    film_cols[np.arange(p.size), [remap[f] for f in film_idx]] = -1.0
    design = np.hstack([*theta_cols, film_cols])
    n_theta = (response_order + 1) * n_basis

    # Column scaling for conditioning (positions in mm, powers of x).
    scale = np.sqrt(np.sum(design**2, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    sol, _, rank, _ = np.linalg.lstsq(design / scale, -p, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(
            "lateral correction is not determined by these measurements: need films at "
            f"{response_order + 1}+ distinct dose levels, each read at the reference and at "
            "every other position (or fewer polynomial terms)"
        )
    sol = sol / scale
    resid = design @ sol + p
    dof = p.size - design.shape[1]
    rms = float(np.sqrt(np.mean(resid**2)))

    cov: NDArray[np.floating] | None = None
    if dof > 0:
        sigma2 = float(np.sum(resid**2) / dof)
        ds = design / scale
        cov_full = np.linalg.pinv(ds.T @ ds) * sigma2 / np.outer(scale, scale)
        cov = cov_full[:n_theta, :n_theta]

    theta = sol[:n_theta].reshape(response_order + 1, n_basis)
    if ref_idx is not None:
        # Re-insert the reference node (fixed at zero) so values cover all nodes.
        theta = np.insert(theta, ref_idx, 0.0, axis=1)
        if cov is not None:
            n_nodes = n_basis + 1
            full = np.zeros(((response_order + 1) * n_nodes,) * 2)
            idx = np.array([m * n_nodes + j for m in range(response_order + 1) for j in range(n_nodes) if j != ref_idx])
            full[np.ix_(idx, idx)] = cov
            cov = full
    return ChannelFit(values=theta, cov=cov, rms_residual=rms, n_measurements=int(p.size))


def lateral_positions(film: FilmScan, *, origin_mm: float | None = None, axis: int = 1) -> NDArray[np.floating]:
    """Lateral position in mm of each pixel centre along ``axis``.

    ``origin_mm`` is the position of the first pixel's centre relative to the
    bed centre; None centres the film on the bed.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    n = film.shape[axis]
    px = film.pixel_size_mm
    if origin_mm is None:
        origin_mm = -0.5 * (n - 1) * px
    return origin_mm + np.arange(n) * px


def lateral_profile(
    film: FilmScan,
    *,
    origin_mm: float | None = None,
    axis: int = 1,
    bin_mm: float = 5.0,
    edge_mm: float = 3.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Lateral profile of a uniform strip, binned on a grid centred on the bed centre.

    Returns:
        (positions_mm, values) with values of shape (n_bins, 3). Bins are
        centred on multiples of ``bin_mm``; only bins fully inside the strip
        (after trimming ``edge_mm`` at each end) are kept.
    """
    if bin_mm <= 0:
        raise ValueError("bin_mm must be positive")
    x = lateral_positions(film, origin_mm=origin_mm, axis=axis)
    other = 1 - axis
    # Median along the scan direction resists dust and scratches.
    prof = np.stack([np.median(c, axis=other) for c in (film.red, film.green, film.blue)], axis=-1)
    half_px = 0.5 * film.pixel_size_mm
    lo, hi = x[0] - half_px + edge_mm, x[-1] + half_px - edge_mm
    centres = np.arange(np.ceil((lo + bin_mm / 2) / bin_mm), np.floor((hi - bin_mm / 2) / bin_mm) + 1) * bin_mm
    vals = []
    kept = []
    for c in centres:
        sel = np.abs(x - c) <= bin_mm / 2
        if np.any(sel):
            vals.append(prof[sel].mean(axis=0))
            kept.append(c)
    if not kept:
        raise ValueError("strip is too short for one lateral bin; reduce bin_mm or edge_mm")
    return np.asarray(kept), np.asarray(vals)


def _channel_index(channel: int | str) -> int:
    if isinstance(channel, str):
        return CHANNEL_NAMES.index(channel)
    if channel not in (0, 1, 2):
        raise ValueError("channel must be 0, 1, 2 or a channel name")
    return int(channel)


def _per_strip(origin_mm: float | Sequence[float] | None, n: int) -> list[float | None]:
    if origin_mm is None or isinstance(origin_mm, (int, float)):
        return [origin_mm] * n
    vals = list(origin_mm)
    if len(vals) != n:
        raise ValueError(f"got {len(vals)} origins for {n} strips")
    return [float(v) for v in vals]
