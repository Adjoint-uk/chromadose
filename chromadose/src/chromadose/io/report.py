"""PDF report generation for film dosimetry QA.

Generates a single-page or multi-page PDF report containing:
- Dose maps, with the difference and a profile when there is a reference
- Gamma analysis results and the pixel size they were computed with
- Dose profiles with TPS comparison
- Summary statistics

Uses matplotlib for rendering — no external PDF libraries needed.
"""

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for report generation

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from numpy.typing import NDArray

if TYPE_CHECKING:
    from chromadose.analysis.gamma import GammaResult
    from chromadose.analysis.profiles import ProfileComparison
    from chromadose.core.types import DoseMap

_FOOTER = "Research use only. Not a medical device; not for clinical decisions."


def _extent(
    shape: tuple[int, ...], pixel_size_mm: float | None
) -> tuple[float, float, float, float]:
    """Image extent with pixel centres at whole pixels, or at multiples in mm."""
    scale = pixel_size_mm or 1.0
    height, width = shape[0], shape[1]
    return (-0.5 * scale, (width - 0.5) * scale, (height - 0.5) * scale, -0.5 * scale)


def _label_axes(ax: Axes, pixel_size_mm: float | None) -> None:
    unit = "mm" if pixel_size_mm else "pixels"
    ax.set_xlabel(f"Column ({unit})", fontsize=8)
    ax.set_ylabel(f"Row ({unit})", fontsize=8)


def _save_page(pdf: PdfPages, fig: Figure) -> None:
    from chromadose import __version__

    fig.text(
        0.99, 0.005, f"chromadose {__version__}. {_FOOTER}", ha="right", fontsize=6, color="gray"
    )
    pdf.savefig(fig)  # type: ignore[no-untyped-call]
    plt.close(fig)


def generate_report(
    output_path: str | Path,
    dose_map: DoseMap,
    gamma_result: GammaResult | None = None,
    profiles: list[ProfileComparison] | None = None,
    reference_dose: NDArray[np.floating] | None = None,
    title: str = "Film Dosimetry QA Report",
    patient_id: str = "",
    plan_name: str = "",
    analyst: str = "",
    notes: str = "",
) -> Path:
    """Generate a PDF QA report.

    Parameters:
        output_path: Where to save the PDF.
        dose_map: The measured dose map.
        gamma_result: Optional gamma analysis result. Its pixel size scales
            the axes in mm; without one they are in pixels.
        profiles: Optional list of profile comparisons.
        reference_dose: Optional reference (TPS) dose for comparison.
        title: Report title.
        patient_id: Patient identifier.
        plan_name: Treatment plan name.
        analyst: Name of the analyst.
        notes: Additional notes.

    Returns:
        Path to the generated PDF.

    Raises:
        ValueError: If reference_dose or the gamma map shape differs from the
            dose map shape.
        FileNotFoundError: If the folder of output_path does not exist.
    """
    output_path = Path(output_path)

    # Validate everything before PdfPages creates the file
    if reference_dose is not None:
        ref_shape = np.shape(reference_dose)
        if ref_shape != tuple(dose_map.shape):
            raise ValueError(
                f"reference_dose shape {ref_shape} does not match "
                f"dose_map shape {tuple(dose_map.shape)}"
            )
    if gamma_result is not None:
        gamma_shape = np.shape(gamma_result.gamma_map)
        if gamma_shape != tuple(dose_map.shape):
            raise ValueError(
                f"gamma map shape {gamma_shape} does not match "
                f"dose_map shape {tuple(dose_map.shape)}"
            )
    if not output_path.parent.is_dir():
        raise FileNotFoundError(
            f"Output folder does not exist: {output_path.parent}"
        )

    pixel_size_mm = gamma_result.metadata.get("pixel_size_mm") if gamma_result else None

    with PdfPages(str(output_path)) as pdf:
        # Page 1: Dose map + summary
        _page_dose_map(
            pdf, dose_map, reference_dose, pixel_size_mm,
            title, patient_id, plan_name, analyst, notes,
        )

        # Page 2: Gamma analysis (if provided)
        if gamma_result is not None:
            _page_gamma(pdf, gamma_result, pixel_size_mm)

        # Page 3: Profiles (if provided)
        if profiles:
            _page_profiles(pdf, profiles)

    return output_path


def _page_dose_map(
    pdf: PdfPages,
    dose_map: DoseMap,
    reference_dose: NDArray[np.floating] | None,
    pixel_size_mm: float | None,
    title: str,
    patient_id: str,
    plan_name: str,
    analyst: str,
    notes: str,
) -> None:
    """First page: dose maps and header."""
    if reference_dose is None:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        axes = [ax]
    else:
        fig, grid = plt.subplots(2, 2, figsize=(11, 8.5))
        axes = list(grid.flat)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    # Header text
    header_lines = []
    if patient_id:
        header_lines.append(f"Patient: {patient_id}")
    if plan_name:
        header_lines.append(f"Plan: {plan_name}")
    if dose_map.method:
        header_lines.append(f"Method: {dose_map.method}")
    header_lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    if analyst:
        header_lines.append(f"Analyst: {analyst}")

    header_text = "  |  ".join(header_lines)
    fig.text(0.5, 0.94, header_text, ha="center", fontsize=8, color="gray")

    # Measured dose map (an all-NaN map has no maximum or mean: show "n/a")
    has_values = bool(np.any(np.isfinite(dose_map.dose)))
    vmax = float(np.nanmax(dose_map.dose)) if has_values else 1.0
    max_text = f"{vmax:.3f} Gy" if has_values else "n/a"
    mean_text = f"{float(np.nanmean(dose_map.dose)):.3f} Gy" if has_values else "n/a"
    extent = _extent(dose_map.shape, pixel_size_mm)
    im = axes[0].imshow(dose_map.dose, cmap="jet", vmin=0, vmax=vmax, extent=extent)
    axes[0].set_title("Measured Dose (Gy)")
    _label_axes(axes[0], pixel_size_mm)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Reference dose map (if available)
    if reference_dose is not None:
        im2 = axes[1].imshow(reference_dose, cmap="jet", vmin=0, vmax=vmax, extent=extent)
        axes[1].set_title("Reference Dose (Gy)")
        _label_axes(axes[1], pixel_size_mm)
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        _difference_panels(axes[2], axes[3], dose_map.dose, reference_dose, pixel_size_mm)

    # Statistics box
    stats_text = (
        f"Max dose: {max_text}\n"
        f"Mean dose: {mean_text}\n"
        f"Image size: {dose_map.shape[0]}x{dose_map.shape[1]} px"
        + (f" of {pixel_size_mm:.4g} mm" if pixel_size_mm else "")
    )
    bottom = 0.08
    if notes:
        lines = [part for line in f"Notes: {notes}".splitlines() for part in textwrap.wrap(line, 140) or [""]]
        stats_text += "\n\n" + "\n".join(lines)
        bottom = min(bottom + 0.018 * (len(lines) + 1), 0.4)

    fig.text(
        0.5, 0.02, stats_text, ha="center", fontsize=8,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout(rect=(0, bottom, 1, 0.92))
    _save_page(pdf, fig)


def _difference_panels(
    ax_map: Axes,
    ax_profile: Axes,
    film: NDArray[np.floating],
    reference: NDArray[np.floating],
    pixel_size_mm: float | None,
) -> None:
    """Film minus reference in % of the maximum reference dose, and a profile.

    The profile runs along the row through the middle of the region above half
    the maximum reference dose.
    """
    ref_max = float(np.nanmax(reference)) if np.any(np.isfinite(reference)) else 0.0
    if not ref_max > 0:
        for ax in (ax_map, ax_profile):
            ax.axis("off")
        return

    diff = (film - reference) / ref_max * 100
    im = ax_map.imshow(
        diff, cmap="RdBu_r", vmin=-10, vmax=10, extent=_extent(film.shape, pixel_size_mm)
    )
    ax_map.set_title("Film - Reference (% of maximum reference)")
    _label_axes(ax_map, pixel_size_mm)
    plt.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04, extend="both")

    scale = pixel_size_mm or 1.0
    rows = np.nonzero(np.any(reference >= 0.5 * ref_max, axis=1))[0]
    row = int(rows[len(rows) // 2])
    position = np.arange(film.shape[1]) * scale
    ax_profile.plot(position, reference[row], "b-", linewidth=1.5, label="Reference")
    ax_profile.plot(position, film[row], "r-", linewidth=0.8, label="Film")
    unit = "mm" if pixel_size_mm else "pixels"
    ax_profile.set_title(f"Profile along row at {row * scale:.4g} {unit}")
    ax_profile.set_xlabel(f"Column ({unit})", fontsize=8)
    ax_profile.set_ylabel("Dose (Gy)", fontsize=8)
    ax_profile.grid(True, alpha=0.3)
    ax_profile.legend(fontsize=8)


def _page_gamma(
    pdf: PdfPages,
    gamma_result: GammaResult,
    pixel_size_mm: float | None,
) -> None:
    """Second page: gamma analysis results."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))

    fig.suptitle(f"Gamma Analysis — {gamma_result.criteria}", fontsize=14, fontweight="bold")

    # Gamma map
    gmap = gamma_result.gamma_map
    extent = _extent(gmap.shape, pixel_size_mm)
    im = axes[0].imshow(gmap, cmap="RdYlGn_r", vmin=0, vmax=2.0, extent=extent)
    axes[0].set_title("Gamma Index Map")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Pass/fail overlay
    pass_fail = np.where(np.isnan(gmap), np.nan, np.where(gmap <= 1.0, 1.0, 0.0))
    axes[1].imshow(pass_fail, cmap="RdYlGn", vmin=0, vmax=1, extent=extent)
    axes[1].set_title("Pass (green) / Fail (red), white: not evaluated")
    for ax in axes:
        _label_axes(ax, pixel_size_mm)

    # Statistics
    pass_pct = gamma_result.pass_rate * 100
    color = "green" if pass_pct >= 95 else ("orange" if pass_pct >= 90 else "red")

    stats_text = (
        f"Pass rate: {pass_pct:.1f}%\n"
        f"Points evaluated: {gamma_result.points_evaluated}\n"
        f"Points passed: {gamma_result.points_passed}\n"
        f"Dose threshold: {gamma_result.dose_threshold_pct:.0f}%"
    )
    if pixel_size_mm:
        stats_text += f"\nPixel size: {pixel_size_mm:.4g} mm"

    fig.text(
        0.5, 0.02, stats_text, ha="center", fontsize=10, fontweight="bold",
        color=color,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout(rect=(0, 0.08, 1, 0.93))
    _save_page(pdf, fig)


def _page_profiles(
    pdf: PdfPages,
    profiles: list[ProfileComparison],
) -> None:
    """Third page: dose profiles."""
    n = len(profiles)
    fig, axes = plt.subplots(n, 1, figsize=(11, 8.5), squeeze=False)

    fig.suptitle("Dose Profiles", fontsize=14, fontweight="bold")

    for i, comp in enumerate(profiles):
        ax = axes[i, 0]
        ax.plot(
            comp.reference.position_mm, comp.reference.dose,
            "b-", linewidth=1.5, label=f"Reference ({comp.reference.label})",
        )
        ax.plot(
            comp.evaluated.position_mm, comp.evaluated.dose,
            "r--", linewidth=1.5, label=f"Film ({comp.evaluated.label})",
        )
        ax.set_xlabel("Position (mm)")
        ax.set_ylabel("Dose (Gy)")
        ax.legend(fontsize=8)
        ax.set_title(
            f"{comp.reference.label} — "
            f"Mean diff: {comp.mean_abs_diff_pct:.1f}%, "
            f"Max diff: {comp.max_abs_diff_pct:.1f}%",
            fontsize=9,
        )
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    _save_page(pdf, fig)
