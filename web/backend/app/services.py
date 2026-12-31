"""Service layer: bridges HTTP payloads to the chromadose library.

Every function here is deliberately thin — it converts uploaded bytes into the
inputs chromadose expects, calls the tested library, and returns plain Python
objects. All chromadose imports are local so the module imports cheaply and a
missing optional dependency (pydicom) surfaces only when actually used.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import warnings
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Dose solvers the web app offers. Each takes the standard calibration JSON.
# Multigaussian and ANN are left out: they need their own calibration objects
# built from the full pixel distributions of the calibration films, which the
# calibration JSON does not hold.
METHODS: dict[str, dict[str, Any]] = {
    "micke": {
        "label": "Micke (multichannel)",
        "description": "Micke et al. 2011. Corrects film thickness and scanner "
        "variation common to all three channels.",
        "validated": True,
    },
    "mayer": {
        "label": "Mayer (multichannel)",
        "description": "Mayer et al. 2012. Closed-form variant of the Micke correction.",
        "validated": True,
    },
    "weighted": {
        "label": "Weighted (noise-weighted Micke)",
        "description": "Micke's model fitted by least squares with each channel "
        "weighted by its pixel noise, estimated from the film (Mendez et al. 2014).",
        "validated": True,
    },
    "smoothed": {
        "label": "Smoothed perturbation (experimental)",
        "description": "Smooths the thickness map before refitting dose, which "
        "cuts noise. Tested only in simulation: not yet validated on real film, "
        "and the right smoothing length for real EBT3 is not known.",
        "validated": False,
    },
}
CLI_METHODS = tuple(METHODS)
DEFAULT_SMOOTHING_MM = 1.0


@contextmanager
def _temp_file(data: bytes, suffix: str) -> Iterator[Path]:
    """Write bytes to a NamedTemporaryFile and yield its path, cleaning up after."""
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)  # noqa: SIM115 — path is yielded, then removed in finally
    try:
        handle.write(data)
        handle.flush()
        handle.close()
        yield Path(handle.name)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def _load_npy(data: bytes) -> NDArray[np.floating]:
    """Load a NumPy ``.npy`` payload from bytes (no pickle, arrays only).

    Raises ValueError (surfaced as a clean 422) for empty, truncated, or
    otherwise invalid payloads, rather than letting an OSError become a 500.
    """
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid .npy file: {exc}") from exc
    if not isinstance(array, np.ndarray):
        raise ValueError(  # noqa: TRY004 — a wrong file, which the routes turn into a 422
            "this is an .npz archive; save the dose map alone with np.save (.npy)"
        )
    if array.size == 0:
        raise ValueError(f"the .npy file is empty (shape {array.shape})")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"the .npy file must hold real numbers, not {array.dtype}")
    return np.asarray(array, dtype=np.float64)


def _load_lateral(data: bytes) -> Any:
    """Parse a lateral correction JSON (from ``chromadose lateral-fit``)."""
    from chromadose.calibration.lateral import LateralCorrection

    try:
        return LateralCorrection.from_dict(json.loads(data))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("lateral correction is not valid JSON") from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(f"lateral correction is missing a field: {exc}") from exc
    except AttributeError as exc:  # valid JSON, such as a list, that is not an object
        raise ValueError("not a lateral correction file from chromadose lateral-fit") from exc


def _apply_lateral(scan: Any, lateral: Any, origin_mm: float | None, axis: int) -> Any:
    if lateral is None:
        return scan
    if axis not in (0, 1):
        raise ValueError("lateral_axis must be 0 or 1")
    return lateral.apply(scan, origin_mm=origin_mm, axis=axis)


def npy_to_b64(array: NDArray[np.floating]) -> str:
    """Serialize an array to a base64-encoded ``.npy`` blob."""
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_criteria(criteria: str) -> tuple[float, float]:
    """Parse a ``"3/3"`` dose%/DTA(mm) string, raising ValueError if malformed."""
    parts = criteria.split("/")
    if len(parts) != 2:
        raise ValueError(f"criteria must be 'dose/dta', e.g. '3/3'; got {criteria!r}")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError(f"criteria values must be numbers; got {criteria!r}") from None


def _gamma(
    ref: NDArray[np.floating],
    meas: NDArray[np.floating],
    *,
    criteria: str,
    threshold: float,
    pixel_size_mm: float | None,
) -> Any:
    """Gamma analysis with the caller's criteria and the film's real pixel size.

    Shared by the SR and PDF exports so they report the same pass rate as
    /api/gamma. The pixel size is required: the library's 1 mm default is wrong
    for any real scan (0.35 mm at 72 dpi).
    """
    from chromadose.analysis.gamma import gamma_2d

    if pixel_size_mm is None:
        raise ValueError("pixel_size_mm is required when a reference is given")
    if pixel_size_mm <= 0:
        raise ValueError("pixel_size_mm must be greater than zero")
    if meas.shape != ref.shape:
        raise ValueError(f"measured {meas.shape} and reference {ref.shape} shapes differ")
    dose_crit, dta_crit = parse_criteria(criteria)
    return gamma_2d(
        ref, meas,
        dose_criteria=dose_crit,
        distance_criteria_mm=dta_crit,
        pixel_size_mm=pixel_size_mm,
        dose_threshold_pct=threshold,
    )


def build_calibration(
    films: Sequence[bytes],
    doses: Sequence[float],
    *,
    lateral: bytes | None = None,
    lateral_axis: int = 1,
) -> dict[str, Any]:
    """Build a calibration JSON from calibration film scans and known doses.

    Uses the central 50% of each film as the ROI, matching the CLI. With a
    lateral correction, each film is corrected first, assumed centred on the
    bed, as the CLI does. The library's warnings (doses in the wrong order,
    pixels that are not square) are added as ``warnings``, a list of texts;
    ``Calibration.load`` ignores that key.
    """
    from chromadose.calibration import Calibration
    from chromadose.core.image import load_tiff

    if len(films) != len(doses):
        raise ValueError(f"{len(films)} films but {len(doses)} doses")
    if len(films) < 2:
        raise ValueError("at least two calibration films are required")

    correction = _load_lateral(lateral) if lateral else None
    notes: list[str] = []
    with ExitStack() as stack, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scans = []
        for content, dose in zip(films, doses, strict=True):
            path = stack.enter_context(_temp_file(content, ".tif"))
            scans.append(_apply_lateral(load_tiff(path), correction, None, lateral_axis))
            # A note from load_tiff names the file, which here is a temporary one.
            notes += [str(w.message).replace(Path(path).name, f"The {dose:g} Gy film") for w in caught]
            caught.clear()
        pixel_values = np.zeros((len(doses), 3))
        for i, film in enumerate(scans):
            h, w = film.shape
            y0, x0, y1, x1 = h // 4, w // 4, 3 * h // 4, 3 * w // 4
            pixel_values[i, 0] = float(np.mean(film.red[y0:y1, x0:x1]))
            pixel_values[i, 1] = float(np.mean(film.green[y0:y1, x0:x1]))
            pixel_values[i, 2] = float(np.mean(film.blue[y0:y1, x0:x1]))

        cal = Calibration.from_arrays(
            doses=np.asarray(doses, dtype=np.float64),
            red_pixels=pixel_values[:, 0],
            green_pixels=pixel_values[:, 1],
            blue_pixels=pixel_values[:, 2],
        )
        out = stack.enter_context(_temp_file(b"", ".json"))
        cal.save(out)
        result: dict[str, Any] = json.loads(out.read_text())
        notes += [str(w.message) for w in caught]
    result["warnings"] = list(dict.fromkeys(notes))
    return result


def solve_dose(
    film: bytes,
    calibration: dict[str, Any],
    method: str,
    *,
    lateral: bytes | None = None,
    lateral_origin_mm: float | None = None,
    lateral_axis: int = 1,
    smoothing_mm: float | None = None,
) -> dict[str, Any]:
    """Convert a film scan to a dose map using a calibration.

    ``lateral`` is an optional lateral scanner correction JSON, applied to the
    film before solving. ``smoothing_mm`` sets the kernel of the smoothed
    method and is ignored by the others. Warnings the library raises (assumed
    dpi, film outside the lateral correction's range) are returned to the
    caller rather than lost in the server log.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    if smoothing_mm is not None and not smoothing_mm > 0:
        raise ValueError("smoothing_mm must be greater than zero")

    from chromadose.calibration import Calibration
    from chromadose.core.image import load_tiff
    from chromadose.core.utils import above_calibration_note, grey_film_note, too_dark_note
    from chromadose.methods import get_solver

    from app.preview import array_to_png_datauri

    with _temp_file(json.dumps(calibration).encode(), ".json") as cal_path, _temp_file(
        film, ".tif"
    ) as film_path:
        try:
            cal = Calibration.load(cal_path)
        except ValueError as exc:
            # The message names the file, which here is a temporary one.
            raise ValueError(str(exc).replace(str(cal_path), "The calibration")) from exc
        correction = _load_lateral(lateral) if lateral else None
        solver_cls = get_solver(method)
        if method == "smoothed":
            solver = solver_cls(smoothing_mm=smoothing_mm or DEFAULT_SMOOTHING_MM)
        else:
            solver = solver_cls()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_tiff(film_path)
            scan = _apply_lateral(loaded, correction, lateral_origin_mm, lateral_axis)
            result = solver.solve(scan, cal.result)

    # A note from load_tiff names the file, which here is a temporary one.
    notes = list(dict.fromkeys(str(w.message).replace(Path(film_path).name, "The film") for w in caught))
    if not METHODS[method]["validated"]:
        notes.insert(0, f"The {method} method is experimental and not yet validated on real film.")

    dose = np.asarray(result.dose, dtype=np.float64)
    grey_note = grey_film_note(loaded, cal.result)
    if grey_note:
        notes.append(f"{grey_note}.")
    range_note = above_calibration_note(dose, cal.result.dose_range[1])
    if range_note:
        notes.append(f"{range_note}.")
    dark_note = too_dark_note(scan, dose, cal.result)
    if dark_note:
        notes.append(f"{dark_note}.")
    return {
        "method": result.method,
        "shape": [int(dose.shape[0]), int(dose.shape[1])],
        # Scale read from the film's TIFF, for the caller to reuse in gamma/export.
        # dpi_assumed means the TIFF had no usable resolution and this is a guess.
        "pixel_size_mm": float(scan.pixel_size_mm),
        "dpi_assumed": bool(scan.dpi_assumed),
        "max_dose_gy": float(np.max(dose)),
        "mean_dose_gy": float(np.mean(dose)),
        "mean_uncertainty_gy": float(np.mean(result.uncertainty)),
        "validated": bool(METHODS[method]["validated"]),
        "lateral_corrected": correction is not None,
        "warnings": notes,
        "preview_png": array_to_png_datauri(dose, label="Dose (Gy)"),
        "dose_npy_b64": npy_to_b64(dose),
    }


def run_gamma(
    measured: bytes,
    reference: bytes,
    *,
    criteria: str,
    threshold: float,
    pixel_size_mm: float,
) -> dict[str, Any]:
    """Run 2D gamma analysis between a measured and reference dose (.npy)."""
    from chromadose.analysis.gamma import gamma_2d

    from app.preview import array_to_png_datauri

    if pixel_size_mm <= 0:
        raise ValueError("pixel_size_mm must be greater than zero")
    dose_crit, dta_crit = parse_criteria(criteria)
    meas = _load_npy(measured)
    ref = _load_npy(reference)
    if meas.shape != ref.shape:
        raise ValueError(f"measured {meas.shape} and reference {ref.shape} shapes differ")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gamma_2d(
            ref, meas,
            dose_criteria=dose_crit,
            distance_criteria_mm=dta_crit,
            pixel_size_mm=pixel_size_mm,
            dose_threshold_pct=threshold,
        )
    # Such as why no point was evaluated. The library names its own function; the page has no use for that.
    notes = [str(w.message).replace("gamma_2d", "Gamma") for w in caught if w.category is UserWarning]
    return {
        "criteria": result.criteria,
        "pass_rate": float(result.pass_rate),
        "pass_rate_pct": round(float(result.pass_rate) * 100.0, 2),
        "points_evaluated": int(result.points_evaluated),
        "points_passed": int(result.points_passed),
        "warnings": notes,
        "preview_png": array_to_png_datauri(
            result.gamma_map, label="Gamma index", cmap="RdBu_r", vmin=0.0, vmax=2.0
        ),
    }


MAX_ALIGN_DEG = 5.0


def prepare_reference(
    measured: bytes,
    dose: bytes,
    *,
    pixel_size_mm: float,
    plane: str = "",
    position_mm: float | None = None,
    align_mm: float | None = None,
) -> dict[str, Any]:
    """Put a DICOM RT Dose on the measured dose's grid, as a reference ``.npy``.

    The result goes to gamma, SR and report unchanged, so all three use one reference.
    """
    from chromadose.analysis.registration import register_auto
    from chromadose.io.dicom import extract_plane, load_dicom_dose, resample_to_film
    from pydicom.errors import InvalidDicomError

    from app.preview import array_to_png_datauri

    if not np.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError("pixel_size_mm must be greater than zero")
    if bool(plane) != (position_mm is not None):
        raise ValueError("plane and position_mm go together")
    if align_mm is not None and not (np.isfinite(align_mm) and align_mm > 0):
        raise ValueError("align_mm must be greater than zero")
    meas = _load_npy(measured)
    if meas.ndim != 2:
        raise ValueError(f"measured dose must be 2-D, got {meas.ndim}-D")

    notes: list[str] = []
    shift: dict[str, float] | None = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with _temp_file(dose, ".dcm") as path:
                rt_dose = load_dicom_dose(path)
        except InvalidDicomError as exc:
            raise ValueError(f"Invalid RT Dose upload: {exc}") from exc

        index, _ = rt_dose.max_dose_slice()
        if plane and position_mm is not None:
            rt_dose = extract_plane(rt_dose, plane, position_mm)
            index = 0
            source = f"{plane} plane at {position_mm:g} mm"
        elif rt_dose.n_slices > 1:
            source = f"slice {index + 1} of {rt_dose.n_slices}"
            if rt_dose.slice_positions_mm is not None:
                source += f" at {rt_dose.slice_positions_mm[index]:g} mm"
            notes.append(
                f"The dose is a volume; the slice with the highest dose was used ({source}). "
                "Choose the plane if the film lay in another one."
            )
        else:
            source = "single dose plane"

        reference = resample_to_film(rt_dose, meas.shape, pixel_size_mm, index)
        if align_mm is not None:
            reg = register_auto(
                meas, reference, pixel_size_mm=pixel_size_mm,
                max_shift_mm=align_mm, max_angle_deg=MAX_ALIGN_DEG,
            )
            reference = reg.registered
            shift = {
                "dx_mm": float(reg.dx_mm), "dy_mm": float(reg.dy_mm),
                "angle_deg": float(reg.angle_deg),
            }
            if (
                max(abs(reg.dx_mm), abs(reg.dy_mm)) > 0.99 * align_mm
                or abs(reg.angle_deg) > 0.99 * MAX_ALIGN_DEG
            ):
                notes.append(
                    f"The alignment stopped at its limit ({align_mm:g} mm, {MAX_ALIGN_DEG:g} "
                    "degrees), so it is probably wrong. Check the film's position and plane."
                )
    for w in caught:
        text = str(w.message)
        if not issubclass(w.category, UserWarning) or text in notes:
            continue
        # Centring is this endpoint's documented behaviour; say it once, in plain words.
        if "origin_mm" in text:
            if align_mm is None:
                notes.append("The dose and the film are assumed to have the same centre.")
            continue
        notes.append(text)

    return {
        "source": source,
        "shape": [int(n) for n in reference.shape],
        "max_dose_gy": float(np.max(reference)),
        "shift": shift,
        "warnings": notes,
        "preview_png": array_to_png_datauri(reference, label="Dose (Gy)"),
        "reference_npy_b64": npy_to_b64(reference),
    }


def plan_geometry(rtplan: bytes, *, include_setup: bool) -> list[dict[str, Any]]:
    """Read IEC 61217 beam geometry from a DICOM RT Plan."""
    return [
        {
            "beam_number": b.beam_number,
            "beam_name": b.beam_name,
            "gantry_angle": b.gantry_angle,
            "collimator_angle": b.collimator_angle,
            "couch_angle": b.couch_angle,
            "beam_energy_mv": b.beam_energy_mv,
            "beam_energy_unit": b.energy_unit,
            "ssd_mm": b.ssd_mm,
        }
        for b in _load_beams(rtplan, include_setup=include_setup)
    ]


def _load_beams(rtplan: bytes, *, include_setup: bool = False) -> Any:
    """Read the beams of an RT Plan; ValueError (HTTP 422) if it is not a DICOM file."""
    from chromadose.io.dicom import load_beam_geometry
    from pydicom.errors import InvalidDicomError

    try:
        with _temp_file(rtplan, ".dcm") as path:
            return load_beam_geometry(path, include_setup=include_setup)
    except InvalidDicomError as exc:
        raise ValueError(f"Invalid RT Plan upload: {exc}") from exc


def _select_geometry(rtplan: bytes | None, beam: str):  # type: ignore[no-untyped-def]
    """Pick a beam of an RT Plan by number or name (first beam if ``beam`` is empty).

    Raises ValueError (HTTP 422) listing the available beam names if it matches
    nothing, or if the upload is not a DICOM file.
    """
    from chromadose.io.dicom import select_beam

    if not rtplan:
        return None
    beams = _load_beams(rtplan)
    if not beams:
        raise ValueError("RT Plan has no treatment beams")
    return select_beam(beams, beam) if beam.strip() else beams[0]


def export_rtdose(
    dose: bytes,
    *,
    pixel_size_mm: float,
    patient_name: str,
    patient_id: str,
    plan_label: str,
    rtplan: bytes | None = None,
    beam: str = "",
) -> bytes:
    """Export a dose map (.npy) to a DICOM RT Dose file, returned as bytes.

    With an RT Plan the file references the plan, and with ``beam`` that one beam of it.
    """
    from chromadose.io.dicom import save_dicom_dose

    array = _load_npy(dose)
    from chromadose.io.dicom import load_rt_plan_reference
    from pydicom.errors import InvalidDicomError

    plan_class_uid: str | None = None
    plan_instance_uid: str | None = None
    if rtplan:
        try:
            with _temp_file(rtplan, ".dcm") as plan_path:
                plan_class_uid, plan_instance_uid = load_rt_plan_reference(plan_path)
        except InvalidDicomError as exc:
            raise ValueError(f"Invalid RT Plan upload: {exc}") from exc
    geometry = _select_geometry(rtplan, beam) if beam.strip() else None
    if geometry is not None and (geometry.beam_number is None or geometry.fraction_group_number is None):
        raise ValueError(
            f"The RT Plan does not list beam '{beam}' in exactly one fraction group, which RT Dose "
            "needs to name it. Choose the whole plan instead."
        )
    extra: dict[str, str] = {}
    if plan_instance_uid is not None and plan_class_uid is not None:
        extra = {
            "referenced_plan_sop_instance_uid": plan_instance_uid,
            "referenced_plan_sop_class_uid": plan_class_uid,
        }
    with _temp_file(b"", ".dcm") as out:
        save_dicom_dose(
            array, out,
            pixel_spacing_mm=(pixel_size_mm, pixel_size_mm),
            patient_name=patient_name,
            patient_id=patient_id,
            plan_label=plan_label,
            dose_summation_type="BEAM" if geometry is not None else "PLAN",
            geometry=geometry,
            **extra,
        )
        return out.read_bytes()


def export_sr(
    measured: bytes,
    reference: bytes | None,
    *,
    criteria: str,
    threshold: float,
    pixel_size_mm: float,
    method: str,
    film_type: str,
    patient_name: str,
    patient_id: str,
    plan_label: str,
    rtplan: bytes | None = None,
    beam: str = "",
) -> bytes:
    """Export a QA result to a DICOM Structured Report, returned as bytes."""
    from chromadose.io.dicom_sr import save_dicom_sr

    geometry = _select_geometry(rtplan, beam)
    meas = _load_npy(measured)
    if meas.ndim != 2:
        raise ValueError(f"measured dose must be 2-D, got {meas.ndim}-D")
    # NaN marks pixels without a dose, such as those outside the film; the CLI leaves them out too.
    doses = meas[np.isfinite(meas)]
    if doses.size == 0:
        raise ValueError("the measured dose holds no dose: every value is NaN or infinite")
    gamma_result = None
    if reference:
        gamma_result = _gamma(
            _load_npy(reference), meas,
            criteria=criteria, threshold=threshold, pixel_size_mm=pixel_size_mm,
        )

    with _temp_file(b"", ".dcm") as out:
        save_dicom_sr(
            out,
            gamma_result=gamma_result,
            max_dose_gy=float(np.max(doses)),
            mean_dose_gy=float(np.mean(doses)),
            method=method,
            film_type=film_type,
            patient_name=patient_name,
            patient_id=patient_id,
            plan_label=plan_label,
            geometry=geometry,
        )
        return out.read_bytes()


# chromadose.io.report drives matplotlib through global pyplot state
# (plt.subplots, plt.tight_layout() without a figure, plt.close). Requests run
# in worker threads (see app/preview.py for the same hazard), so concurrent
# reports could interleave on the "current figure". Serialise them.
_REPORT_LOCK = threading.Lock()


def build_report(
    measured: bytes,
    reference: bytes | None,
    *,
    title: str,
    patient_id: str,
    plan_name: str,
    criteria: str = "3/3",
    threshold: float = 10.0,
    pixel_size_mm: float | None = None,
) -> bytes:
    """Generate a PDF QA report, returned as bytes."""
    from chromadose.core.types import DoseMap
    from chromadose.io.report import generate_report

    meas = _load_npy(measured)
    ref = _load_npy(reference) if reference else None
    dose_map = DoseMap(
        dose=meas,
        uncertainty=np.zeros_like(meas),
        dose_r=meas,
        dose_g=meas,
        dose_b=meas,
    )
    gamma_result = None
    if ref is not None:
        gamma_result = _gamma(
            ref, meas, criteria=criteria, threshold=threshold, pixel_size_mm=pixel_size_mm
        )

    with _temp_file(b"", ".pdf") as out:
        with _REPORT_LOCK:
            generate_report(
                out,
                dose_map,
                gamma_result=gamma_result,
                reference_dose=ref,
                title=title,
                patient_id=patient_id,
                plan_name=plan_name,
            )
        return out.read_bytes()
