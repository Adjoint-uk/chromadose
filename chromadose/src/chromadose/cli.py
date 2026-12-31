"""Command-line interface for chromadose.

Usage:
    chromadose calibrate --films cal1.tif cal2.tif --doses 0 0.5 1 2 4 7 -o cal.json
    chromadose solve --film treatment.tif --cal cal.json --method micke -o dose.npy
    chromadose gamma --measured dose.npy --reference tps_dose.npy --criteria 3/3
    chromadose report --measured dose.npy --gamma gamma.npz -o report.pdf
    chromadose batch-qa *.tif --cal cal.json --ref tps.dcm --criteria 3/3
    chromadose batch-qa *.tif --cal cal.json --ref tps.dcm --align-mm 10
    chromadose export-dicom --dose dose.npy --pixel-size 0.353 -o dose.dcm
    chromadose export-sr --measured dose.npy --reference tps.npy -o qa_sr.dcm
    chromadose plan-geometry --plan rtplan.dcm
    chromadose lateral-fit --strips s0.tif s2.tif s8.tif -o lateral.json
    chromadose solve --film f.tif --cal cal.json --lateral lateral.json --lateral-origin-mm -60

Uses argparse (stdlib) to avoid extra dependencies.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from chromadose import __version__

if TYPE_CHECKING:
    from chromadose.analysis.gamma import GammaResult
    from chromadose.analysis.registration import RegistrationResult
    from chromadose.core.types import BeamGeometry, CalibrationResult, FilmScan
    from chromadose.io.dicom import RTDose

# Methods that use the rational-function fit stored in a calibration JSON.
# batch-qa supports only these.
_CLI_METHODS = ["micke", "mayer", "weighted", "smoothed"]
# Methods with their own calibration file (its "type" field names the method);
# only `solve` supports these.
_CAL_FILE_METHODS = ["multigaussian", "ann"]


_ALIGN_HELP = (
    "Move the reference onto the film before gamma, by at most MAX mm each way and 5 degrees. "
    "This hides a real setup error of that size: read the reported shift. Default: no alignment"
)


_LOCAL_HELP = (
    "Local gamma: the dose criterion is a percentage of the reference dose at each point, "
    "not of its maximum (default: global)"
)


def _positive_mm(value: str) -> float:
    """argparse type: a finite length in mm greater than 0."""
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive number of mm")
    return number


def _percent(value: str) -> float:
    """argparse type: a percentage from 0 to 100."""
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not 0 <= number <= 100:
        raise argparse.ArgumentTypeError(f"{value!r} is not a percentage from 0 to 100")
    return number


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="chromadose",
        description="Modern multichannel radiochromic film dosimetry",
    )
    parser.add_argument(
        "--version", action="version", version=f"chromadose {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- calibrate ---
    cal_parser = subparsers.add_parser("calibrate", help="Build calibration from film scans")
    cal_parser.add_argument("--films", nargs="+", required=True, help="TIFF files for calibration")
    cal_parser.add_argument("--doses", nargs="+", type=float, required=True, help="Known doses in Gy")
    cal_parser.add_argument("-o", "--output", default="calibration.json", help="Output calibration file")
    cal_parser.add_argument("--dpi", type=float, default=None, help="Deprecated: ignored, will be removed in 1.0")
    _add_lateral_args(cal_parser)

    # --- solve ---
    solve_parser = subparsers.add_parser("solve", help="Convert scanned film to dose")
    solve_parser.add_argument("--film", required=True, help="Treatment film TIFF file")
    solve_parser.add_argument(
        "--cal", required=True,
        help="Calibration JSON file (for --method multigaussian or ann, the "
             "method's own calibration file)",
    )
    solve_parser.add_argument("--method", default="micke",
                              choices=[*_CLI_METHODS, *_CAL_FILE_METHODS],
                              help="Dose solving method")
    solve_parser.add_argument("-o", "--output", default="dose.npy", help="Output dose file (.npy)")
    solve_parser.add_argument("--plot", action="store_true", help="Show dose map plot")
    _add_lateral_args(solve_parser)

    # --- gamma ---
    gamma_parser = subparsers.add_parser("gamma", help="Gamma analysis between two dose distributions")
    gamma_parser.add_argument("--measured", required=True, help="Measured dose (.npy)")
    gamma_parser.add_argument("--reference", required=True, help="Reference dose (.npy)")
    gamma_parser.add_argument("--criteria", default="3/3", help="Dose%%/DTA(mm), e.g. '3/3'")
    gamma_parser.add_argument("--threshold", type=_percent, default=10.0, help="Dose threshold (%%)")
    gamma_parser.add_argument("--local", action="store_true", help=_LOCAL_HELP)
    gamma_parser.add_argument("--pixel-size", type=_positive_mm, default=None, help=_PIXEL_SIZE_HELP)
    gamma_parser.add_argument("--align-mm", type=_positive_mm, default=None, metavar="MAX", help=_ALIGN_HELP)
    gamma_parser.add_argument("--save-reference", metavar="FILE",
                              help="Save the reference as compared (.npy), after --align-mm, for "
                                   "report and export-sr")
    gamma_parser.add_argument("-o", "--output", help="Save gamma map (.npy)")

    # --- report ---
    report_parser = subparsers.add_parser("report", help="Generate PDF QA report")
    report_parser.add_argument("--measured", required=True, help="Measured dose (.npy)")
    report_parser.add_argument("--reference", help="Reference dose (.npy); enables the gamma page")
    report_parser.add_argument("--criteria", default="3/3", help="Dose%%/DTA(mm), e.g. '3/3'")
    report_parser.add_argument("--threshold", type=_percent, default=10.0, help="Dose threshold (%%)")
    report_parser.add_argument("--local", action="store_true", help=_LOCAL_HELP)
    report_parser.add_argument("--cal", help="Calibration JSON the dose came from: the report "
                               "then gives its dose range and says when the film reads above it")
    report_parser.add_argument("--pixel-size", type=_positive_mm, default=None, help=_PIXEL_SIZE_HELP)
    report_parser.add_argument("--method", default="micke", help="Method name for the report")
    report_parser.add_argument("--title", default="Film Dosimetry QA Report", help="Report title")
    report_parser.add_argument("--patient", default="", help="Patient ID")
    report_parser.add_argument("--plan", default="", help="Plan name")
    report_parser.add_argument("-o", "--output", default="report.pdf", help="Output PDF file")

    # --- batch-qa ---
    batch_parser = subparsers.add_parser(
        "batch-qa",
        help="Solve many films and (optionally) gamma-compare each against a reference",
    )
    batch_parser.add_argument("films", nargs="+", help="Treatment film TIFF files")
    batch_parser.add_argument("--cal", required=True, help="Calibration JSON file")
    batch_parser.add_argument("--method", default="micke", choices=_CLI_METHODS,
                              help="Dose solving method")
    batch_parser.add_argument("--ref", help="Shared reference dose (.npy or DICOM RT Dose)")
    batch_parser.add_argument("--criteria", default="3/3", help="Dose%%/DTA(mm) for gamma, e.g. '3/3'")
    batch_parser.add_argument("--threshold", type=_percent, default=10.0, help="Gamma dose threshold (%%)")
    batch_parser.add_argument("--local", action="store_true", help=_LOCAL_HELP)
    batch_parser.add_argument("--pixel-size", type=_positive_mm, default=None,
                              help="Film pixel size in mm (used for gamma and DICOM resampling). "
                                   "Default: derived from each film's TIFF resolution")
    batch_parser.add_argument("--ref-plane", choices=["axial", "coronal", "sagittal"], default=None,
                              help="Plane the film lay in, for a DICOM --ref holding a dose volume; "
                                   "needs --ref-position-mm. A film across a beam from above is "
                                   "coronal. Default: the axial slice with the highest dose")
    batch_parser.add_argument("--ref-position-mm", type=float, default=None, metavar="MM",
                              help="Patient coordinate of --ref-plane in mm: z for axial, "
                                   "y for coronal, x for sagittal")
    batch_parser.add_argument("--film-origin-mm", nargs=2, type=float, default=None,
                              metavar=("X", "Y"),
                              help="Patient-coordinate (x, y) in mm of the centre of the first "
                                   "film pixel (row 0, col 0), for a DICOM --ref. Default: film "
                                   "and dose grids centred on each other")
    batch_parser.add_argument("--align-mm", type=_positive_mm, default=None, metavar="MAX",
                              help=_ALIGN_HELP + ". Adds the shift to summary.csv and saves each "
                                                 "moved reference as FILM_reference.npy")
    batch_parser.add_argument("--outdir", default="batch_qa_out", help="Output directory")
    _add_lateral_args(batch_parser)

    # --- lateral-fit ---
    lat_parser = subparsers.add_parser(
        "lateral-fit",
        help="Fit a lateral scanner response correction from uniform strips (Lewis & Chan 2015)",
    )
    lat_parser.add_argument("--strips", nargs="+", required=True,
                            help="TIFF scans of uniformly exposed strips laid across the bed, "
                                 "one per dose level (an unexposed strip counts)")
    lat_parser.add_argument("--origin-mm", nargs="+", type=float, default=None,
                            help="Lateral position (mm from bed centre) of each strip's first pixel; "
                                 "one value for all or one per strip. Default: strips centred")
    lat_parser.add_argument("--axis", type=int, choices=[0, 1], default=1,
                            help="Image axis across the bed (1 = columns, default)")
    lat_parser.add_argument("--bin-mm", type=float, default=5.0, help="Lateral bin width (mm)")
    lat_parser.add_argument("--interpolation", choices=["linear", "pchip", "polynomial"],
                            default="linear", help="Between measured positions (default: linear, "
                                                   "as Lewis & Chan)")
    lat_parser.add_argument("--degree", type=int, default=4, help="Degree for polynomial")
    lat_parser.add_argument("-o", "--output", default="lateral.json", help="Output correction file")

    # --- export-dicom ---
    export_parser = subparsers.add_parser(
        "export-dicom", help="Export a dose map (.npy) to a DICOM RT Dose file"
    )
    export_parser.add_argument("--dose", required=True, help="Dose map (.npy), in Gy")
    export_parser.add_argument("--pixel-size", type=_positive_mm, default=None, help=_PIXEL_SIZE_HELP)
    export_parser.add_argument("--patient", default="", help="Patient name")
    export_parser.add_argument("--patient-id", default="", help="Patient ID")
    export_parser.add_argument("--plan", default="", help="RT Plan label")
    export_parser.add_argument("--rtplan", help="DICOM RT Plan that gave the dose, referenced in the file")
    export_parser.add_argument(
        "--beam", help="Number or name of the one beam of --rtplan that gave the dose (default: the whole plan)"
    )
    export_parser.add_argument("-o", "--output", default="dose.dcm", help="Output DICOM file")

    # --- export-sr ---
    sr_parser = subparsers.add_parser(
        "export-sr", help="Export a QA result to a DICOM Structured Report"
    )
    sr_parser.add_argument("--measured", required=True, help="Measured dose (.npy)")
    sr_parser.add_argument("--reference", help="Reference dose (.npy); enables gamma section")
    sr_parser.add_argument("--criteria", default="3/3", help="Dose%%/DTA(mm), e.g. '3/3'")
    sr_parser.add_argument("--threshold", type=_percent, default=10.0, help="Dose threshold (%%)")
    sr_parser.add_argument("--local", action="store_true", help=_LOCAL_HELP)
    sr_parser.add_argument("--pixel-size", type=_positive_mm, default=None, help=_PIXEL_SIZE_HELP)
    sr_parser.add_argument("--method", default="", help="Dosimetry method name")
    sr_parser.add_argument("--film-type", default="", help="Film model, e.g. EBT3")
    sr_parser.add_argument("--patient", default="", help="Patient name")
    sr_parser.add_argument("--patient-id", default="", help="Patient ID")
    sr_parser.add_argument("--plan", default="", help="RT Plan label")
    sr_parser.add_argument("--study-uid", default="", help="Study Instance UID to group with an existing study")
    sr_parser.add_argument("--series-uid", default="", help="Series Instance UID for the SR series")
    sr_parser.add_argument("--rtplan", help="DICOM RT Plan to read IEC 61217 beam geometry from")
    sr_parser.add_argument("--beam", help="Number or name of the beam of --rtplan (default: the first)")
    sr_parser.add_argument("-o", "--output", default="qa_sr.dcm", help="Output DICOM SR file")
    # --- plan-geometry ---
    geom_parser = subparsers.add_parser(
        "plan-geometry", help="List IEC 61217 beam geometry from a DICOM RT Plan"
    )
    geom_parser.add_argument("--plan", required=True, help="DICOM RT Plan file")
    geom_parser.add_argument("--include-setup", action="store_true",
                             help="Include setup beams (excluded by default)")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command in _CRITERIA_COMMANDS:
        args.dose_crit, args.dta_crit = _parse_criteria(subparsers.choices[args.command], args.criteria)

    try:
        return _dispatch(args)
    except _InputError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


class _InputError(Exception):
    """An input file can't be read or used; reported as a one-line error, exit 1."""


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    elif args.command == "solve":
        return _cmd_solve(args)
    elif args.command == "gamma":
        return _cmd_gamma(args)
    elif args.command == "report":
        return _cmd_report(args)
    elif args.command == "batch-qa":
        return _cmd_batch_qa(args)
    elif args.command == "export-dicom":
        return _cmd_export_dicom(args)
    elif args.command == "export-sr":
        return _cmd_export_sr(args)
    elif args.command == "plan-geometry":
        return _cmd_plan_geometry(args)
    elif args.command == "lateral-fit":
        return _cmd_lateral_fit(args)

    return 0


def _missing_input(*paths: str) -> bool:
    """Print a one-line error and return True for the first input path that is not an existing file."""
    for path in paths:
        if not Path(path).exists():
            print(f"Error: {path} not found", file=sys.stderr)
            return True
        if Path(path).is_dir():
            print(f"Error: {path} is a folder, not a file", file=sys.stderr)
            return True
    return False


def _warn_above_calibration(film: str, dose: NDArray[np.floating], calibration: CalibrationResult) -> None:
    """Say on stderr when part of a film is darker than the calibration covers."""
    from chromadose.core.utils import above_calibration_note

    note = above_calibration_note(dose, calibration.dose_range[1])
    if note:
        print(f"Warning: {film}: {note}", file=sys.stderr)


def _warn_too_dark(path: str, film: FilmScan, dose: NDArray[np.floating], calibration: CalibrationResult) -> None:
    """Say on stderr when part of a film is too dark for the curves and so reads a low dose."""
    from chromadose.core.utils import too_dark_note

    note = too_dark_note(film, dose, calibration)
    if note:
        print(f"Warning: {path}: {note}", file=sys.stderr)


def _warn_grey_film(path: str, film: FilmScan, calibration: CalibrationResult) -> None:
    """Say on stderr when only one of the film and the calibration is greyscale."""
    from chromadose.core.utils import grey_film_note

    note = grey_film_note(film, calibration)
    if note:
        print(f"Warning: {path}: {note}", file=sys.stderr)


def _load_film(path: str) -> FilmScan:
    """Load a film scan, naming the file if it is not a readable image."""
    from chromadose.core.image import load_tiff

    try:
        return load_tiff(path)
    except (OSError, ValueError) as exc:
        raise _InputError(f"cannot read {path}: {exc}") from exc


def _output_dir_missing(path: str | None) -> bool:
    """Print a one-line error and return True if the folder of an output path does not exist."""
    if path and not Path(path).resolve().parent.is_dir():
        print(f"Error: output folder {Path(path).resolve().parent} does not exist", file=sys.stderr)
        return True
    return False


def _load_npy(path: str) -> NDArray[np.floating] | None:
    """Load a numeric ``.npy`` dose map; print a one-line error and return None if unusable."""
    try:
        array = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        print(f"Error: {path} not found", file=sys.stderr)
        return None
    except (OSError, ValueError, EOFError) as exc:
        print(f"Error: cannot read {path} as a NumPy .npy file: {exc}", file=sys.stderr)
        return None
    if not isinstance(array, np.ndarray):
        array.close()
        print(f"Error: {path} is an .npz archive; save the dose map alone with np.save (.npy)", file=sys.stderr)
        return None
    if array.size == 0:
        print(f"Error: {path} is empty (shape {array.shape})", file=sys.stderr)
        return None
    if not (np.issubdtype(array.dtype, np.number) and not np.issubdtype(array.dtype, np.complexfloating)):
        print(f"Error: {path} must hold real numbers, got dtype {array.dtype}", file=sys.stderr)
        return None
    # A whole-number map (cGy, say) would wrap below zero when one is subtracted from another.
    return array if np.issubdtype(array.dtype, np.floating) else array.astype(np.float64)


def _save_npy(path: str, array: NDArray[np.floating]) -> str:
    """Save an array and return the file's real name: ``np.save`` adds ``.npy`` when it is missing."""
    path = path if path.endswith(".npy") else f"{path}.npy"
    np.save(path, array)
    return path


def _bad_dose_pair(
    measured_path: str,
    measured: NDArray[np.floating],
    reference_path: str,
    reference: NDArray[np.floating],
) -> bool:
    """Print a one-line error and return True unless both maps are 2-D and the same shape."""
    for path, array in ((measured_path, measured), (reference_path, reference)):
        if array.ndim != 2:
            print(f"Error: {path} must be a 2-D dose map, got shape {array.shape}", file=sys.stderr)
            return True
    if measured.shape != reference.shape:
        print(
            f"Error: shape mismatch: {measured_path} is {measured.shape} but "
            f"{reference_path} is {reference.shape}",
            file=sys.stderr,
        )
        return True
    return False


def _lateral_paths(args: argparse.Namespace) -> list[str]:
    """The --lateral correction file as a list (empty when not given), for _missing_input."""
    lateral = getattr(args, "lateral", None)
    return [lateral] if lateral else []


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Run the calibrate command."""
    from chromadose.calibration import Calibration

    if _missing_input(*args.films, *_lateral_paths(args)) or _output_dir_missing(args.output):
        return 1

    if args.dpi is not None:
        print("Warning: --dpi is ignored and will be removed in 1.0", file=sys.stderr)

    films = [_apply_lateral(_load_film(f), args) for f in args.films]
    doses = np.array(args.doses)

    if len(films) != len(doses):
        print(f"Error: {len(films)} films but {len(doses)} doses", file=sys.stderr)
        return 1

    # Extract mean pixel values from center of each film
    pixel_values = np.zeros((len(doses), 3))
    for i, film in enumerate(films):
        h, w = film.shape
        # Use central 50% as ROI
        y0, x0 = h // 4, w // 4
        y1, x1 = 3 * h // 4, 3 * w // 4
        pixel_values[i, 0] = np.mean(film.red[y0:y1, x0:x1])
        pixel_values[i, 1] = np.mean(film.green[y0:y1, x0:x1])
        pixel_values[i, 2] = np.mean(film.blue[y0:y1, x0:x1])

    try:
        cal = Calibration.from_arrays(
            doses=doses,
            red_pixels=pixel_values[:, 0],
            green_pixels=pixel_values[:, 1],
            blue_pixels=pixel_values[:, 2],
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    cal.save(args.output)
    print(f"Calibration saved to {args.output}")
    print(cal.summary())
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    """Run the solve command."""
    from chromadose.calibration import Calibration
    from chromadose.methods import get_solver, make_solver

    if _missing_input(args.film, args.cal, *_lateral_paths(args)) or _output_dir_missing(args.output):
        return 1
    if args.method in _CAL_FILE_METHODS:
        method_cal = _load_method_calibration(args.cal, args.method)
        if method_cal is None:
            return 2
        scan = _load_film(args.film)
        film = _apply_lateral(scan, args)
        solver = make_solver(args.method, method_cal)
        try:
            calibration = _support_calibration(method_cal)
            result = solver.solve(film, calibration)
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            cal = Calibration.load(args.cal)
            scan = _load_film(args.film)
            film = _apply_lateral(scan, args)
            solver = get_solver(args.method)()
            calibration = cal.result
            result = solver.solve(film, calibration)
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    print(f"Dose map saved to {_save_npy(args.output, result.dose)}")
    print(f"  Method: {result.method}")
    print(f"  Shape: {result.shape}")
    print(f"  Max dose: {np.max(result.dose):.3f} Gy")
    print(f"  Mean dose: {np.mean(result.dose):.3f} Gy")
    _warn_grey_film(args.film, scan, calibration)
    _warn_above_calibration(args.film, result.dose, calibration)
    if args.method not in _CAL_FILE_METHODS:
        _warn_too_dark(args.film, film, result.dose, calibration)

    if args.plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        plt.imshow(result.dose, cmap="jet")
        plt.colorbar(label="Dose (Gy)")
        plt.title(f"Dose Map — {result.method}")
        plt.show()

    return 0


def _load_method_calibration(path: str, method: str) -> Any:
    """Load a Multigaussian or ANN calibration, checking its type against method.

    Returns None after printing an error to stderr if the file is unreadable
    or its ``type`` does not match ``method``.
    """
    import json

    try:
        with open(path) as f:
            data = json.load(f)
        file_type = data.get("type") if isinstance(data, dict) else None
        if file_type != method:
            found = f"'{file_type}'" if file_type else "no type (a rational-function calibration?)"
            print(
                f"Error: --method {method} needs a {method} calibration file, but "
                f"'{path}' has {found}.",
                file=sys.stderr,
            )
            return None
        if method == "ann":
            from chromadose.methods.ann import ANNCalibration

            return ANNCalibration.from_dict(data)
        from chromadose.methods.multigaussian import MultigaussianCalibration

        return MultigaussianCalibration.from_dict(data)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error loading calibration '{path}': {exc}", file=sys.stderr)
        return None


def _support_calibration(method_cal: Any) -> CalibrationResult:
    """Rational-function calibration the Multigaussian and ANN solvers also take.

    They use it for the calibrated dose range and the per-channel comparison
    doses, which the CLI does not output. A Multigaussian file holds the
    calibration means, so a real fit is made from those. An ANN file holds only
    network weights, so a placeholder spanning 0 to its largest training dose
    is used: the dose range is right, the per-channel doses are not meaningful.
    """
    from chromadose.calibration import Calibration
    from chromadose.core.types import CalibrationData, CalibrationResult, FitParams

    if hasattr(method_cal, "means"):
        means = np.asarray(method_cal.means)[:, -3:]
        return Calibration.from_arrays(
            doses=method_cal.doses,
            red_pixels=means[:, 0],
            green_pixels=means[:, 1],
            blue_pixels=means[:, 2],
        ).result
    placeholder = FitParams(r=0.0, s=1.0, t=1.0)
    data = CalibrationData(
        doses=np.array([0.0, float(method_cal._dose_scale)]),
        pixel_values=np.zeros((2, 3)),
    )
    return CalibrationResult(red=placeholder, green=placeholder, blue=placeholder, cal_data=data)


def _add_lateral_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lateral", default=None,
                        help="Lateral scanner response correction JSON (from lateral-fit), "
                             "applied to every film before use")
    parser.add_argument("--lateral-origin-mm", type=float, default=None,
                        help="Lateral position (mm from bed centre) of the film's first pixel. "
                             "Default: film centred on the bed")
    parser.add_argument("--lateral-axis", type=int, choices=[0, 1], default=1,
                        help="Image axis across the scanner bed (1 = columns, default)")


def _apply_lateral(film: FilmScan, args: argparse.Namespace) -> FilmScan:
    """Apply the lateral correction named by --lateral, if any."""
    if not getattr(args, "lateral", None):
        return film
    from chromadose.calibration.lateral import LateralCorrection

    try:
        corr = LateralCorrection.load(args.lateral)
    except ValueError as exc:
        raise _InputError(str(exc)) from exc
    return corr.apply(film, origin_mm=args.lateral_origin_mm, axis=args.lateral_axis)


def _cmd_lateral_fit(args: argparse.Namespace) -> int:
    """Fit a lateral correction from strip scans."""
    from chromadose.calibration.lateral import LateralCorrection

    if _missing_input(*args.strips) or _output_dir_missing(args.output):
        return 1
    strips = [_load_film(f) for f in args.strips]
    if any(s.dpi_assumed for s in strips):
        print("Warning: a strip has no resolution in its TIFF; positions use an assumed dpi",
              file=sys.stderr)
    origin = args.origin_mm
    if origin is not None and len(origin) == 1:
        origin = origin[0]
    try:
        corr = LateralCorrection.from_strips(
            strips, origin_mm=origin, axis=args.axis, bin_mm=args.bin_mm,
            interpolation=args.interpolation, degree=args.degree,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    corr.save(args.output)
    print(f"Lateral correction saved to {args.output}")
    print(corr.summary())
    return 0


_FALLBACK_PIXEL_SIZE_MM = 1.0
_PIXEL_SIZE_HELP = (
    "Pixel size in mm (25.4 / scan DPI, e.g. 0.169 for 150 dpi). A .npy file carries no "
    "scale; if omitted, 1.0 is assumed with a warning"
)


def _pixel_size(args: argparse.Namespace) -> float:
    """Pixel size for commands that read ``.npy`` dose maps (which have no scale).

    Falls back to 1 mm for backwards compatibility, but says so: gamma converts
    the DTA from mm to pixels, so a wrong value silently changes the pass rate.
    """
    if args.pixel_size is not None:
        return float(args.pixel_size)
    print(
        f"Warning: --pixel-size not given; assuming {_FALLBACK_PIXEL_SIZE_MM} mm. "
        "Gamma distance-to-agreement and DICOM spacing depend on it; "
        "pass the film's real pixel size (25.4 / scan DPI).",
        file=sys.stderr,
    )
    return _FALLBACK_PIXEL_SIZE_MM


_CRITERIA_COMMANDS = ("gamma", "report", "batch-qa", "export-sr")


def _parse_criteria(parser: argparse.ArgumentParser, value: str) -> tuple[float, float]:
    """Parse "D/DTA" (or "D/DTA/threshold") into (dose %, DTA mm).

    The optional third field is checked but not used, with a warning: the dose
    threshold is set with --threshold. Bad input is a usage error (exit 2).
    """
    usage = f"invalid --criteria {value!r}: expected D/DTA or D/DTA/threshold with positive numbers, e.g. 3/3"
    parts = value.split("/")
    if len(parts) not in (2, 3):
        parser.error(usage)
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        parser.error(usage)
    if not all(math.isfinite(n) and n > 0 for n in numbers):
        parser.error(usage)
    if len(numbers) == 3:
        print(
            f"Warning: the third part of --criteria {value} is not used; "
            "the dose threshold is the value of --threshold (10 unless given)",
            file=sys.stderr,
        )
    return numbers[0], numbers[1]


def _align_reference(
    reference: NDArray[np.floating], dose: NDArray[np.floating], pixel_size: float, max_mm: float, label: str
) -> RegistrationResult:
    """Move the reference onto the film, and warn when the answer sits at the search limit."""
    from chromadose.analysis.registration import register_auto

    max_deg = 5.0
    reg = register_auto(dose, reference, pixel_size_mm=pixel_size, max_shift_mm=max_mm, max_angle_deg=max_deg)
    if max(abs(reg.dx_mm), abs(reg.dy_mm)) > 0.99 * max_mm or abs(reg.angle_deg) > 0.99 * max_deg:
        print(
            f"Warning: {label}: the alignment stopped at its limit ({max_mm:g} mm, {max_deg:g} degrees), "
            "so it is probably wrong. Check the film position or raise --align-mm.",
            file=sys.stderr,
        )
    return reg


def _gamma(
    args: argparse.Namespace, reference: NDArray[np.floating], measured: NDArray[np.floating], pixel_size: float
) -> GammaResult:
    """Gamma with the criteria of the command line."""
    from chromadose.analysis.gamma import gamma_2d

    try:
        return gamma_2d(
            reference, measured,
            dose_criteria=args.dose_crit,
            distance_criteria_mm=args.dta_crit,
            pixel_size_mm=pixel_size,
            dose_threshold_pct=args.threshold,
            dose_criteria_is_global=not args.local,
        )
    except ValueError as exc:
        raise _InputError(f"cannot compare {args.measured} with {args.reference}: {exc}") from exc


def _cmd_gamma(args: argparse.Namespace) -> int:
    """Run the gamma command."""
    if _output_dir_missing(args.output) or _output_dir_missing(args.save_reference):
        return 1
    measured = _load_npy(args.measured)
    reference = _load_npy(args.reference)
    if measured is None or reference is None:
        return 1
    if _bad_dose_pair(args.measured, measured, args.reference, reference):
        return 1

    pixel_size = _pixel_size(args)
    if args.align_mm is not None:
        try:
            reg = _align_reference(reference, measured, pixel_size, args.align_mm, args.measured)
        except ValueError as exc:
            print(f"Error: cannot align: {exc}", file=sys.stderr)
            return 1
        reference = reg.registered
        print(f"Reference moved by x {reg.dx_mm:+.1f} mm, y {reg.dy_mm:+.1f} mm, {reg.angle_deg:+.2f} degrees")
    if args.save_reference:
        print(f"Reference saved to {_save_npy(args.save_reference, reference)}")

    result = _gamma(args, reference, measured, pixel_size)

    print(f"Gamma Analysis: {result.criteria}")
    print(f"  Pass rate: {result.pass_rate * 100:.1f}%")
    print(f"  Points evaluated: {result.points_evaluated}")
    print(f"  Points passed: {result.points_passed}")
    if result.points_evaluated:
        capped = result.max_gamma_found >= result.metadata["max_gamma"]
        print(f"  Mean gamma: {result.mean_gamma:.2f}, maximum: {'>= ' if capped else ''}{result.max_gamma_found:.2f}")

    if args.output:
        print(f"  Gamma map saved to {_save_npy(args.output, result.gamma_map)}")

    return 0


def _calibration_note(path: str, dose: NDArray[np.floating]) -> str:
    """The dose range of a calibration, and how much of the film reads above it, for the report."""
    from chromadose.calibration import Calibration
    from chromadose.core.utils import above_calibration_note

    try:
        low, high = Calibration.load(path).result.dose_range
    except ValueError as exc:
        raise _InputError(str(exc)) from exc
    note = f"calibration {Path(path).name}, {low:g} to {high:g} Gy."
    above = above_calibration_note(dose, high)
    return f"{note} {above[0].upper()}{above[1:]}." if above else note


def _cmd_report(args: argparse.Namespace) -> int:
    """Run the report command."""
    from chromadose.core.types import DoseMap
    from chromadose.io.report import generate_report

    if _output_dir_missing(args.output):
        return 1
    measured = _load_npy(args.measured)
    if measured is None:
        return 1
    reference = None
    if args.reference:
        reference = _load_npy(args.reference)
        if reference is None or _bad_dose_pair(args.measured, measured, args.reference, reference):
            return 1
    elif measured.ndim != 2:
        print(f"Error: {args.measured} must be a 2-D dose map, got shape {measured.shape}", file=sys.stderr)
        return 1

    notes = ""
    if args.cal:
        if _missing_input(args.cal):
            return 1
        notes = _calibration_note(args.cal, measured)

    # Build a minimal DoseMap
    dm = DoseMap(
        dose=measured,
        uncertainty=np.zeros_like(measured),
        dose_r=measured,
        dose_g=measured,
        dose_b=measured,
        method=args.method,
    )

    # Run gamma if reference is available
    gamma_result = None
    if reference is not None:
        gamma_result = _gamma(args, reference, measured, _pixel_size(args))

    generate_report(
        args.output, dm,
        gamma_result=gamma_result,
        reference_dose=reference,
        title=args.title,
        patient_id=args.patient,
        plan_name=args.plan,
        notes=notes,
    )
    print(f"Report saved to {args.output}")
    return 0


def _load_reference_source(path: str) -> NDArray[np.floating] | RTDose:
    """Load the shared reference dose once for the whole batch.

    A NumPy ``.npy`` file is returned as an array (assumed to already be on the
    film grid); a DICOM RT Dose file is returned as an ``RTDose`` object, which
    is resampled to each film's grid later by :func:`_reference_for_film`.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p)

    from chromadose.io.dicom import load_dicom_dose

    return load_dicom_dose(p)


def _choose_reference_plane(rt_dose: RTDose, plane: str | None, position_mm: float | None) -> RTDose:
    """Return the plane of a dose volume the films are compared with, and say which it is."""
    from chromadose.io.dicom import extract_plane

    if plane is not None and position_mm is not None:
        chosen = extract_plane(rt_dose, plane, position_mm)
        print(f"Reference: {plane} plane at {position_mm:g} mm")
        return chosen
    if rt_dose.n_slices > 1:
        index, _ = rt_dose.max_dose_slice()
        where = f"slice {index + 1} of {rt_dose.n_slices}"
        if rt_dose.slice_positions_mm is not None:
            where += f", at {rt_dose.slice_positions_mm[index]:g} mm"
        print(
            f"Warning: the reference is a dose volume; using the slice with the highest dose ({where}). "
            "If the film lay in another plane, set --ref-plane and --ref-position-mm.",
            file=sys.stderr,
        )
    return rt_dose


def _reference_for_film(
    ref_source: NDArray[np.floating] | RTDose,
    film_shape: tuple[int, int],
    pixel_size_mm: float,
    film_origin_mm: tuple[float, float] | None = None,
) -> NDArray[np.floating]:
    """Return the reference dose on a given film's grid.

    Array references are shared as-is; DICOM references are resampled to the
    film grid using their maximum-dose slice, placed at ``film_origin_mm``
    (patient x, y in mm of the first film pixel) when given.
    """
    if isinstance(ref_source, np.ndarray):
        return ref_source

    from chromadose.io.dicom import resample_to_film

    slice_index, _ = ref_source.max_dose_slice()
    return resample_to_film(
        ref_source, film_shape, pixel_size_mm, slice_index, film_origin_mm=film_origin_mm
    )


def _cmd_batch_qa(args: argparse.Namespace) -> int:
    """Run the batch-qa command over many films with a shared calibration."""
    from chromadose.analysis.gamma import gamma_2d
    from chromadose.calibration import Calibration
    from chromadose.core.image import load_tiff
    from chromadose.methods import get_solver

    dose_crit, dta_crit = args.dose_crit, args.dta_crit

    if _missing_input(args.cal, *_lateral_paths(args)):
        return 1

    # Outputs are named after the film's file name, so two films with one name would overwrite each other.
    stems = [Path(f).stem for f in args.films]
    repeated = sorted({s for s in stems if stems.count(s) > 1})
    if repeated:
        print(
            f"Error: more than one film is called {', '.join(repeated)}; their results would overwrite "
            "each other. Rename them or run them separately.",
            file=sys.stderr,
        )
        return 2

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        cal = Calibration.load(args.cal)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    solver = get_solver(args.method)()

    if (args.ref_plane is None) != (args.ref_position_mm is None):
        print("Error: --ref-plane and --ref-position-mm go together", file=sys.stderr)
        return 2

    # Load the shared reference once — parsing a DICOM RT Dose (or even a .npy)
    # on every film would dominate the runtime of a large batch. A failure here
    # is fatal since the requested gamma analysis can't run for any film.
    ref_source: NDArray[np.floating] | RTDose | None = None
    if args.ref:
        try:
            ref_source = _load_reference_source(args.ref)
            if not isinstance(ref_source, np.ndarray):
                ref_source = _choose_reference_plane(ref_source, args.ref_plane, args.ref_position_mm)
        except Exception as exc:  # noqa: BLE001
            print(f"Error loading reference '{args.ref}': {exc}", file=sys.stderr)
            return 1
        if args.film_origin_mm is not None and isinstance(ref_source, np.ndarray):
            print("Note: --film-origin-mm is ignored for a .npy reference.", file=sys.stderr)
        if args.ref_plane is not None and isinstance(ref_source, np.ndarray):
            print("Note: --ref-plane is ignored for a .npy reference.", file=sys.stderr)

    film_origin: tuple[float, float] | None = None
    if args.film_origin_mm is not None:
        film_origin = (float(args.film_origin_mm[0]), float(args.film_origin_mm[1]))

    align = args.align_mm is not None and ref_source is not None
    shift_columns = ["dx_mm", "dy_mm", "angle_deg"] if align else []
    summary = [["film", "max_dose_Gy", "mean_dose_Gy", "gamma_pass_rate_pct", *shift_columns]]
    failures = 0

    for film_path in args.films:
        name = Path(film_path).stem
        # Wrap the whole per-film pipeline so a failure in any step (load,
        # solve, resample, gamma, save) is reported and the batch continues.
        try:
            scan = load_tiff(film_path)
            film = _apply_lateral(scan, args)
            result = solver.solve(film, cal.result)
            _warn_grey_film(film_path, scan, cal.result)
            _warn_above_calibration(film_path, result.dose, cal.result)
            _warn_too_dark(film_path, film, result.dose, cal.result)
            # Each film's own scale unless overridden; scans can differ in DPI.
            pixel_size = args.pixel_size if args.pixel_size is not None else film.pixel_size_mm
            if ref_source is not None and args.pixel_size is None and film.dpi_assumed:
                print(
                    f"Warning: {film_path} has no usable resolution in its TIFF; assuming "
                    f"{film.dpi:g} dpi ({pixel_size:.3f} mm/pixel). Pass --pixel-size to set it.",
                    file=sys.stderr,
                )

            np.save(outdir / f"{name}_dose.npy", result.dose)

            pass_rate_str = ""
            pass_rate_pct = ""
            shift: list[str] = []
            if ref_source is not None:
                reference = _reference_for_film(
                    ref_source, result.dose.shape, pixel_size, film_origin
                )
                shift_str = ""
                if align:
                    reg = _align_reference(reference, result.dose, pixel_size, args.align_mm, name)
                    reference = reg.registered
                    np.save(outdir / f"{name}_reference.npy", reference)
                    shift = [f"{reg.dx_mm:.2f}", f"{reg.dy_mm:.2f}", f"{reg.angle_deg:.2f}"]
                    shift_str = (
                        f"  (reference moved x {reg.dx_mm:+.1f} mm, y {reg.dy_mm:+.1f} mm, "
                        f"{reg.angle_deg:+.2f} degrees)"
                    )
                gamma = gamma_2d(
                    reference, result.dose,
                    dose_criteria=dose_crit,
                    distance_criteria_mm=dta_crit,
                    pixel_size_mm=pixel_size,
                    dose_threshold_pct=args.threshold,
                    dose_criteria_is_global=not args.local,
                )
                np.save(outdir / f"{name}_gamma.npy", gamma.gamma_map)
                pass_rate_pct = f"{gamma.pass_rate * 100:.1f}"
                pass_rate_str = f"  gamma {gamma.criteria}: {pass_rate_pct}% pass{shift_str}"

            print(
                f"[ OK ] {name}: max {np.max(result.dose):.3f} Gy, "
                f"mean {np.mean(result.dose):.3f} Gy{pass_rate_str}"
            )
            summary.append(
                [name, f"{np.max(result.dose):.4f}", f"{np.mean(result.dose):.4f}", pass_rate_pct, *shift]
            )
        except Exception as exc:  # noqa: BLE001 — report and continue the batch
            print(f"[FAIL] {film_path}: {exc}", file=sys.stderr)
            summary.append([name, "", "", "", *("" for _ in shift_columns)])
            failures += 1
            continue

    summary_path = outdir / "summary.csv"
    # The csv module quotes a film name that holds a comma or a quote.
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(summary)

    n_ok = len(args.films) - failures
    print(f"\nProcessed {n_ok}/{len(args.films)} films -> {outdir}/ (summary.csv)")
    return 1 if failures else 0


def _geometry_from_rtplan(path: str | None, beam: str | None = None) -> BeamGeometry | None:
    """Load a treatment beam's IEC 61217 geometry from an RT Plan, by default the first beam's."""
    if not path:
        if beam is not None:
            print("Error: --beam needs --rtplan", file=sys.stderr)
            sys.exit(1)
        return None

    from chromadose.io.dicom import load_beam_geometry, select_beam

    try:
        beams = load_beam_geometry(path)
    except Exception as exc:  # noqa: BLE001 — surface a clean CLI error, not a traceback
        print(f"Error loading RT Plan '{path}': {exc}", file=sys.stderr)
        sys.exit(1)

    if beam is not None:
        try:
            return select_beam(beams, beam)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    if not beams:
        print(f"Warning: no treatment beams in {path}; geometry not recorded", file=sys.stderr)
        return None
    if len(beams) > 1:
        label = beams[0].beam_name or "beam 1"
        print(
            f"Note: RT Plan has {len(beams)} beams; recording geometry of the first ({label})",
            file=sys.stderr,
        )
    return beams[0]


def _cmd_export_dicom(args: argparse.Namespace) -> int:
    """Run the export-dicom command."""
    from chromadose.io.dicom import (
        _RT_PLAN_SOP_CLASS_UID,
        load_rt_plan_reference,
        save_dicom_dose,
    )

    if _output_dir_missing(args.output):
        return 1
    dose = _load_npy(args.dose)
    if dose is None:
        return 1
    if dose.ndim not in (2, 3):
        print(f"Error: {args.dose} must be a 2-D or 3-D dose map, got shape {dose.shape}", file=sys.stderr)
        return 1
    if not np.all(np.isfinite(dose)):
        print(
            f"Error: {args.dose} contains NaN or infinite values, which RT Dose cannot store. "
            "Cut the film's edges off, or give those pixels a dose.",
            file=sys.stderr,
        )
        return 1
    px = _pixel_size(args)
    geometry = _geometry_from_rtplan(args.rtplan, args.beam) if args.beam is not None else None
    if geometry is not None and (geometry.beam_number is None or geometry.fraction_group_number is None):
        print(
            f"Error: {args.rtplan} does not list beam '{args.beam}' in exactly one fraction group, "
            "which RT Dose needs to name it. Leave out --beam to reference the whole plan.",
            file=sys.stderr,
        )
        return 1
    class_uid: str = _RT_PLAN_SOP_CLASS_UID
    instance_uid: str | None = None
    if args.rtplan:
        try:
            class_uid, instance_uid = load_rt_plan_reference(args.rtplan)
        except Exception as exc:  # noqa: BLE001 — surface a clean CLI error, not a traceback
            print(f"Error loading RT Plan '{args.rtplan}': {exc}", file=sys.stderr)
            sys.exit(1)
    save_dicom_dose(
        dose,
        args.output,
        pixel_spacing_mm=(px, px),
        patient_name=args.patient,
        patient_id=args.patient_id,
        plan_label=args.plan,
        dose_summation_type="BEAM" if geometry is not None else "PLAN",
        geometry=geometry,
        referenced_plan_sop_instance_uid=instance_uid,
        referenced_plan_sop_class_uid=class_uid,
    )
    print(f"RT Dose saved to {args.output}")
    print(f"  Shape: {dose.shape}")
    print(f"  Max dose: {np.max(dose):.3f} Gy")
    return 0


def _cmd_export_sr(args: argparse.Namespace) -> int:
    """Run the export-sr command."""
    from chromadose.io.dicom_sr import save_dicom_sr

    if _output_dir_missing(args.output):
        return 1
    measured = _load_npy(args.measured)
    if measured is None:
        return 1
    if measured.ndim != 2:
        print(f"Error: {args.measured} must be a 2-D dose map, got shape {measured.shape}", file=sys.stderr)
        return 1
    # NaN marks pixels without a dose, such as those outside the film.
    has_dose = np.isfinite(measured)
    if not has_dose.any():
        print(f"Error: {args.measured} holds no dose: every value is NaN or infinite", file=sys.stderr)
        return 1
    if not has_dose.all():
        print(
            f"Warning: {args.measured}: {np.count_nonzero(~has_dose)} of {measured.size} pixels are NaN or "
            "infinite; the maximum and mean dose leave them out",
            file=sys.stderr,
        )

    gamma_result = None
    if args.reference:
        reference = _load_npy(args.reference)
        if reference is None or _bad_dose_pair(args.measured, measured, args.reference, reference):
            return 1
        gamma_result = _gamma(args, reference, measured, _pixel_size(args))

    save_dicom_sr(
        args.output,
        gamma_result=gamma_result,
        max_dose_gy=float(np.max(measured[has_dose])),
        mean_dose_gy=float(np.mean(measured[has_dose])),
        method=args.method,
        film_type=args.film_type,
        patient_name=args.patient,
        patient_id=args.patient_id,
        plan_label=args.plan,
        study_instance_uid=args.study_uid,
        series_instance_uid=args.series_uid,
        geometry=_geometry_from_rtplan(args.rtplan, args.beam),
    )
    print(f"DICOM SR saved to {args.output}")
    if gamma_result is not None:
        print(f"  Gamma {gamma_result.criteria}: {gamma_result.pass_rate * 100:.1f}% pass")
    return 0


def _cmd_plan_geometry(args: argparse.Namespace) -> int:
    """Run the plan-geometry command."""
    from chromadose.io.dicom import load_beam_geometry

    if _missing_input(args.plan):
        return 1
    try:
        beams = load_beam_geometry(args.plan, include_setup=args.include_setup)
    except Exception as exc:  # noqa: BLE001 — surface a clean CLI error, not a traceback
        print(f"Error loading RT Plan '{args.plan}': {exc}", file=sys.stderr)
        return 1
    if not beams:
        print("No beams found in plan.")
        return 0

    print(f"{len(beams)} beam(s) — IEC 61217 angles in degrees:")
    print(f"  {'#':>3}  {'name':<14} {'gantry':>7} {'coll':>7} {'couch':>7}  energy")
    for b in beams:
        number = b.beam_number if b.beam_number is not None else "-"
        energy = f"{b.beam_energy_mv:g} {b.energy_unit}" if b.beam_energy_mv is not None else "-"
        print(
            f"  {number:>3}  {b.beam_name:<14} "
            f"{b.gantry_angle:>7.1f} {b.collimator_angle:>7.1f} {b.couch_angle:>7.1f}  {energy}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
