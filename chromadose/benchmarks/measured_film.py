"""Check every dose solver on one real scanned film, and compare it with its treatment plan.

Run from the ``chromadose/`` folder (about four minutes on four cores)::

    uv run python benchmarks/measured_film.py

Data: the FilmQA sample set in ``../imrt_qa_from_Ashland`` (films scanned at 72 dpi, 16 bit, in 2012).

* The calibration film has strips at 0, 0.692, 1.383 and 3.688 Gy.
* The dose film carries its own strips at 0 and 3.13 Gy. The 3.13 Gy strip is not used in the
  calibration, so it is an independent check.
* The same film has a rotational treatment, with the planned dose as an image. The scale comes from the
  text in that file, "0 - 2.48 Gy".

Results and what they do not show: ``benchmarks/measured_film.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates, uniform_filter

import chromadose as cd
from chromadose.analysis import gamma_2d, register_auto
from chromadose.core.image import load_tiff
from chromadose.core.types import FilmScan
from chromadose.methods import make_solver
from chromadose.methods.ann import ANNCalibration
from chromadose.methods.multigaussian import MultigaussianCalibration

DATA = Path(__file__).resolve().parents[2] / "imrt_qa_from_Ashland"
METHODS = ("micke", "mayer", "weighted", "smoothed", "multigaussian", "ann")

# Strip centres as (rows, columns), clear of the penumbra, the strip edges and the handwriting.
CAL_ROWS = {0.0: slice(380, 465), 0.692: slice(260, 345), 1.383: slice(140, 225), 3.688: slice(20, 105)}
CAL_COLS = slice(200, 420)
CHECK_DOSE = 3.13
CHECK_ROWS, CHECK_COLS = slice(145, 230), slice(160, 380)
ZERO_ROWS, ZERO_COLS = slice(25, 105), slice(150, 390)
# The treatment, starting below the handwriting at the top of the film.
FIELD_ROWS, FIELD_COLS = slice(296, 962), slice(16, 586)
PLAN_MAX_GY = 2.48


def crop(film: FilmScan, rows: slice, cols: slice) -> FilmScan:
    return FilmScan(film.red[rows, cols], film.green[rows, cols], film.blue[rows, cols], dpi=film.dpi)


def calibrate(film: FilmScan, cols: slice = CAL_COLS) -> tuple[cd.Calibration, dict[str, object]]:
    """Fit the channel curves and the two calibrations that need pixel samples."""
    doses = np.array(sorted(CAL_ROWS))
    samples = np.array([film.rgb[CAL_ROWS[d], cols].reshape(-1, 3) for d in doses])
    curves = cd.Calibration.from_arrays(doses, *samples.mean(axis=1).T)
    pick = np.random.default_rng(0).choice(samples.shape[1], 500, replace=False)
    ann = ANNCalibration().fit(samples[:, pick].reshape(-1, 3), np.repeat(doses, 500))
    return curves, {"multigaussian": MultigaussianCalibration(doses, samples), "ann": ann}


def to_plan_grid(dose: NDArray[np.floating], pixel_mm: float, n: int) -> tuple[NDArray, NDArray]:
    """Average to 1 mm pixels and centre on the n x n plan grid. Returns the dose and where film exists."""
    h, w = (int(s * pixel_mm) - 1 for s in dose.shape)
    yy, xx = np.mgrid[0:h, 0:w]
    small = map_coordinates(
        uniform_filter(dose, 3), [(yy + 0.5) / pixel_mm - 0.5, (xx + 0.5) / pixel_mm - 0.5], order=1, mode="nearest"
    )
    out, on_film = np.zeros((n, n)), np.zeros((n, n), dtype=bool)
    y0, x0 = (n - h) // 2, (n - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = small
    on_film[y0 : y0 + h, x0 : x0 + w] = True
    return out, on_film


def main() -> None:
    cal_film = load_tiff(DATA / "Calibration film 0__69_2__138_3__368_8.tif")
    dose_film = load_tiff(DATA / "Dose film 0__313_0.tif")
    curves, extra = calibrate(cal_film)
    solvers = {m: make_solver(m, extra.get(m)) for m in METHODS}

    print(f"1. Strip given {CHECK_DOSE} Gy, not used in the calibration")
    print(f"{'method':14s} {'mean Gy':>8s} {'error %':>8s} {'pixel SD Gy':>12s} {'stated u Gy':>12s} "
          f"{'within 1u':>10s} {'unexposed strip Gy':>19s}")
    strip, blank = crop(dose_film, CHECK_ROWS, CHECK_COLS), crop(dose_film, ZERO_ROWS, ZERO_COLS)
    for name, solver in solvers.items():
        r = solver.solve(strip, curves.result)
        zero = solver.solve(blank, curves.result).dose.mean()
        inside = np.mean(np.abs(r.dose - CHECK_DOSE) <= r.uncertainty)
        print(f"{name:14s} {r.dose.mean():8.3f} {100 * (r.dose.mean() / CHECK_DOSE - 1):+8.2f} {r.dose.std():12.3f} "
              f"{np.median(r.uncertainty):12.3f} {inside:10.0%} {zero:19.4f}")

    print("\n   Pixels within the stated uncertainty of the strip's own mean (68 % expected)")
    exposed = [d for d in sorted(CAL_ROWS) if d > 0]
    print(f"   {'':14s} " + " ".join(f"{d:>9.3f}" for d in exposed) + f" {CHECK_DOSE:>9.2f} (check)")
    for name, solver in solvers.items():
        maps = [solver.solve(crop(cal_film, CAL_ROWS[d], CAL_COLS), curves.result) for d in exposed]
        maps.append(solver.solve(strip, curves.result))
        covered = [np.mean(np.abs(r.dose - r.dose.mean()) <= r.uncertainty) for r in maps]
        print(f"   {name:14s} " + " ".join(f"{c:>9.0%}" for c in covered))

    print("\n   Error % when the calibration and check areas are each cut to a third of the strip (9 combinations)")
    thirds = [slice(a, a + 73) for a in (0, 73, 147)]
    errors: dict[str, list[float]] = {m: [] for m in METHODS}
    for t in thirds:
        c, e = calibrate(cal_film, slice(CAL_COLS.start + t.start, CAL_COLS.start + t.stop))
        for m in METHODS:
            dose = make_solver(m, e.get(m)).solve(strip, c.result).dose
            errors[m] += [100 * (dose[:, u].mean() / CHECK_DOSE - 1) for u in thirds]
    for m, v in errors.items():
        print(f"   {m:14s} {min(v):+.2f} to {max(v):+.2f}")

    plan = tifffile.imread(DATA / "CCW_CW_plan.tif")[..., 0] / 65535 * PLAN_MAX_GY
    field = crop(dose_film, FIELD_ROWS, FIELD_COLS)
    print("\n2. Treatment film against the plan, absolute dose, global gamma, points above 10 % of the maximum")
    print(f"{'method':14s} {'dx mm':>6s} {'dy mm':>6s} {'deg':>5s} {'high dose %':>12s} {'3%/3mm':>7s} {'3%/2mm':>7s} "
          f"{'2%/2mm':>7s} {'3%/3mm unregistered':>20s}")
    for name, solver in solvers.items():
        dose, on_film = to_plan_grid(solver.solve(field, curves.result).dose, dose_film.pixel_size_mm, len(plan))
        # The plan covers more than the film, so it is the plan that is moved.
        reg = register_auto(dose, plan, max_shift_mm=25.0)
        moved = np.where(on_film, reg.registered, np.nan)
        high = on_film & (reg.registered > 0.8 * PLAN_MAX_GY)
        diff = 100 * (dose[high].mean() / reg.registered[high].mean() - 1)
        rates = [100 * gamma_2d(moved, dose, p, mm).pass_rate for p, mm in ((3, 3), (3, 2), (2, 2))]
        unregistered = 100 * gamma_2d(np.where(on_film, plan, np.nan), dose, 3, 3).pass_rate
        print(f"{name:14s} {reg.dx_mm:6.1f} {reg.dy_mm:6.1f} {reg.angle_deg:5.2f} {diff:+12.1f} "
              f"{rates[0]:7.1f} {rates[1]:7.1f} {rates[2]:7.1f} {unregistered:20.1f}")


if __name__ == "__main__":
    main()
