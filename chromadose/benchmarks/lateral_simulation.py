"""Simulation study: lateral scanner response correction with every solver.

No measured multichannel lateral data are available to the project yet, so
this checks the correction against a simulated scanner. The simulated lateral
artefact is deliberately *not* the model being fitted: it is a dose- and
channel-dependent change of optical density, quadratic in lateral position
with a small asymmetric term,

    OD_x = OD_c + (alpha_k + beta_k * OD_c) * u^2 + gamma_k * OD_c * u,   u = x / 100 mm,

which is non-affine in pixel value. Magnitudes are set so that, uncorrected,
the per-channel dose error 90-100 mm off centre is of the order reported for
Epson scanners and EBT3/EBT4 film (Lewis and Chan 2015; van Battum et al. 2016;
Guo and Wang 2026): a few percent in red, larger in green, tens of percent in
blue.

Protocol simulated:
  * commissioning: four uniform pieces (0, 2, 5, 10 Gy) read at seven lateral
    positions from -90 to +90 mm (Lewis and Chan's moved-pieces design), ROI
    means with noise;
  * calibration at the bed centre (7 doses, 0-10 Gy), with pixel noise and a
    channel-common thickness perturbation;
  * test patches at 0.5-8 Gy at lateral positions -100..+100 mm (the outer
    10 mm lie beyond the commissioned range).

Run:  python benchmarks/lateral_simulation.py
"""

from __future__ import annotations

import numpy as np

from chromadose.calibration import Calibration
from chromadose.calibration.lateral import LateralCorrection
from chromadose.core.types import FilmScan, FitParams
from chromadose.methods import MayerSolver, MickeSolver, MultigaussianCalibration, MultigaussianSolver

RNG = np.random.default_rng(20261211)

# Centre response: rational fits to a measured calibration, 0 to 9 Gy (same as the test suite).
CENTRE = (
    FitParams(r=1.935, s=0.0367, t=2.956),
    FitParams(r=3.845, s=0.0071, t=5.963),
    FitParams(r=3.998, s=0.0703, t=10.636),
)
ALPHA = np.array([0.002, 0.004, 0.008])  # OD offset at 100 mm, unexposed
BETA = np.array([0.020, 0.045, 0.090])  # relative OD change at 100 mm
GAMMA = np.array([0.003, 0.006, 0.010])  # asymmetry

PIXEL_NOISE = 0.004  # per-pixel, per-channel (independent)
THICKNESS_SD = 0.01  # channel-common multiplicative perturbation per pixel
ROI_NOISE = 2e-4  # noise of a commissioning ROI mean


def scanner(p_centre: np.ndarray, x_mm: np.ndarray | float, k: int) -> np.ndarray:
    """Pixel value read at lateral position x for a film that reads p_centre at the centre."""
    u = np.asarray(x_mm, dtype=np.float64) / 100.0
    od = -np.log10(p_centre)
    od_x = od + (ALPHA[k] + BETA[k] * od) * u**2 + GAMMA[k] * od * u
    return 10.0 ** (-od_x)


def film_pixels(dose: float, x_mm: np.ndarray, n: int, lateral: bool = True) -> np.ndarray:
    """(n, len(x), 3) noisy pixel values of a uniform dose read at positions x.

    ``lateral=False`` gives an ideal scanner with no lateral artefact.
    """
    thick = 1.0 + THICKNESS_SD * RNG.standard_normal((n, x_mm.size, 1))
    out = np.empty((n, x_mm.size, 3))
    for k, fp in enumerate(CENTRE):
        pc = float(fp.pixel(np.array(dose)))
        out[:, :, k] = scanner(np.full(x_mm.size, pc), x_mm if lateral else 0.0 * x_mm, k)
    out = out * thick + PIXEL_NOISE * RNG.standard_normal(out.shape)
    return out


def commission(interpolation: str, response_order: int = 1) -> LateralCorrection:
    x = np.arange(-90.0, 91.0, 30.0)
    doses = [0.0, 2.0, 5.0, 10.0]
    pv = np.empty((len(doses), x.size, 3))
    for i, d in enumerate(doses):
        for k, fp in enumerate(CENTRE):
            pc = float(fp.pixel(np.array(d)))
            pv[i, :, k] = scanner(np.full(x.size, pc), x, k)
    pv += ROI_NOISE * RNG.standard_normal(pv.shape)
    return LateralCorrection.fit(x, pv, interpolation=interpolation, response_order=response_order)  # type: ignore[arg-type]


def calibrate() -> tuple[Calibration, MultigaussianCalibration]:
    doses = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0])
    samples = np.stack([film_pixels(d, np.zeros(1), 400)[:, 0, :] for d in doses])
    means = samples.mean(axis=1)
    cal = Calibration.from_arrays(doses, means[:, 0], means[:, 1], means[:, 2])
    return cal, MultigaussianCalibration(doses, samples)


def main(label: str = "with noise") -> None:
    cal, mg_cal = calibrate()
    corrections = {
        "ideal scanner": None,
        "none": None,
        "Lewis (linear)": commission("linear"),
        "PCHIP": commission("pchip"),
        "polynomial": commission("polynomial"),
    }
    solvers = {
        "red only": None,
        "Micke": MickeSolver(),
        "Mayer": MayerSolver(),
        "Multigaussian": MultigaussianSolver(mg_cal, n_grid=120),
    }
    test_doses = [0.5, 1.0, 2.0, 4.0, 8.0]
    x = np.arange(-100.0, 101.0, 10.0)
    n_rows = 60
    inside = np.abs(x) <= 90

    # One film per dose: rows are repeat pixels, columns are lateral positions.
    films = {}
    ideal = {}
    for d in test_doses:
        px = film_pixels(d, x, n_rows)
        films[d] = FilmScan(red=px[:, :, 0], green=px[:, :, 1], blue=px[:, :, 2], dpi=25.4 / 10.0)
        px = film_pixels(d, x, n_rows, lateral=False)
        ideal[d] = FilmScan(red=px[:, :, 0], green=px[:, :, 1], blue=px[:, :, 2], dpi=25.4 / 10.0)

    # errors[solver][correction] -> (n_doses, n_positions) percent errors of the patch means.
    errors: dict[str, dict[str, np.ndarray]] = {s: {} for s in solvers}
    for sname, solver in solvers.items():
        for cname, corr in corrections.items():
            rows = []
            for d in test_doses:
                film = ideal[d] if cname == "ideal scanner" else films[d]
                if corr is not None:
                    film = corr.apply(film, origin_mm=float(x[0]))
                if solver is None:
                    dose = cal.result.red.dose(film.red)
                else:
                    dose = solver.solve(film, cal.result).dose
                rows.append(100.0 * (dose.mean(axis=0) - d) / d)
            errors[sname][cname] = np.array(rows)

    print(f"Doses {test_doses} Gy; {label}.")
    print("Cell: mean |dose error| % over doses and positions |x| <= 90 mm / worst of those.")
    print("'ideal scanner' has no lateral artefact: the floor set by noise and the solver itself.")
    print("last column: worst |error| % at 100 mm, outside the commissioned range, with the Lewis fit.\n")
    header = f"| {'solver':13s} |" + "".join(f" {name:>14s} |" for name in corrections) + " 100 mm |"
    print(header)
    print("|" + "---|" * (len(corrections) + 2))
    for sname in solvers:
        row = f"| {sname:13s} |"
        for cname in corrections:
            e = np.abs(errors[sname][cname][:, inside])
            row += f" {e.mean():6.2f} / {e.max():5.1f} |"
        outside = np.abs(errors[sname]["Lewis (linear)"][:, ~inside]).max()
        row += f" {outside:6.1f} |"
        print(row)
    print()

    lc = corrections["Lewis (linear)"]
    assert lc is not None
    print(lc.summary())


if __name__ == "__main__":
    import sys

    if "--noise-free" in sys.argv:
        # Isolates the systematic error of the correction from film and scanner noise.
        PIXEL_NOISE, THICKNESS_SD, ROI_NOISE = 1e-6, 0.0, 0.0
        main("noise-free (systematic error of the correction only)")
    else:
        main("pixel noise 0.4%, 1% channel-common thickness variation, commissioning ROI noise 2e-4")
