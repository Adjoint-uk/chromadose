"""Which films does a new lot need? A design study on simulated lots.

Compares, on the same simulated lots and test films:

* full      the lot's own calibration: unexposed + 7 films, no knowledge of other lots
* own       the same method given only the few films of the design
* pooled    a population of past lots as the prior (empirical Bayes), updated with the few films
* rescaled  another lot's curve, rescaled per channel through the unexposed and one exposed film

and writes the tables in ``calibration_design.md``. Everything is region-of-interest means read
with one three-channel estimator, so differences come from the calibration alone.

Run:  uv run python benchmarks/calibration_design.py [--lots 3200] [--csv results.csv]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per scenario instead
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from multilot_simulator import (
    Array,
    Lots,
    Noise,
    Prior,
    Truth,
    draw_lots,
    film_image,
    fit_lot,
    fit_population,
    known_prior,
    read_dose,
    rescale,
    scan_films,
    session_gain,
    weak_prior,
)

from chromadose.calibration import Calibration
from chromadose.core.types import FilmScan
from chromadose.methods import MayerSolver, MickeSolver, MultigaussianCalibration, MultigaussianSolver, WeightedSolver

SEED = 20261224
FULL = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
TEST = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])
RANGES = {"0.5-6": TEST <= 6.0, "0.5-10": TEST <= 10.0}
CANDIDATES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
NEW_PER_POPULATION = 16  # new lots calibrated against each simulated set of past lots
ONE = (0.0, 3.0)
TWO = (0.0, 2.0, 8.0)

SCENARIOS: dict[str, Truth] = {
    "Baseline": Truth(),
    "Lot spread halved": Truth(lot_sd_t=(0.095, 0.075, 0.095), lot_sd_p0=0.01, lot_sd_s=0.025),
    "Lot spread x 1.5": Truth(lot_sd_t=(0.285, 0.225, 0.285), lot_sd_p0=0.03, lot_sd_s=0.075),
    "Channels vary together (r = 0.8)": Truth(channel_corr=0.8),
    "Film thickness error doubled": Truth(thickness_sd=0.014),
    "Channel noise doubled": Truth(channel_sd=0.004),
    "Calibration dose error 1.5 %": Truth(dose_sd=0.015),
    "Curve 1 % off the rational form": Truth(shape_sd=0.01),
    "Curve 2 % off the rational form": Truth(shape_sd=0.02),
    "New lot 3 SD from past lots": Truth(lot_shift=3.0),
}


@dataclass(frozen=True)
class Score:
    """Errors in % of dose for one method, shapes (B, n_test)."""

    error: Array  # test-film reading against true dose
    cal_error: Array  # the same with noise-free test readings: the calibration's share
    z: Array  # error / stated standard uncertainty

    def mae(self, sel: Array) -> float:
        return float(np.abs(self.error[:, sel]).mean())

    def cal_rms(self, sel: Array) -> float:
        return float(np.sqrt((self.cal_error[:, sel] ** 2).mean()))

    def bad_lots(self, sel: Array, limit: float = 2.0) -> float:
        """% of lots whose calibration error, RMS over the dose range, is above ``limit`` %."""
        return float(100 * (np.sqrt((self.cal_error[:, sel] ** 2).mean(axis=1)) > limit).mean())

    def coverage(self, sel: Array, k: float) -> float:
        return float(100 * (np.abs(self.z[:, sel]) < k).mean())


class World:
    """New lots with their test films, and past lots, for one truth."""

    def __init__(self, truth: Truth, n_lots: int, seed: int = SEED) -> None:
        self.truth, self.n = truth, n_lots
        self.noise = Noise.of(truth)
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.lots = draw_lots(truth, n_lots, rng, new=True)
        self.gain = session_gain(n_lots, truth, rng)
        self.dose = np.broadcast_to(TEST, (n_lots, len(TEST)))
        self.clean = self.lots.log_pixel(self.dose) + self.gain
        self.test = scan_films(self.lots, self.dose, truth, rng, calibration=False) + self.gain

    def films(self, design: tuple[float, ...]) -> tuple[Array, Array]:
        """Calibration readings and doses. The noise of film i does not depend on the design's doses."""
        dose = np.broadcast_to(np.array(design), (self.n, len(design)))
        rng = np.random.default_rng([self.seed, 1, len(design)])
        return scan_films(self.lots, dose, self.truth, rng) + self.gain, dose

    def past_lots(self, n_past: int) -> tuple[Array, Lots]:
        r = self.n // NEW_PER_POPULATION
        rng = np.random.default_rng([self.seed, 2, n_past])
        lots = draw_lots(self.truth, r * n_past, rng)
        dose = np.broadcast_to(np.array(FULL), (r * n_past, len(FULL)))
        y = scan_films(lots, dose, self.truth, rng) + session_gain(r * n_past, self.truth, rng)
        return y.reshape(r, n_past, len(FULL), 3), lots

    def pooled_prior(self, n_past: int) -> Prior:
        prior = fit_population(self.past_lots(n_past)[0], np.array(FULL), self.truth, self.noise)
        return Prior(
            np.repeat(prior.mean, NEW_PER_POPULATION, axis=0), np.repeat(prior.precision, NEW_PER_POPULATION, axis=0)
        )

    def _score(self, phi: Array, cov: Array | None, affine: tuple[Array, Array] | None = None) -> Score:
        dose, sd = read_dose(self.test, phi, cov, self.noise, affine)
        clean, _ = read_dose(self.clean, phi, cov, self.noise, affine)
        return Score(100 * (dose / self.dose - 1), 100 * (clean / self.dose - 1), (dose - self.dose) / sd)

    def score(self, design: tuple[float, ...], prior: Prior) -> Score:
        y, dose = self.films(design)
        return self._score(*fit_lot(y, dose, prior, self.noise))

    def full(self) -> Score:
        return self.score(FULL, weak_prior(self.truth))

    def rescaled(self, dose1: float, n_past: int = 10) -> Score:
        y_past = np.repeat(self.past_lots(n_past)[0][:, 0], NEW_PER_POPULATION, axis=0)
        full = np.broadcast_to(np.array(FULL), y_past.shape[:2])
        phi_ref, _ = fit_lot(y_past, full, weak_prior(self.truth), self.noise)
        y, dose = self.films((0.0, dose1))
        return self._score(phi_ref, None, rescale(y[:, 0], y[:, 1], phi_ref, dose[:, 1]))


Row = dict[str, object]


def excess(score: Score, full: Score, sel: Array) -> tuple[float, float]:
    """Mean absolute error above the full calibration, percentage points, with its Monte Carlo SE."""
    diff = (np.abs(score.error[:, sel]) - np.abs(full.error[:, sel])).mean(axis=1)
    groups = diff.reshape(-1, NEW_PER_POPULATION).mean(axis=1)  # lots sharing past lots are not independent
    return float(groups.mean()), float(groups.std(ddof=1) / np.sqrt(len(groups)))


def _row(table: str, scenario: str, method: str, design: tuple[float, ...], s: Score, full: Score) -> list[Row]:
    rows: list[Row] = []
    for name, sel in RANGES.items():
        exc, se = excess(s, full, sel)
        rows.append(
            {
                "table": table, "scenario": scenario, "method": method, "range": name,
                "films": " + ".join(f"{d:g}" for d in design),
                "mae": s.mae(sel), "excess": exc, "excess_se": se, "cal_rms": s.cal_rms(sel),
                "bad_lots": s.bad_lots(sel), "cov1": s.coverage(sel, 1), "cov2": s.coverage(sel, 2),
            }
        )  # fmt: skip
    return rows


def job_designs(n_lots: int, part: str) -> list[Row]:
    """One or two exposed films at every candidate dose, with 10 past lots, and more films."""
    w = World(SCENARIOS["Baseline"], n_lots)
    full, weak, pooled = w.full(), weak_prior(w.truth), w.pooled_prior(10)
    rows: list[Row] = []
    if part == "one":
        rows += _row("one", "Baseline", "full", FULL, full, full)
        rows += _row("one", "Baseline", "pooled", (0.0,), w.score((0.0,), pooled), full)
        for d in CANDIDATES:
            rows += _row("one", "Baseline", "pooled", (0.0, d), w.score((0.0, d), pooled), full)
            rows += _row("one", "Baseline", "own", (0.0, d), w.score((0.0, d), weak), full)
            rows += _row("one", "Baseline", "rescaled", (0.0, d), w.rescaled(d), full)
    elif part in ("pooled", "own"):  # every pair of doses
        prior = pooled if part == "pooled" else weak
        for pair in itertools.combinations_with_replacement(CANDIDATES, 2):
            rows += _row("two", "Baseline", part, (0.0, *pair), w.score((0.0, *pair), prior), full)
    else:
        for design in ((0.0, 1.0, 3.0, 8.0), (0.0, 1.0, 2.0, 4.0, 8.0), (0.0, 0.5, 1.5, 3.0, 5.5, 10.0), FULL):
            rows += _row("more", "Baseline", "pooled", design, w.score(design, pooled), full)
            rows += _row("more", "Baseline", "own", design, w.score(design, weak), full)
    return rows


def job_scenario(n_lots: int, name: str) -> list[Row]:
    w = World(SCENARIOS[name], n_lots)
    full, weak, pooled = w.full(), weak_prior(w.truth), w.pooled_prior(10)
    rows = _row("scenario", name, "full", FULL, full, full)
    for design in (ONE, TWO):
        rows += _row("scenario", name, "pooled", design, w.score(design, pooled), full)
        rows += _row("scenario", name, "own", design, w.score(design, weak), full)
    return rows + _row("scenario", name, "rescaled", ONE, w.rescaled(ONE[1]), full)


def job_past(n_lots: int, n_past: int) -> list[Row]:
    """How many past lots the population needs; 0 stands for a perfectly known population."""
    w = World(SCENARIOS["Baseline"], n_lots)
    full = w.full()
    prior = w.pooled_prior(n_past) if n_past else known_prior(w.truth)
    label = str(n_past) if n_past else "known"
    return [r for d in (ONE, TWO) for r in _row("past", label, "pooled", d, w.score(d, prior), full)]


def job_library(n_lots: int) -> list[Row]:
    """The solvers chromadose ships, fully calibrated on images of the same films (mean of each patch)."""
    side, n_lots = 40, min(n_lots, 160)
    w = World(SCENARIOS["Baseline"], n_lots)
    y, _ = w.films(FULL)
    rng = np.random.default_rng([SEED, 3])
    doses = np.array(FULL)
    names = ("Micke", "Mayer", "Weighted", "Multigaussian")
    errors: dict[str, list[Array]] = {name: [] for name in names}

    def patches(film: FilmScan) -> Array:
        return film.rgb.reshape(-1, side * side, 3)

    for i in range(n_lots):
        samples = patches(film_image(y[i], rng, side))
        cal = Calibration.from_arrays(doses, *samples.mean(axis=1).T).result
        film = film_image(w.test[i], rng, side)
        solvers = (MickeSolver(), MayerSolver(), WeightedSolver(), MultigaussianSolver(
            MultigaussianCalibration(doses, samples)))  # fmt: skip
        for name, solver in zip(names, solvers, strict=True):
            dose = solver.solve(film, cal).dose.reshape(len(TEST), -1).mean(axis=1)
            errors[name].append(100 * (dose / TEST - 1))
    full = w.full()
    rows: list[Row] = []
    for name in (*names, "This study's estimator"):
        err = np.array(errors[name]) if name in errors else full.error
        for rng_name, sel in RANGES.items():
            rows.append({"table": "library", "scenario": "Baseline", "method": name, "range": rng_name,
                         "films": "full", "mae": float(np.abs(err[:, sel]).mean())})  # fmt: skip
    return rows


def run(n_lots: int, workers: int) -> list[Row]:
    if n_lots % NEW_PER_POPULATION:
        raise SystemExit(f"--lots must be a multiple of {NEW_PER_POPULATION}")
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(job_designs, n_lots, part) for part in ("pooled", "own", "one", "more")]
        jobs += [pool.submit(job_scenario, n_lots, name) for name in SCENARIOS]
        jobs += [pool.submit(job_past, n_lots, n) for n in (20, 10, 6, 5, 4, 0)]
        jobs += [pool.submit(job_library, n_lots)]
        return [row for job in jobs for row in job.result()]


def show(rows: list[Row], dose_range: str) -> None:
    columns = ("mae", "excess", "excess_se", "cal_rms", "bad_lots", "cov1", "cov2")
    for table in ("one", "two", "more", "scenario", "past", "library"):
        chosen = [r for r in rows if r["table"] == table and r["range"] == dose_range]
        if table == "two":  # best ten of each method
            chosen = [r for m in ("pooled", "own") for r in sorted(
                (r for r in chosen if r["method"] == m), key=lambda r: r["mae"])[:10]]  # type: ignore[arg-type,return-value]  # fmt: skip
        print(f"\n### {table}, test doses {dose_range} Gy\n")
        print("| Scenario | Method | Films, Gy | " + " | ".join(columns) + " |")
        print("|---" * (3 + len(columns)) + "|")
        for r in chosen:
            cells = [f"{r[c]:.2f}" if c in r else "" for c in columns]
            print(f"| {r['scenario']} | {r['method']} | {r['films']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--lots", type=int, default=3200, help="new lots per scenario")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--csv", help="also write every row here")
    args = parser.parse_args()
    results = run(args.lots, args.workers)
    for dose_range in RANGES:
        show(results, dose_range)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(max(results, key=len)))
            writer.writeheader()
            writer.writerows(results)
