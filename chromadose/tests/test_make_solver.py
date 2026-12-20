"""Tests for the make_solver factory."""

import numpy as np
import pytest

from chromadose.calibration import Calibration
from chromadose.core.types import FilmScan
from chromadose.methods import (
    ANNCalibration,
    ANNSolver,
    MayerSolver,
    MickeSolver,
    MultigaussianSolver,
    SmoothedPerturbationSolver,
    WeightedSolver,
    get_solver,
    make_solver,
)

from .conftest import CALIBRATION_DOSES, KNOWN_BLUE, KNOWN_GREEN, KNOWN_RED
from .test_ann import _make_training_data
from .test_multigaussian import _make_mg_calibration


def _cal() -> Calibration:
    return Calibration.from_arrays(
        doses=CALIBRATION_DOSES,
        red_pixels=KNOWN_RED.pixel(CALIBRATION_DOSES),
        green_pixels=KNOWN_GREEN.pixel(CALIBRATION_DOSES),
        blue_pixels=KNOWN_BLUE.pixel(CALIBRATION_DOSES),
    )


def _film() -> FilmScan:
    grid = np.full((4, 4), 2.0)
    return FilmScan(red=KNOWN_RED.pixel(grid), green=KNOWN_GREEN.pixel(grid), blue=KNOWN_BLUE.pixel(grid))


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("micke", MickeSolver),
        ("mayer", MayerSolver),
        ("weighted", WeightedSolver),
        ("smoothed", SmoothedPerturbationSolver),
    ],
)
def test_rational_methods(name: str, cls: type) -> None:
    solver = make_solver(name)
    assert isinstance(solver, cls)
    assert isinstance(make_solver(name.upper()), cls)
    assert get_solver(name) is cls


def test_ann_matches_direct_construction() -> None:
    pixels, doses = _make_training_data(n_per_dose=30)
    ann_cal = ANNCalibration(n_hidden=16, n_ensemble=2, max_iter=50)
    ann_cal.fit(pixels, doses)
    cal, film = _cal(), _film()
    made = make_solver("ann", ann_cal)
    assert isinstance(made, ANNSolver)
    np.testing.assert_array_equal(made.solve(film, cal.result).dose, ANNSolver(ann_cal).solve(film, cal.result).dose)


def test_multigaussian_matches_direct_construction() -> None:
    mg_cal = _make_mg_calibration(n_samples=100)
    cal, film = _cal(), _film()
    made = make_solver("multigaussian", mg_cal)
    assert isinstance(made, MultigaussianSolver)
    np.testing.assert_array_equal(
        made.solve(film, cal.result).dose,
        MultigaussianSolver(mg_cal).solve(film, cal.result).dose,
    )


def test_missing_calibration_raises() -> None:
    with pytest.raises(TypeError, match="ANNCalibration"):
        make_solver("ann")
    with pytest.raises(TypeError, match="MultigaussianCalibration"):
        make_solver("multigaussian")


def test_wrong_calibration_raises() -> None:
    mg_cal = _make_mg_calibration(n_samples=50)
    with pytest.raises(TypeError, match="ANNCalibration"):
        make_solver("ann", mg_cal)
    with pytest.raises(TypeError, match="MultigaussianCalibration"):
        make_solver("multigaussian", ANNCalibration())


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        make_solver("nope")
