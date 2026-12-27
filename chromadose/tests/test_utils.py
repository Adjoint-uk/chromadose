import numpy as np
import pytest

from chromadose.core.types import FilmScan
from chromadose.core.utils import above_calibration_note, extract_roi_values, roi_mean, too_dark_note
from chromadose.methods import get_solver


def test_roi_including_last_pixel():
    grid = np.arange(12.).reshape(3, 4)
    assert roi_mean(grid, 2, 1, 2, 2) == 8.5


@pytest.mark.parametrize("roi", [
    (-1, 0, 1, 1), (0, -1, 1, 1), (0, 0, 0, 1), (0, 0, 1, 0),
    (0, 0, -1, 1), (0, 0, 1, -1), (3, 0, 2, 1), (0, 2, 1, 2),
])
def test_invalid_roi(roi):
    grid = np.ones((3, 4))
    with pytest.raises(ValueError) as error:
        roi_mean(grid, *roi)
    assert str(roi) in str(error.value)
    assert str(grid.shape) in str(error.value)
    with pytest.raises(ValueError, match="ROI 1") as indexed:
        extract_roi_values(grid, grid, grid, [(0, 0, 1, 1), roi])
    assert indexed.value.__cause__ is not None


def test_above_calibration_note():
    dose = np.full((100, 100), 7.0)
    assert above_calibration_note(dose, 7.0) is None
    dose[0, 0] = 7.05  # noise
    dose[0, 1] = np.nan
    assert above_calibration_note(dose, 7.0) is None
    assert above_calibration_note(np.full((2, 2), np.nan), 7.0) is None
    dose[0, 0] = 10.5
    note = above_calibration_note(dose, 7.0)
    assert note is not None and note.startswith("less than 0.1 % of the film") and "up to 10.50 Gy" in note


@pytest.mark.parametrize("method", ["micke", "mayer", "weighted", "smoothed"])
def test_too_dark_note(method, synthetic_cal_result):
    """Black pixels lie below every curve and read a low dose; that must be said."""
    cal = synthetic_cal_result
    highest = cal.dose_range[1]
    rng = np.random.default_rng(3)

    def note(doses, black=0):
        channels = [cal.params(c).pixel(doses) + rng.normal(0, 0.002, doses.shape) for c in ("red", "green", "blue")]
        for channel in channels:
            channel[:black] = 0.0
        film = FilmScan(*channels)
        return too_dark_note(film, get_solver(method)().solve(film, cal).dose, cal)

    assert note(np.full((50, 50), 2.0)) is None
    assert note(np.full((50, 50), highest)) is None  # noise at the top of the range
    text = note(np.full((50, 50), 2.0), black=25)
    assert text is not None and "of the film is far darker than film given the highest calibration dose" in text
