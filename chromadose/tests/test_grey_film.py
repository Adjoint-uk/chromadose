"""A greyscale film with a colour calibration, or the reverse, gives a plausible wrong dose: it must be said."""

from pathlib import Path

import numpy as np
import pytest

from chromadose.calibration import Calibration
from chromadose.cli import main
from chromadose.core.types import CalibrationData, CalibrationResult, FilmScan, FitParams
from chromadose.core.utils import grey_film_note
from tests.test_cli import _BLUE, _GREEN, _RED, _write_calibration, _write_synthetic_film

_DOSES = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0])


def _calibration(grey: bool) -> CalibrationResult:
    curves = (_RED, _RED, _RED) if grey else (_RED, _GREEN, _BLUE)
    return Calibration.from_arrays(_DOSES, *(c.pixel(_DOSES) for c in curves)).result


def _film(grey: bool) -> FilmScan:
    dose = np.full((6, 6), 3.0)
    red = _RED.pixel(dose)
    return FilmScan(red=red, green=red if grey else _GREEN.pixel(dose), blue=red if grey else _BLUE.pixel(dose))


@pytest.mark.parametrize("film_grey", [False, True])
@pytest.mark.parametrize("cal_grey", [False, True])
def test_note_only_when_one_of_them_is_grey(film_grey: bool, cal_grey: bool) -> None:
    note = grey_film_note(_film(film_grey), _calibration(cal_grey))
    if film_grey == cal_grey:
        assert note is None
    else:
        assert note is not None
        assert note.startswith("The film is a greyscale scan" if film_grey else "The film is a colour scan")


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_black_or_white_image_is_not_called_grey(value: float) -> None:
    flat = np.full((6, 6), value)
    assert grey_film_note(FilmScan(red=flat, green=flat, blue=flat), _calibration(False)) is None


def test_a_calibration_without_pixel_values_says_nothing() -> None:
    """An ANN file holds only network weights, so there is nothing to compare the film with."""
    curve = FitParams(r=0.0, s=1.0, t=1.0)
    data = CalibrationData(doses=np.array([0.0, 9.0]), pixel_values=np.zeros((2, 3)))
    unknown = CalibrationResult(red=curve, green=curve, blue=curve, cal_data=data)
    assert grey_film_note(_film(False), unknown) is None
    assert grey_film_note(_film(True), unknown) is None


@pytest.mark.parametrize("command", ["solve", "batch-qa"])
@pytest.mark.parametrize("grey", [False, True])
def test_cli_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, grey: bool) -> None:
    import tifffile

    _write_calibration(tmp_path / "cal.json")
    film = tmp_path / "film.tif"
    _write_synthetic_film(film, np.full((20, 20), 3.0))
    if grey:
        tifffile.imwrite(film, tifffile.imread(film)[..., 0], photometric="minisblack")
    argv = ["--film", str(film), "-o", str(tmp_path / "d.npy")] if command == "solve" else [
        str(film), "--outdir", str(tmp_path)]
    assert main([command, *argv, "--cal", str(tmp_path / "cal.json")]) == 0
    assert (f"Warning: {film}: The film is a greyscale scan" in capsys.readouterr().err) == grey
