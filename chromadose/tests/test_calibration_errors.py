"""Clear errors for too few dose points and unreadable calibration files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from chromadose.calibration import Calibration
from chromadose.calibration.curves import fit_rational
from chromadose.calibration.lateral import LateralCorrection
from chromadose.cli import main

DOSES = [0.0, 1.0, 2.0, 4.0, 8.0]
PIXELS = [0.65, 0.5, 0.42, 0.33, 0.25]


def test_fit_rational_needs_three_points() -> None:
    with pytest.raises(ValueError, match="at least 3 dose points.*got 2"):
        fit_rational(np.array([0.0, 1.0]), np.array([0.6, 0.5]))


def test_from_arrays_with_two_points_raises_value_error() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        Calibration.from_arrays([0.0, 1.0], [0.6, 0.5], [0.6, 0.5], [0.6, 0.5])


@pytest.mark.parametrize("doses", [[0.0, 4.0, 4.0], [0.0, 0.0, 4.0, 4.0], [2.0, 2.0, 2.0]])
def test_repeated_doses_do_not_make_up_three(doses: list[float]) -> None:
    pixels = [0.65 if d == 0 else 0.33 for d in doses]
    with pytest.raises(ValueError, match="3 or more different doses"):
        Calibration.from_arrays(doses, pixels, pixels, pixels)


def test_repeats_beside_three_doses_are_fine() -> None:
    doses, pixels = [0.0, 1.0, 2.0, 2.0], [0.65, 0.5, 0.42, 0.42]
    assert np.isfinite(Calibration.from_arrays(doses, pixels, pixels, pixels).result.red.t)


def test_three_points_still_fit() -> None:
    cal = Calibration.from_arrays(DOSES[:3], PIXELS[:3], PIXELS[:3], PIXELS[:3])
    assert np.isfinite(cal.result.red.t)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("not json", "not JSON"),
        ("{}", "missing key 'doses'"),
        ('{"doses": [0, 1, 2], "pixel_values": [[1, 1, 1], [1, 1, 1], [1, 1, 1]] }', "missing key 'fit_params'"),
        ('{"doses": [0, 1, 2], "pixel_values": [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "fit_params": {"red": {}}}', "not a valid"),
    ],
)
def test_load_reports_bad_file(tmp_path: Path, content: str, match: str) -> None:
    path = tmp_path / "cal.json"
    path.write_text(content)
    with pytest.raises(ValueError, match=match) as info:
        Calibration.load(path)
    assert "cal.json" in str(info.value)


def test_save_load_round_trip(tmp_path: Path) -> None:
    cal = Calibration.from_arrays(DOSES, PIXELS, PIXELS, PIXELS)
    cal.save(tmp_path / "cal.json")
    loaded = Calibration.load(tmp_path / "cal.json")
    assert loaded.result.green.s == pytest.approx(cal.result.green.s)
    assert json.loads((tmp_path / "cal.json").read_text())["version"] == "chromadose-1.0"


def _film(path: Path) -> str:
    tifffile.imwrite(path, (np.random.default_rng(0).random((20, 20, 3)) * 60000).astype("uint16"))
    return str(path)


def test_cli_calibrate_two_films_is_one_line_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    films = [_film(tmp_path / "a.tif"), _film(tmp_path / "b.tif")]
    code = main(["calibrate", "--films", *films, "--doses", "0", "1", "-o", str(tmp_path / "c.json")])
    err = capsys.readouterr().err
    assert code == 2 and "at least 3" in err and "Traceback" not in err


@pytest.mark.parametrize("content", ["not json", "{}"])
def test_cli_solve_bad_calibration_is_one_line_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    cal = tmp_path / "cal.json"
    cal.write_text(content)
    code = main(["solve", "--film", _film(tmp_path / "f.tif"), "--cal", str(cal), "-o", str(tmp_path / "o.npy")])
    err = capsys.readouterr().err
    assert code == 2 and "not a valid calibration file" in err and "Traceback" not in err
    assert err.count("\n") == 1


def test_binary_file_as_calibration_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "film.tif"
    path.write_bytes(b"II*\x00\xc2\xff\xfe")
    with pytest.raises(ValueError, match=r"film\.tif is not a valid calibration file \(not JSON\)"):
        Calibration.load(path)
    with pytest.raises(ValueError, match=r"film\.tif is not a valid lateral correction file \(not JSON\)"):
        LateralCorrection.load(path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", '"a"'])
def test_fit_parameter_that_is_no_number_is_refused(tmp_path: Path, value: str) -> None:
    path = tmp_path / "cal.json"
    Calibration.from_arrays(DOSES, PIXELS, PIXELS, PIXELS).save(path)
    data = json.loads(path.read_text())
    data["fit_params"]["green"]["s"] = json.loads(value)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a valid calibration file"):
        Calibration.load(path)
