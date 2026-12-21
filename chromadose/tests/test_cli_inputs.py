"""CLI: bad .npy inputs and missing output folders give one-line errors, not tracebacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chromadose.cli import main


@pytest.fixture
def maps(tmp_path: Path) -> dict[str, str]:
    paths = {
        "good": tmp_path / "good.npy",
        "other": tmp_path / "other.npy",
        "small": tmp_path / "small.npy",
        "line": tmp_path / "line.npy",
        "text": tmp_path / "text.npy",
        "garbage": tmp_path / "garbage.npy",
    }
    np.save(paths["good"], np.full((10, 10), 2.0))
    np.save(paths["other"], np.full((10, 10), 2.02))
    np.save(paths["small"], np.full((8, 8), 2.0))
    np.save(paths["line"], np.ones(5))
    np.save(paths["text"], np.array([["a", "b"], ["c", "d"]]))
    paths["garbage"].write_bytes(b"not a npy file")
    return {k: str(v) for k, v in paths.items()} | {"missing": str(tmp_path / "nope.npy")}


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(argv)
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return code, err


@pytest.mark.parametrize("command", ["gamma", "report"])
def test_missing_and_unreadable_inputs(command, maps, tmp_path, capsys) -> None:
    out = str(tmp_path / "out")
    base = ["--measured", maps["good"], "--reference", maps["good"], "-o", out]
    for key, text in (("missing", "not found"), ("garbage", "cannot read"), ("text", "real numbers")):
        argv = [command, *base]
        argv[argv.index("--reference") + 1] = maps[key]
        code, err = _run(argv, capsys)
        assert code == 1
        assert text in err and err.count("\n") == 1
    argv = [command, *base]
    argv[argv.index("--measured") + 1] = maps["missing"]
    code, err = _run(argv, capsys)
    assert code == 1 and "not found" in err


@pytest.mark.parametrize("command", ["gamma", "report", "export-sr"])
def test_shape_mismatch_and_non_2d(command, maps, tmp_path, capsys) -> None:
    out = str(tmp_path / "out")
    code, err = _run(
        [command, "--measured", maps["good"], "--reference", maps["small"], "-o", out], capsys
    )
    assert code == 1 and "(10, 10)" in err and "(8, 8)" in err and err.count("\n") == 1
    code, err = _run(
        [command, "--measured", maps["line"], "--reference", maps["line"], "-o", out], capsys
    )
    assert code == 1 and "2-D" in err


def test_report_and_export_sr_without_reference_need_readable_2d(maps, tmp_path, capsys) -> None:
    code, err = _run(["report", "--measured", maps["line"], "-o", str(tmp_path / "r.pdf")], capsys)
    assert code == 1 and "2-D" in err
    code, err = _run(["export-sr", "--measured", maps["missing"], "-o", str(tmp_path / "s.dcm")], capsys)
    assert code == 1 and "not found" in err


def test_export_dicom_bad_inputs(maps, tmp_path, capsys) -> None:
    out = str(tmp_path / "d.dcm")
    code, err = _run(["export-dicom", "--dose", maps["missing"], "-o", out], capsys)
    assert code == 1 and "not found" in err
    code, err = _run(["export-dicom", "--dose", maps["line"], "-o", out], capsys)
    assert code == 1 and "2-D or 3-D" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["gamma", "--measured", "{good}", "--reference", "{other}", "-o", "{nodir}/g.npy"],
        ["report", "--measured", "{good}", "-o", "{nodir}/r.pdf"],
        ["export-dicom", "--dose", "{good}", "-o", "{nodir}/d.dcm"],
        ["export-sr", "--measured", "{good}", "-o", "{nodir}/s.dcm"],
        ["solve", "--film", "{good}", "--cal", "{good}", "-o", "{nodir}/s.npy"],
        ["calibrate", "--films", "{good}", "--doses", "1", "-o", "{nodir}/c.json"],
    ],
)
def test_missing_output_folder(argv, maps, tmp_path, capsys) -> None:
    fmt = dict(maps, nodir=str(tmp_path / "no" / "such"))
    code, err = _run([a.format(**fmt) for a in argv], capsys)
    assert code == 1 and "output folder" in err and err.count("\n") == 1


def test_valid_inputs_unchanged_and_nan_accepted(maps, tmp_path) -> None:
    nan_map = np.full((10, 10), 2.0)
    nan_map[0, 0] = np.nan
    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, nan_map)
    out = tmp_path / "gamma.npy"
    code = main(["gamma", "--measured", str(nan_path), "--reference", maps["good"],
                 "--pixel-size", "1", "-o", str(out)])
    assert code == 0 and out.exists()


@pytest.mark.parametrize("content", ["not json {", '{"format": "chromadose-lateral-1"}'])
def test_solve_bad_lateral_file_is_one_line_error(content, tmp_path, capsys) -> None:
    from .test_cli import _write_calibration, _write_synthetic_film

    film = tmp_path / "film.tif"
    _write_synthetic_film(film, np.full((4, 4), 2.0))
    cal = tmp_path / "cal.json"
    _write_calibration(cal)
    lat = tmp_path / "lat.json"
    lat.write_text(content)
    code, err = _run(["solve", "--film", str(film), "--cal", str(cal), "--lateral", str(lat),
                      "-o", str(tmp_path / "out.npy")], capsys)
    assert code == 1
    assert err.startswith("Error:") and err.count("\n") == 1 and str(lat) in err
