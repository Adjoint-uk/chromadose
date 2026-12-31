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


@pytest.mark.parametrize("command", ["gamma", "report", "batch-qa", "export-dicom", "export-sr"])
@pytest.mark.parametrize("value", ["0", "-0.35", "nan", "inf", "wide"])
def test_pixel_size_must_be_positive(command, value, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    """export-dicom used to write a file with a negative PixelSpacing."""
    out = tmp_path / "out.dcm"
    args = {
        "gamma": ["--measured", "m.npy", "--reference", "r.npy"],
        "report": ["--measured", "m.npy", "-o", str(out)],
        "batch-qa": ["film.tif", "--cal", "cal.json"],
        "export-dicom": ["--dose", "m.npy", "-o", str(out)],
        "export-sr": ["--measured", "m.npy", "-o", str(out)],
    }[command]
    with pytest.raises(SystemExit) as stop:
        main([command, *args, f"--pixel-size={value}"])
    assert stop.value.code == 2
    assert "is not a positive number of mm" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("value", ["-5", "101", "nan"])
def test_threshold_must_be_a_percentage(value, capsys) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SystemExit) as stop:
        main(["gamma", "--measured", "m.npy", "--reference", "r.npy", f"--threshold={value}"])
    assert stop.value.code == 2
    assert "is not a percentage from 0 to 100" in capsys.readouterr().err


def test_batch_qa_missing_calibration_is_one_line_error(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    outdir = tmp_path / "out"
    code = main(["batch-qa", "film.tif", "--cal", str(tmp_path / "nofile.json"), "--outdir", str(outdir)])
    assert code == 1
    assert capsys.readouterr().err.strip() == f"Error: {tmp_path / 'nofile.json'} not found"
    assert not outdir.exists()


@pytest.mark.parametrize("argv", [
    ["calibrate", "--films", "FILM", "FILM", "FILM", "--doses", "0", "1", "2"],
    ["lateral-fit", "--strips", "FILM", "FILM"],
])
def test_scan_that_is_not_a_tiff_or_is_missing(argv, maps, tmp_path, capsys) -> None:
    for key, text in (("garbage", "cannot read"), ("missing", "not found")):
        code, err = _run([maps[key] if a == "FILM" else a for a in argv] + ["-o", str(tmp_path / "o.json")], capsys)
        assert code == 1
        assert text in err and maps[key] in err and err.count("\n") == 1


def test_lateral_fit_missing_output_folder(maps, tmp_path, capsys) -> None:
    out = tmp_path / "no" / "lateral.json"
    code, err = _run(["lateral-fit", "--strips", maps["good"], "-o", str(out)], capsys)
    assert code == 1 and "does not exist" in err


@pytest.mark.parametrize("command", ["gamma", "report", "export-sr"])
def test_reference_with_no_dose_values(command, maps, tmp_path, capsys) -> None:
    empty, out = tmp_path / "nan.npy", tmp_path / "out"
    np.save(empty, np.full((10, 10), np.nan))
    code, err = _run([command, "--measured", maps["good"], "--reference", str(empty),
                      "--pixel-size", "1", "-o", str(out)], capsys)
    assert code == 1
    assert "only NaN" in err and str(empty) in err and err.count("\n") == 1
    assert not out.exists()


def test_plan_geometry_needs_a_readable_plan(maps, capsys) -> None:
    pytest.importorskip("pydicom")
    for key, text in (("garbage", "Error loading RT Plan"), ("missing", "not found")):
        code, err = _run(["plan-geometry", "--plan", maps[key]], capsys)
        assert code == 1 and text in err


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
def test_whole_number_maps_give_the_same_gamma(dtype, tmp_path, capsys) -> None:
    y, x = np.mgrid[:30, :30]
    reference = np.round(200 * np.exp(-((x - 15) ** 2 + (y - 15) ** 2) / 100.0))
    measured = np.round(1.02 * reference)
    out = {}
    for name, kind in (("whole", dtype), ("real", np.float64)):
        for role, array in (("ref", reference), ("film", measured)):
            np.save(tmp_path / f"{name}_{role}.npy", array.astype(kind))
        films = ["--measured", str(tmp_path / f"{name}_film.npy"), "--reference", str(tmp_path / f"{name}_ref.npy")]
        assert main(["gamma", *films, "--pixel-size", "1"]) == 0
        out[name] = capsys.readouterr().out
        assert main(["report", *films, "--pixel-size", "1", "-o", str(tmp_path / "r.pdf")]) == 0
        capsys.readouterr()
    assert out["whole"] == out["real"]


def test_npz_archive_is_a_one_line_error(maps, tmp_path, capsys) -> None:
    archive = tmp_path / "doses.npz"
    np.savez(archive, dose=np.ones((10, 10)))
    code, err = _run(["gamma", "--measured", str(archive), "--reference", maps["good"]], capsys)
    assert code == 1
    assert ".npz archive" in err and err.count("\n") == 1
