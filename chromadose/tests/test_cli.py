"""Tests for the CLI module."""

import argparse
import csv
import importlib.util
import re
import shlex
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

from chromadose import __version__
from chromadose.analysis.gamma import gamma_2d
from chromadose.calibration import Calibration
from chromadose.cli import main
from chromadose.core.types import FitParams

# Realistic EBT3 rational-function parameters: pixel(D) = (r + s*D) / (t + D)


_RED = FitParams(r=1.935, s=0.0367, t=2.956)


_GREEN = FitParams(r=3.845, s=0.0071, t=5.963)


_BLUE = FitParams(r=3.998, s=0.0703, t=10.636)


def _write_synthetic_film(path: Path, doses: np.ndarray) -> None:
    """Write a synthetic RGB float TIFF whose pixels encode a dose grid."""
    rgb = np.stack(
        [_RED.pixel(doses), _GREEN.pixel(doses), _BLUE.pixel(doses)], axis=-1
    ).astype(np.float32)
    tifffile.imwrite(path, rgb, photometric="rgb")


def _write_calibration(path: Path) -> None:
    """Write a calibration JSON matching the synthetic film parameters."""
    doses = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0])
    cal = Calibration.from_arrays(
        doses=doses,
        red_pixels=_RED.pixel(doses),
        green_pixels=_GREEN.pixel(doses),
        blue_pixels=_BLUE.pixel(doses),
    )
    cal.save(path)

_HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None


class TestCLI:
    def test_no_args_prints_help(self) -> None:
        """Running with no args should return 0 (help displayed)."""
        result = main([])
        assert result == 0

    def test_version(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """--version should exit cleanly and report the package version."""
        try:
            main(["--version"])
        except SystemExit as e:
            assert e.code == 0
        out = capsys.readouterr().out
        assert __version__ in out

    def test_gamma_command(self) -> None:
        """Gamma command should work with synthetic data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = str(Path(tmpdir) / "ref.npy")
            meas_path = str(Path(tmpdir) / "meas.npy")
            out_path = str(Path(tmpdir) / "gamma.npy")

            ref = np.ones((20, 20)) * 2.0
            meas = np.ones((20, 20)) * 2.02
            np.save(ref_path, ref)
            np.save(meas_path, meas)

            result = main([
                "gamma",
                "--measured", meas_path,
                "--reference", ref_path,
                "--criteria", "3/3",
                "-o", out_path,
            ])
            assert result == 0
            assert Path(out_path).exists()

    def test_report_command(self) -> None:
        """Report command should create a PDF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            meas_path = str(Path(tmpdir) / "dose.npy")
            out_path = str(Path(tmpdir) / "report.pdf")

            dose = np.ones((20, 20)) * 2.0
            np.save(meas_path, dose)

            result = main([
                "report",
                "--measured", meas_path,
                "--title", "Test Report",
                "-o", out_path,
            ])
            assert result == 0
            assert Path(out_path).exists()

    @pytest.mark.parametrize("criteria", ["3", "a/b", "-1/2", "3/0", "3/2/1/0", "nan/3", ""])
    def test_gamma_rejects_bad_criteria(self, criteria: str, capsys) -> None:  # type: ignore[no-untyped-def]
        """Bad --criteria values are a usage error (exit 2), not a traceback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = str(Path(tmpdir) / "ref.npy")
            meas_path = str(Path(tmpdir) / "meas.npy")
            np.save(ref_path, np.ones((20, 20)) * 2.0)
            np.save(meas_path, np.ones((20, 20)) * 2.0)

            with pytest.raises(SystemExit) as exc:
                main(["gamma", "--measured", meas_path, "--reference", ref_path, f"--criteria={criteria}"])
            assert exc.value.code == 2
            assert "invalid --criteria" in capsys.readouterr().err

    @pytest.mark.parametrize("criteria", ["3/3", "2/2/10"])
    def test_gamma_accepts_valid_criteria(self, criteria: str, capsys) -> None:  # type: ignore[no-untyped-def]
        """D/DTA and D/DTA/threshold both run; the third field is ignored, and that is said."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = str(Path(tmpdir) / "ref.npy")
            meas_path = str(Path(tmpdir) / "meas.npy")
            np.save(ref_path, np.ones((20, 20)) * 2.0)
            np.save(meas_path, np.ones((20, 20)) * 2.02)

            result = main(["gamma", "--measured", meas_path, "--reference", ref_path, "--criteria", criteria])
            assert result == 0
            assert ("third part of --criteria" in capsys.readouterr().err) == (criteria == "2/2/10")

    def test_batch_qa_without_reference(self) -> None:
        """batch-qa should solve every film and write per-film dose + summary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_path = tmp / "cal.json"
            _write_calibration(cal_path)

            doses = np.broadcast_to(np.linspace(0, 5, 12), (12, 12))
            films = []
            for i in range(2):
                fp = tmp / f"film{i}.tif"
                _write_synthetic_film(fp, doses)
                films.append(str(fp))

            outdir = tmp / "out"
            result = main(["batch-qa", *films, "--cal", str(cal_path), "--outdir", str(outdir)])

            assert result == 0
            assert (outdir / "film0_dose.npy").exists()
            assert (outdir / "film1_dose.npy").exists()
            assert (outdir / "summary.csv").exists()
            # Recovered dose should be close to the encoded dose grid.
            recovered = np.load(outdir / "film0_dose.npy")
            assert np.allclose(recovered, doses, atol=0.1)

    @pytest.mark.parametrize("command", ["solve", "batch-qa"])
    def test_film_darker_than_the_calibration_is_reported(self, command, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        """A film given 40 Gy reads 13.5 Gy with a 9 Gy calibration; the user must be told."""
        _write_calibration(tmp_path / "cal.json")
        doses = np.full((10, 10), 3.0)
        doses[:2] = 40.0
        _write_synthetic_film(tmp_path / "film.tif", doses)
        _write_synthetic_film(tmp_path / "ok.tif", np.full((10, 10), 3.0))
        for name, warned in (("film", True), ("ok", False)):
            film = str(tmp_path / f"{name}.tif")
            solve = ["--film", film, "-o", str(tmp_path / "d.npy")]
            argv = solve if command == "solve" else [film, "--outdir", str(tmp_path)]
            assert main([command, *argv, "--cal", str(tmp_path / "cal.json")]) == 0
            err = capsys.readouterr().err
            assert ("film.tif: 20.0 % of the film reads more than 1 % above the highest calibration dose, 9 Gy" in err) == warned
            assert ("up to 13.50 Gy" in err) == warned

    @pytest.mark.parametrize("command", ["solve", "batch-qa"])
    def test_film_too_dark_for_the_curves_is_reported(self, command, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        """Black film reads 0 Gy, which looks like no dose; the user must be told."""
        _write_calibration(tmp_path / "cal.json")
        film = tmp_path / "film.tif"
        _write_synthetic_film(film, np.full((10, 10), 3.0))
        rgb = tifffile.imread(film)
        rgb[:2] = 0.0
        tifffile.imwrite(film, rgb, photometric="rgb")
        argv = ["--film", str(film), "-o", str(tmp_path / "d.npy")] if command == "solve" else [str(film), "--outdir", str(tmp_path)]
        assert main([command, *argv, "--cal", str(tmp_path / "cal.json")]) == 0
        err = capsys.readouterr().err
        assert "film.tif: 20.0 % of the film is far darker than film given the highest calibration dose, 9 Gy" in err
        assert "down to 0.00 Gy" in err

    def test_batch_qa_with_npy_reference(self) -> None:
        """batch-qa with a reference should run gamma and record the pass rate."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_path = tmp / "cal.json"
            _write_calibration(cal_path)

            doses = np.broadcast_to(np.linspace(0, 5, 12), (12, 12))
            film_path = tmp / "film.tif"
            _write_synthetic_film(film_path, doses)

            # Reference identical to the encoded dose -> high gamma pass rate.
            ref_path = tmp / "ref.npy"
            np.save(ref_path, np.asarray(doses, dtype=float))

            outdir = tmp / "out"
            result = main([
                "batch-qa", str(film_path),
                "--cal", str(cal_path),
                "--ref", str(ref_path),
                "--criteria", "3/3",
                "--pixel-size", "0.353",
                "--outdir", str(outdir),
            ])

            assert result == 0
            assert (outdir / "film_gamma.npy").exists()
            summary = (outdir / "summary.csv").read_text()
            assert "gamma_pass_rate_pct" in summary
            # Last column of the data row should be a populated pass rate.
            pass_rate = float(summary.strip().splitlines()[1].split(",")[-1])
            assert pass_rate > 95.0

    def test_batch_qa_film_origin_reaches_resample(self, monkeypatch) -> None:
        """--film-origin-mm X Y is parsed and passed to resample_to_film."""
        from chromadose.io.dicom import save_dicom_dose

        seen = {}
        import chromadose.io.dicom as dicom_mod

        real = dicom_mod.resample_to_film

        def spy(*args, **kwargs):
            seen["origin"] = kwargs.get("film_origin_mm")
            return real(*args, **kwargs)

        monkeypatch.setattr(dicom_mod, "resample_to_film", spy)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_path = tmp / "cal.json"
            _write_calibration(cal_path)
            doses = np.broadcast_to(np.linspace(0, 5, 12), (12, 12))
            film_path = tmp / "film.tif"
            _write_synthetic_film(film_path, doses)
            ref = tmp / "ref.dcm"
            save_dicom_dose(
                np.ones((1, 40, 40)), ref, pixel_spacing_mm=(1.0, 1.0),
                origin_mm=(10.0, 20.0, 0.0),
            )
            result = main([
                "batch-qa", str(film_path), "--cal", str(cal_path), "--ref", str(ref),
                "--pixel-size", "1.0", "--film-origin-mm", "15", "25",
                "--outdir", str(tmp / "out"),
            ])
            assert result == 0
            assert seen["origin"] == (15.0, 25.0)

    def test_batch_qa_ref_plane(self, tmp_path, capsys) -> None:
        """A film in a coronal plane matches that plane, not the slice with the highest dose."""
        from chromadose.io.dicom import save_dicom_dose

        cal_path = tmp_path / "cal.json"
        _write_calibration(cal_path)
        # Dose falls with depth (y) and varies along z; the film lay at y = 6 mm.
        z, y, x = np.meshgrid(np.arange(12.0), np.arange(12.0), np.arange(12.0), indexing="ij")
        volume = 1.0 + 0.2 * z - 0.05 * y + 0.01 * x
        ref = tmp_path / "ref.dcm"
        save_dicom_dose(volume, ref, pixel_spacing_mm=(1.0, 1.0), slice_spacing_mm=1.0)
        film = tmp_path / "film.tif"
        _write_synthetic_film(film, volume[::-1, 6, :])
        base = ["batch-qa", str(film), "--cal", str(cal_path), "--ref", str(ref),
                "--pixel-size", "1.0", "--criteria", "3/1"]

        def pass_rate(*extra: str) -> float:
            out = tmp_path / "out"
            assert main([*base, *extra, "--outdir", str(out)]) == 0
            return float((out / "summary.csv").read_text().splitlines()[1].split(",")[3])

        assert pass_rate("--ref-plane", "coronal", "--ref-position-mm", "6") == 100.0
        assert "coronal plane at 6 mm" in capsys.readouterr().out
        assert pass_rate() < 60.0
        assert "slice 12 of 12, at 11 mm" in capsys.readouterr().err

    def test_batch_qa_ref_plane_needs_a_position(self, tmp_path, capsys) -> None:
        args = ["batch-qa", "f.tif", "--cal", "c.json", "--outdir", str(tmp_path / "o")]
        cal_path = tmp_path / "c.json"
        _write_calibration(cal_path)
        args[3] = str(cal_path)
        assert main([*args, "--ref-plane", "coronal"]) == 2
        assert "go together" in capsys.readouterr().err

    def test_batch_qa_film_origin_needs_two_values(self) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["batch-qa", "f.tif", "--cal", "c.json", "--film-origin-mm", "1"])
        assert exc.value.code == 2

    def test_batch_qa_continues_on_bad_film(self) -> None:
        """A film that fails to process is recorded but does not abort the batch."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_path = tmp / "cal.json"
            _write_calibration(cal_path)

            doses = np.broadcast_to(np.linspace(0, 5, 12), (12, 12))
            good = tmp / "good.tif"
            _write_synthetic_film(good, doses)
            bad = tmp / "bad.tif"
            bad.write_text("not a tiff")  # will fail to load

            outdir = tmp / "out"
            result = main([
                "batch-qa", str(bad), str(good),
                "--cal", str(cal_path), "--outdir", str(outdir),
            ])

            # Non-zero because one film failed, but the good film still ran.
            assert result == 1
            assert (outdir / "good_dose.npy").exists()
            assert not (outdir / "bad_dose.npy").exists()
            rows = (outdir / "summary.csv").read_text().strip().splitlines()
            assert rows[1] == "bad,,,"  # failed film recorded with empty metrics
            assert rows[2].startswith("good,")

    def test_batch_qa_bad_reference_is_fatal(self) -> None:
        """A reference that cannot be loaded fails fast before processing films."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_path = tmp / "cal.json"
            _write_calibration(cal_path)
            film = tmp / "film.tif"
            _write_synthetic_film(film, np.broadcast_to(np.linspace(0, 5, 12), (12, 12)))

            result = main([
                "batch-qa", str(film),
                "--cal", str(cal_path),
                "--ref", str(tmp / "missing.npy"),
                "--outdir", str(tmp / "out"),
            ])
            assert result == 1

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_dicom_command(self) -> None:
        """export-dicom should write a loadable RT Dose file."""
        from chromadose.io.dicom import load_dicom_dose

        with tempfile.TemporaryDirectory() as tmpdir:
            dose_path = str(Path(tmpdir) / "dose.npy")
            out_path = str(Path(tmpdir) / "dose.dcm")

            dose = np.linspace(0, 5, 400).reshape(20, 20)
            np.save(dose_path, dose)

            result = main([
                "export-dicom",
                "--dose", dose_path,
                "--pixel-size", "0.353",
                "--plan", "QA",
                "-o", out_path,
            ])
            assert result == 0
            assert Path(out_path).exists()

            rt = load_dicom_dose(out_path)
            np.testing.assert_allclose(rt.slice_2d(0), dose, atol=1e-5)
            assert rt.pixel_spacing_mm == (0.353, 0.353)

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_dicom_with_rtplan_references_plan(self) -> None:
        """export-dicom --rtplan writes ReferencedRTPlanSequence and warns of nothing."""
        import warnings

        import pydicom

        from .test_geometry import _write_rtplan

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dose_path = str(tmp / "dose.npy")
            plan_path = tmp / "plan.dcm"
            out_path = str(tmp / "dose.dcm")

            np.save(dose_path, np.ones((20, 20)))
            _write_rtplan(plan_path, [
                {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
            ])

            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                result = main([
                    "export-dicom", "--dose", dose_path, "--pixel-size", "0.353",
                    "--rtplan", str(plan_path), "-o", out_path,
                ])
            assert result == 0

            plan_uid = pydicom.dcmread(str(plan_path)).SOPInstanceUID
            ref = pydicom.dcmread(out_path).ReferencedRTPlanSequence[0]
            assert ref.ReferencedSOPInstanceUID == plan_uid
            assert "ReferencedFractionGroupSequence" not in ref

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_beam_of_rtplan(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """--beam names one beam in the RT Dose and puts its angles in the SR."""
        import pydicom

        from chromadose.io.dicom_sr import read_dicom_sr

        from .test_geometry import _write_rtplan

        dose, plan = tmp_path / "dose.npy", tmp_path / "plan.dcm"
        np.save(dose, np.ones((20, 20)))
        _write_rtplan(plan, [
            {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
            {"number": 2, "name": "LLAT", "gantry": 90.0, "collimator": 0.0, "couch": 0.0},
            {"number": 3, "name": "LOOSE", "gantry": 0.0, "collimator": 0.0, "couch": 0.0, "group": None},
        ])
        out = tmp_path / "out.dcm"
        export = ["export-dicom", "--dose", str(dose), "--pixel-size", "1", "-o", str(out)]

        assert main([*export, "--rtplan", str(plan), "--beam", "LLAT"]) == 0
        ds = pydicom.dcmread(out)
        assert ds.DoseSummationType == "BEAM"
        group = ds.ReferencedRTPlanSequence[0].ReferencedFractionGroupSequence[0]
        assert group.ReferencedBeamSequence[0].ReferencedBeamNumber == 2

        assert main([*export, "--rtplan", str(plan), "--beam", "3"]) == 1
        assert "fraction group" in capsys.readouterr().err
        for args, message in ((["--rtplan", str(plan), "--beam", "9"], "LLAT"), (["--beam", "1"], "--rtplan")):
            with pytest.raises(SystemExit):
                main([*export, *args])
            assert message in capsys.readouterr().err

        assert main(["export-sr", "--measured", str(dose), "--pixel-size", "1", "--rtplan", str(plan),
                     "--beam", "2", "-o", str(out)]) == 0
        assert read_dicom_sr(out)["Gantry angle"] == 90.0

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_dicom_bad_rtplan_exits_cleanly(self) -> None:
        """A missing/invalid --rtplan exits non-zero for export-dicom too."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dose_path = str(tmp / "dose.npy")
            np.save(dose_path, np.ones((10, 10)))

            with pytest.raises(SystemExit) as excinfo:
                main([
                    "export-dicom", "--dose", dose_path,
                    "--rtplan", str(tmp / "missing.dcm"),
                    "-o", str(tmp / "dose.dcm"),
                ])
            assert excinfo.value.code == 1

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_sr_command(self) -> None:
        """export-sr should write a readable DICOM SR with the gamma metrics."""
        from chromadose.io.dicom_sr import read_dicom_sr

        with tempfile.TemporaryDirectory() as tmpdir:
            meas_path = str(Path(tmpdir) / "dose.npy")
            ref_path = str(Path(tmpdir) / "ref.npy")
            out_path = str(Path(tmpdir) / "qa_sr.dcm")

            ref = np.ones((20, 20)) * 2.0
            np.save(meas_path, ref + 0.01)
            np.save(ref_path, ref)

            result = main([
                "export-sr",
                "--measured", meas_path,
                "--reference", ref_path,
                "--criteria", "3/3",
                "--method", "micke",
                "-o", out_path,
            ])
            assert result == 0
            assert Path(out_path).exists()

            values = read_dicom_sr(out_path)
            assert values["Dosimetry method"] == "micke"
            assert "Gamma pass rate" in values
            assert values["Maximum dose"] == pytest.approx(2.01, abs=1e-3)

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_sr_with_rtplan_geometry(self) -> None:
        """export-sr --rtplan records the plan's beam geometry in the SR."""
        from chromadose.io.dicom_sr import read_dicom_sr

        from .test_geometry import _write_rtplan

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meas_path = str(tmp / "dose.npy")
            plan_path = tmp / "plan.dcm"
            out_path = str(tmp / "qa_sr.dcm")

            np.save(meas_path, np.ones((20, 20)) * 2.0)
            _write_rtplan(plan_path, [
                {"number": 1, "name": "LLAT", "gantry": 90.0, "collimator": 45.0, "couch": 10.0},
            ])

            result = main([
                "export-sr", "--measured", meas_path,
                "--rtplan", str(plan_path), "-o", out_path,
            ])
            assert result == 0
            values = read_dicom_sr(out_path)
            assert values["Gantry angle"] == pytest.approx(90.0)
            assert values["Beam name"] == "LLAT"

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_export_sr_bad_rtplan_exits_cleanly(self) -> None:
        """A missing/invalid --rtplan exits non-zero instead of a traceback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            meas_path = str(tmp / "dose.npy")
            np.save(meas_path, np.ones((10, 10)))

            with pytest.raises(SystemExit) as excinfo:
                main([
                    "export-sr", "--measured", meas_path,
                    "--rtplan", str(tmp / "missing.dcm"),
                    "-o", str(tmp / "qa_sr.dcm"),
                ])
            assert excinfo.value.code == 1

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    def test_plan_geometry_command(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """plan-geometry should list beam angles from an RT Plan."""
        from .test_geometry import _write_rtplan

        with tempfile.TemporaryDirectory() as tmpdir:
            plan = Path(tmpdir) / "plan.dcm"
            _write_rtplan(plan, [
                {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
                {"number": 2, "name": "LLAT", "gantry": 90.0, "collimator": 45.0, "couch": 10.0},
            ])

            result = main(["plan-geometry", "--plan", str(plan)])
            assert result == 0
            out = capsys.readouterr().out
            assert "2 beam(s)" in out
            assert "LLAT" in out
            assert "90.0" in out


class TestPixelSize:
    """Pixel size drives gamma's mm->pixel conversion, so its source matters (#18)."""

    @staticmethod
    def _capture_gamma(monkeypatch: pytest.MonkeyPatch) -> list[float]:
        import chromadose.analysis.gamma as gamma_mod

        seen: list[float] = []
        real = gamma_mod.gamma_2d

        def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
            seen.append(kwargs["pixel_size_mm"])
            return real(*args, **kwargs)

        monkeypatch.setattr(gamma_mod, "gamma_2d", spy)
        return seen

    @staticmethod
    def _batch(tmp: Path, *extra: str, dpi: float | None = 150.0) -> int:
        cal_path = tmp / "cal.json"
        _write_calibration(cal_path)
        doses = np.broadcast_to(np.linspace(0, 5, 12), (12, 12))
        film = tmp / "film.tif"
        rgb = np.stack(
            [_RED.pixel(doses), _GREEN.pixel(doses), _BLUE.pixel(doses)], axis=-1
        ).astype(np.float32)
        if dpi is None:
            tifffile.imwrite(film, rgb, photometric="rgb")
        else:
            tifffile.imwrite(film, rgb, photometric="rgb", resolution=(dpi, dpi), resolutionunit="INCH")
        ref = tmp / "ref.npy"
        np.save(ref, np.asarray(doses, dtype=float))
        return main([
            "batch-qa", str(film), "--cal", str(cal_path), "--ref", str(ref),
            "--outdir", str(tmp / "out"), *extra,
        ])

    def test_batch_uses_film_dpi(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
        seen = self._capture_gamma(monkeypatch)
        assert self._batch(tmp_path, dpi=150.0) == 0
        assert seen == [pytest.approx(25.4 / 150)]
        assert "Warning" not in capsys.readouterr().err

    def test_batch_warns_when_dpi_assumed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
        seen = self._capture_gamma(monkeypatch)
        assert self._batch(tmp_path, dpi=None) == 0
        assert seen == [pytest.approx(25.4 / 72)]
        assert "no usable resolution" in capsys.readouterr().err

    def test_batch_explicit_pixel_size_wins(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
        seen = self._capture_gamma(monkeypatch)
        assert self._batch(tmp_path, "--pixel-size", "0.5", dpi=None) == 0
        assert seen == [0.5]
        assert "Warning" not in capsys.readouterr().err

    def test_gamma_warns_without_pixel_size(self, tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
        for name in ("ref", "meas"):
            np.save(tmp_path / f"{name}.npy", np.full((20, 20), 2.0))
        args = ["gamma", "--measured", str(tmp_path / "meas.npy"), "--reference", str(tmp_path / "ref.npy")]
        assert main(args) == 0
        assert "--pixel-size not given" in capsys.readouterr().err
        assert main([*args, "--pixel-size", "0.353"]) == 0
        assert "--pixel-size not given" not in capsys.readouterr().err


def _lateral_read(p_centre: np.ndarray, x_mm: np.ndarray, k: int) -> np.ndarray:
    """Synthetic affine lateral artefact (Lewis & Chan form), strongest in blue."""
    u = x_mm / 100.0
    a = (0.002, 0.003, 0.004)[k] * u**2
    b = 1.0 + (-0.015, -0.03, -0.06)[k] * u**2
    return (p_centre - a) / b


def _write_lateral_film(path: Path, dose: float, width_px: int, dpi: float, rows: int = 8) -> None:
    """Uniform film centred on the bed, read with the lateral artefact."""
    px = 25.4 / dpi
    x = (np.arange(width_px) - 0.5 * (width_px - 1)) * px
    chans = [
        np.broadcast_to(_lateral_read(np.full(width_px, float(fp.pixel(np.array(dose)))), x, k),
                        (rows, width_px))
        for k, fp in enumerate((_RED, _GREEN, _BLUE))
    ]
    rgb = np.stack(chans, axis=-1).astype(np.float32)
    tifffile.imwrite(path, rgb, photometric="rgb", resolution=(dpi, dpi), resolutionunit="INCH")


class TestLateralCLI:
    def test_fit_then_solve(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        dpi = 25.4  # 1 mm pixels
        strips = []
        for d in (0.0, 3.0, 8.0):
            p = tmp_path / f"strip_{d}.tif"
            _write_lateral_film(p, d, width_px=201, dpi=dpi)
            strips.append(str(p))
        lat = tmp_path / "lateral.json"
        assert main(["lateral-fit", "--strips", *strips, "--interpolation", "polynomial",
                     "--degree", "2", "--bin-mm", "2", "-o", str(lat)]) == 0
        assert "Lateral correction saved" in capsys.readouterr().out

        film = tmp_path / "film.tif"
        _write_lateral_film(film, 2.0, width_px=181, dpi=dpi)
        cal = tmp_path / "cal.json"
        _write_calibration(cal)
        raw_out = tmp_path / "raw.npy"
        cor_out = tmp_path / "cor.npy"
        assert main(["solve", "--film", str(film), "--cal", str(cal), "-o", str(raw_out)]) == 0
        assert main(["solve", "--film", str(film), "--cal", str(cal), "--lateral", str(lat),
                     "-o", str(cor_out)]) == 0
        raw = np.load(raw_out)
        cor = np.load(cor_out)
        assert np.max(np.abs(raw - 2.0)) > 0.05
        assert np.max(np.abs(cor - 2.0)) < 0.01

    def test_fit_needs_two_strips(self, tmp_path: Path) -> None:
        p = tmp_path / "s.tif"
        _write_lateral_film(p, 1.0, width_px=101, dpi=25.4)
        with pytest.raises(SystemExit):
            main(["lateral-fit"])
        assert main(["lateral-fit", "--strips", str(p), "-o", str(tmp_path / "l.json")]) == 1


_CAL_DOSES = [0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0]


def _write_uniform_film(path: Path, dose: float, size: int = 8) -> None:
    """Uniform synthetic film at one known dose."""
    _write_synthetic_film(path, np.full((size, size), dose))


def _calibrate_args(tmp: Path, out: Path) -> list[str]:
    films = []
    for d in _CAL_DOSES:
        p = tmp / f"cal_{d}.tif"
        _write_uniform_film(p, d)
        films.append(str(p))
    return ["calibrate", "--films", *films, "--doses", *(str(d) for d in _CAL_DOSES), "-o", str(out)]


class TestCalibrateCLI:
    def test_calibrate_writes_loadable_json(self, tmp_path: Path) -> None:
        out = tmp_path / "cal.json"
        assert main(_calibrate_args(tmp_path, out)) == 0
        cal = Calibration.load(out)
        assert cal.result.dose_range == (min(_CAL_DOSES), max(_CAL_DOSES))
        np.testing.assert_allclose(cal.cal_data.doses, _CAL_DOSES)

    def test_calibrate_count_mismatch_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        film = tmp_path / "f.tif"
        _write_uniform_film(film, 1.0)
        out = tmp_path / "cal.json"
        rc = main(["calibrate", "--films", str(film), "--doses", "1", "2", "-o", str(out)])
        assert rc == 1
        assert "1 films but 2 doses" in capsys.readouterr().err
        assert not out.exists()

    def test_calibrate_missing_film_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = main(["calibrate", "--films", str(tmp_path / "missing.tif"), "--doses", "1",
                   "-o", str(tmp_path / "cal.json")])
        assert rc != 0
        assert "missing.tif" in capsys.readouterr().err


class TestSolveCLI:
    def test_calibrate_then_solve(self, tmp_path: Path) -> None:
        cal_path = tmp_path / "cal.json"
        assert main(_calibrate_args(tmp_path, cal_path)) == 0

        # Left half 2 Gy, right half 5 Gy, so there is a uniform region at a known dose.
        doses = np.full((12, 12), 2.0)
        doses[:, 6:] = 5.0
        film = tmp_path / "film.tif"
        _write_synthetic_film(film, doses)

        out = tmp_path / "dose.npy"
        assert main(["solve", "--film", str(film), "--cal", str(cal_path), "-o", str(out)]) == 0
        assert out.exists()
        dose = np.load(out)
        assert dose.shape == (12, 12)
        assert np.median(dose[:, :6]) == pytest.approx(2.0, rel=0.02)
        assert np.median(dose[:, 6:]) == pytest.approx(5.0, rel=0.02)

    def test_unknown_method_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cal_path = tmp_path / "cal.json"
        _write_calibration(cal_path)
        film = tmp_path / "film.tif"
        _write_uniform_film(film, 2.0)
        with pytest.raises(SystemExit) as excinfo:
            main(["solve", "--film", str(film), "--cal", str(cal_path), "--method", "bogus",
                  "-o", str(tmp_path / "dose.npy")])
        assert excinfo.value.code != 0
        err = capsys.readouterr().err
        assert "invalid choice" in err
        assert "Traceback" not in err

    def test_missing_input_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cal_path = tmp_path / "cal.json"
        _write_calibration(cal_path)
        rc = main(["solve", "--film", str(tmp_path / "missing.tif"), "--cal", str(cal_path),
                   "-o", str(tmp_path / "dose.npy")])
        assert rc != 0
        assert "missing.tif" in capsys.readouterr().err


class TestSolveMethodCalibrations:
    """`solve --method multigaussian|ann` with their own calibration files."""

    _DOSES = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0])

    def _film(self, tmp_path: Path) -> tuple[Path, np.ndarray]:
        grid = np.tile(np.array([0.5, 1.0, 2.0, 4.0, 7.0]), (4, 1))
        film = tmp_path / "film.tif"
        _write_synthetic_film(film, grid)
        return film, grid

    def _mg_cal(self, path: Path) -> None:
        from chromadose.methods.multigaussian import MultigaussianCalibration

        rng = np.random.default_rng(0)
        means = np.stack(
            [p.pixel(self._DOSES) for p in (_RED, _GREEN, _BLUE)], axis=-1
        )
        samples = means[:, None, :] + rng.normal(0, 0.002, (len(self._DOSES), 200, 3))
        MultigaussianCalibration(self._DOSES, samples).save(path)

    def _ann_cal(self, path: Path) -> None:
        from chromadose.methods.ann import ANNCalibration

        rng = np.random.default_rng(0)
        doses = np.repeat(np.linspace(0, 9, 19), 20)
        px = np.stack([p.pixel(doses) for p in (_RED, _GREEN, _BLUE)], axis=-1)
        px = px + rng.normal(0, 0.002, px.shape)
        ANNCalibration(n_hidden=16, n_ensemble=2, max_iter=300).fit(px, doses).save(path)

    def test_multigaussian_end_to_end(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        film, grid = self._film(tmp_path)
        cal = tmp_path / "mg.json"
        self._mg_cal(cal)
        out = tmp_path / "dose.npy"
        rc = main(["solve", "--film", str(film), "--cal", str(cal),
                   "--method", "multigaussian", "-o", str(out)])
        assert rc == 0
        assert "Method: multigaussian" in capsys.readouterr().out
        np.testing.assert_allclose(np.load(out), grid, atol=0.15)

    def test_ann_end_to_end(self, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
        film, grid = self._film(tmp_path)
        cal = tmp_path / "ann.json"
        self._ann_cal(cal)
        out = tmp_path / "dose.npy"
        rc = main(["solve", "--film", str(film), "--cal", str(cal),
                   "--method", "ann", "-o", str(out)])
        assert rc == 0
        assert "Method: ann" in capsys.readouterr().out
        np.testing.assert_allclose(np.load(out), grid, atol=0.5)

    @pytest.mark.parametrize(
        ("method", "make", "other"),
        [("multigaussian", "_ann_cal", "ann"), ("ann", "_mg_cal", "multigaussian")],
    )
    def test_type_mismatch_exits_2(  # type: ignore[no-untyped-def]
        self, tmp_path: Path, capsys, method: str, make: str, other: str
    ) -> None:
        film, _ = self._film(tmp_path)
        cal = tmp_path / "cal.json"
        getattr(self, make)(cal)
        rc = main(["solve", "--film", str(film), "--cal", str(cal),
                   "--method", method, "-o", str(tmp_path / "d.npy")])
        assert rc == 2
        err = capsys.readouterr().err
        assert f"--method {method}" in err and f"'{other}'" in err

    def test_rational_calibration_rejected_for_new_methods(  # type: ignore[no-untyped-def]
        self, tmp_path: Path, capsys
    ) -> None:
        film, _ = self._film(tmp_path)
        cal = tmp_path / "cal.json"
        _write_calibration(cal)
        rc = main(["solve", "--film", str(film), "--cal", str(cal),
                   "--method", "ann", "-o", str(tmp_path / "d.npy")])
        assert rc == 2
        assert "rational-function" in capsys.readouterr().err


class TestCalibrateDpiDeprecation:
    """calibrate --dpi is accepted but ignored, with a deprecation warning on stderr."""

    @staticmethod
    def _films(tmp: Path) -> tuple[list[str], list[float]]:
        doses = [0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0]
        paths = []
        for i, d in enumerate(doses):
            fp = tmp / f"cal{i}.tif"
            _write_synthetic_film(fp, np.full((12, 12), d))
            paths.append(str(fp))
        return paths, doses

    def test_dpi_warns_once(self, capsys) -> None:  # type: ignore[no-untyped-def]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            films, doses = self._films(tmp)
            out = tmp / "cal.json"
            args = ["calibrate", "--films", *films, "--doses", *map(str, doses), "-o", str(out)]
            assert main([*args, "--dpi", "150"]) == 0
            assert out.exists()
            err = capsys.readouterr().err
            assert err.count("--dpi is ignored and will be removed in 1.0") == 1

    def test_no_dpi_no_warning(self, capsys) -> None:  # type: ignore[no-untyped-def]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            films, doses = self._films(tmp)
            out = tmp / "cal.json"
            args = ["calibrate", "--films", *films, "--doses", *map(str, doses), "-o", str(out)]
            assert main(args) == 0
            assert "--dpi" not in capsys.readouterr().err


class TestMissingLateralFile:
    """A missing --lateral correction file is a one-line error, not a traceback (#67)."""

    def _film(self, tmp_path: Path) -> Path:
        film = tmp_path / "film.tif"
        _write_synthetic_film(film, np.full((8, 8), 2.0))
        return film

    def test_solve(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        cal = tmp_path / "cal.json"
        _write_calibration(cal)
        rc = main(["solve", "--film", str(self._film(tmp_path)), "--cal", str(cal),
                   "--lateral", str(tmp_path / "nolat.json"), "-o", str(tmp_path / "d.npy")])
        assert rc == 1
        err = capsys.readouterr().err
        assert f"Error: {tmp_path / 'nolat.json'} not found" in err
        assert "Traceback" not in err

    def test_calibrate(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out = tmp_path / "cal.json"
        rc = main(["calibrate", "--films", str(self._film(tmp_path)), "--doses", "1",
                   "--lateral", str(tmp_path / "nolat.json"), "-o", str(out)])
        assert rc == 1
        assert "nolat.json not found" in capsys.readouterr().err
        assert not out.exists()

    def test_batch_qa(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        cal = tmp_path / "cal.json"
        _write_calibration(cal)
        outdir = tmp_path / "out"
        rc = main(["batch-qa", str(self._film(tmp_path)), "--cal", str(cal),
                   "--lateral", str(tmp_path / "nolat.json"), "--outdir", str(outdir)])
        assert rc == 1
        assert "nolat.json not found" in capsys.readouterr().err
        assert not outdir.exists()


class TestAlign:
    """--align-mm moves the reference onto the film before gamma."""

    @staticmethod
    def _dose(dx: float, dy: float) -> np.ndarray:
        y, x = np.mgrid[0:90, 0:80].astype(float)
        x, y = x - 40 - dx, y - 45 - dy
        band = 2.0 * np.exp(-((y / 20) ** 4))
        return np.asarray(band * (1 - 0.5 * np.exp(-((x - 8) ** 2 + (y - 5) ** 2) / 40)))

    def _gamma(self, tmp_path: Path, *extra: str) -> int:
        np.save(tmp_path / "film.npy", self._dose(0, 0))
        np.save(tmp_path / "plan.npy", self._dose(4, -5))
        return main(["gamma", "--measured", str(tmp_path / "film.npy"), "--reference",
                     str(tmp_path / "plan.npy"), "--pixel-size", "1", *extra])

    @staticmethod
    def _pass_rate(out: str) -> float:
        return float(out.split("Pass rate: ")[1].split("%")[0])

    def test_gamma(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert self._gamma(tmp_path) == 0
        out = capsys.readouterr().out
        assert "moved" not in out
        assert self._pass_rate(out) < 90

        ref = tmp_path / "moved.npy"
        assert self._gamma(tmp_path, "--align-mm", "10", "--save-reference", str(ref)) == 0
        captured = capsys.readouterr()
        assert "x -4.0 mm, y +5.0 mm" in captured.out
        assert self._pass_rate(captured.out) > 99
        assert "Warning" not in captured.err
        np.testing.assert_allclose(np.load(ref)[10:-10, 10:-10], self._dose(0, 0)[10:-10, 10:-10], atol=0.02)

    def test_warns_at_the_limit(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert self._gamma(tmp_path, "--align-mm", "2") == 0
        assert "stopped at its limit" in capsys.readouterr().err

    @pytest.mark.parametrize("bad", ["0", "-3", "nan", "inf", "x"])
    def test_bad_limit_is_a_usage_error(self, tmp_path: Path, bad: str) -> None:
        with pytest.raises(SystemExit) as exc:
            self._gamma(tmp_path, f"--align-mm={bad}")
        assert exc.value.code == 2

    def test_batch_qa_records_the_shift(self, tmp_path: Path) -> None:
        cal = Calibration.from_arrays(
            np.array([0, 1, 2, 4.0]), *(np.array([0.7, 0.55, 0.46, 0.35]) + k for k in (0.0, 0.05, 0.1))
        )
        cal.save(tmp_path / "cal.json")
        dose = self._dose(0, 0)
        rgb = np.stack([c.pixel(dose) for c in (cal.result.red, cal.result.green, cal.result.blue)], axis=-1)
        film = tmp_path / "film.tif"
        tifffile.imwrite(film, np.round(rgb * 65535).astype(np.uint16), photometric="rgb")
        np.save(tmp_path / "plan.npy", self._dose(4, -5))
        out = tmp_path / "out"
        args = ["batch-qa", str(film), "--cal", str(tmp_path / "cal.json"), "--ref", str(tmp_path / "plan.npy"),
                "--pixel-size", "1", "--outdir", str(out)]

        assert main(args) == 0
        assert (out / "summary.csv").read_text().splitlines()[0] == "film,max_dose_Gy,mean_dose_Gy,gamma_pass_rate_pct"

        assert main([*args, "--align-mm", "10"]) == 0
        header, row = (out / "summary.csv").read_text().splitlines()
        values = dict(zip(header.split(","), row.split(","), strict=True))
        assert float(values["dx_mm"]) == pytest.approx(-4, abs=0.1)
        assert float(values["dy_mm"]) == pytest.approx(5, abs=0.1)
        assert float(values["gamma_pass_rate_pct"]) > 99
        assert (out / "film_reference.npy").exists()


def test_batch_qa_summary_quotes_a_film_name_with_a_comma(tmp_path: Path) -> None:
    cal = Calibration.from_arrays(
        np.array([0, 1, 2, 4.0]), *(np.array([0.7, 0.55, 0.46, 0.35]) + k for k in (0.0, 0.05, 0.1))
    )
    cal.save(tmp_path / "cal.json")
    good, broken = tmp_path / "beam 1, gantry 90.tif", tmp_path / "beam 2, gantry 0.tif"
    tifffile.imwrite(good, np.full((8, 8, 3), 32768, dtype=np.uint16), photometric="rgb")
    broken.write_text("not a TIFF")

    out = tmp_path / "out"
    assert main(["batch-qa", str(good), str(broken), "--cal", str(tmp_path / "cal.json"), "--outdir", str(out)]) == 1
    with (out / "summary.csv").open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    assert [len(row) for row in rows] == [len(header)] * 2
    assert [row[0] for row in rows] == ["beam 1, gantry 90", "beam 2, gantry 0"]
    assert float(rows[0][1]) > 0


def test_batch_qa_rejects_films_with_one_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """a/film.tif and b/film.tif would both write film_dose.npy."""
    cal = tmp_path / "cal.json"
    cal.write_text("{}")
    films = [str(tmp_path / d / "film.tif") for d in ("a", "b")]
    assert main(["batch-qa", *films, "--cal", str(cal), "--outdir", str(tmp_path / "out")]) == 2
    assert "more than one film is called film" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


class TestLocalGamma:
    """--local gives what gamma_2d gives with a local dose criterion."""

    @staticmethod
    def _doses() -> tuple[np.ndarray, np.ndarray]:
        reference = np.tile(np.linspace(0.5, 5.0, 30), (30, 1))
        return reference, reference + 0.1  # 2 % of the maximum, up to 20 % of the local dose

    def _expected(self, local: bool) -> str:
        result = gamma_2d(*self._doses(), pixel_size_mm=5.0, dose_criteria_is_global=not local)
        return f"{result.pass_rate * 100:.1f}%"

    def _save(self, tmp_path: Path) -> list[str]:
        reference, measured = self._doses()
        np.save(tmp_path / "ref.npy", reference)
        np.save(tmp_path / "meas.npy", measured)
        return ["--measured", str(tmp_path / "meas.npy"), "--reference", str(tmp_path / "ref.npy"),
                "--pixel-size", "5"]

    @pytest.mark.parametrize("local", [False, True])
    def test_gamma(self, tmp_path: Path, capsys: pytest.CaptureFixture[str], local: bool) -> None:
        assert self._expected(True) != self._expected(False)
        assert main(["gamma", *self._save(tmp_path), *(["--local"] if local else [])]) == 0
        out = capsys.readouterr().out
        assert f"Gamma Analysis: 3%/3mm {'local' if local else 'global'}" in out
        assert f"Pass rate: {self._expected(local)}" in out

    @pytest.mark.parametrize("local", [False, True])
    def test_report(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local: bool) -> None:
        given = {}
        monkeypatch.setattr("chromadose.io.report.generate_report", lambda *a, **kw: given.update(kw))
        args = [*self._save(tmp_path), "-o", str(tmp_path / "report.pdf"), *(["--local"] if local else [])]
        assert main(["report", *args]) == 0
        gamma = given["gamma_result"]
        assert gamma.criteria == f"3%/3mm {'local' if local else 'global'}"
        assert f"{gamma.pass_rate * 100:.1f}%" == self._expected(local)

    @pytest.mark.skipif(not _HAS_PYDICOM, reason="pydicom not installed")
    @pytest.mark.parametrize("local", [False, True])
    def test_export_sr(self, tmp_path: Path, capsys: pytest.CaptureFixture[str], local: bool) -> None:
        from chromadose.io.dicom_sr import read_dicom_sr

        sr = str(tmp_path / "sr.dcm")
        args = [*self._save(tmp_path), "-o", sr, *(["--local"] if local else [])]
        assert main(["export-sr", *args]) == 0
        label = f"3%/3mm {'local' if local else 'global'}"
        assert f"Gamma {label}: {self._expected(local)} pass" in capsys.readouterr().out
        assert read_dicom_sr(sr)["Gamma criteria"] == label

    @pytest.mark.parametrize("local", [False, True])
    def test_batch_qa(self, tmp_path: Path, capsys: pytest.CaptureFixture[str], local: bool) -> None:
        reference, measured = self._doses()
        np.save(tmp_path / "ref.npy", reference)
        _write_calibration(tmp_path / "cal.json")
        _write_synthetic_film(tmp_path / "film.tif", measured)
        outdir = tmp_path / "out"
        assert main([
            "batch-qa", str(tmp_path / "film.tif"), "--cal", str(tmp_path / "cal.json"),
            "--ref", str(tmp_path / "ref.npy"), "--pixel-size", "5", "--outdir", str(outdir),
            *(["--local"] if local else []),
        ]) == 0
        label = f"3%/3mm {'local' if local else 'global'}"
        dose = np.load(outdir / "film_dose.npy")
        rate = gamma_2d(reference, dose, pixel_size_mm=5.0, dose_criteria_is_global=not local).pass_rate
        assert f"gamma {label}: {rate * 100:.1f}% pass" in capsys.readouterr().out


def _documented_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """The parser that main() builds, taken before it reads any arguments."""
    built: list[argparse.ArgumentParser] = []

    def capture(self: argparse.ArgumentParser, args: object = None, namespace: object = None) -> None:
        built.append(self)
        raise SystemExit(0)

    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", capture)
        with pytest.raises(SystemExit):
            main([])
    return built[0]


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(action.choices)


def _long_options(parser: argparse.ArgumentParser) -> set[str]:
    return {o for a in parser._actions for o in a.option_strings if o.startswith("--")} - {"--help"}


class TestCliDocs:
    """docs/cli.md against the parser, so that a new option can't be left out."""

    TEXT = (Path(__file__).parents[1] / "docs" / "cli.md").read_text(encoding="utf-8")

    def test_every_option_is_documented(self, monkeypatch: pytest.MonkeyPatch) -> None:
        parser = _documented_parser(monkeypatch)
        # Text before the first command (shared options) counts for every command.
        shared, *sections = re.split(r"^### `chromadose (?=[\w-]+`$)", self.TEXT, flags=re.M)
        by_command = {section.partition("`")[0]: section for section in sections}
        missing = sorted(_long_options(parser) - self._options_in(shared))
        for name, sub in _subcommands(parser).items():
            assert name in by_command, f"docs/cli.md has no section for {name}"
            documented = self._options_in(shared) | self._options_in(by_command[name])
            missing += sorted(f"{name} {option}" for option in _long_options(sub) - documented)
        assert not missing, f"not in docs/cli.md: {missing}"

    def test_every_example_parses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        commands = _subcommands(_documented_parser(monkeypatch))
        blocks = re.findall(r"^```bash\n(.*?)^```", self.TEXT, flags=re.M | re.S)
        assert len(blocks) >= len(commands)
        for block in blocks:
            program, name, *args = shlex.split(block.replace("\\\n", " "))
            assert program == "chromadose"
            commands[name].parse_args(args)  # SystemExit if the example is wrong

    @staticmethod
    def _options_in(text: str) -> set[str]:
        # Whole names: --lateral must not be found in --lateral-axis.
        return set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))


class TestUnusableDoseMaps:
    """Dose maps with NaN, no pixels or a third axis ended in a traceback or were taken as they came."""

    def test_export_sr_leaves_nan_out(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        pytest.importorskip("pydicom")
        from chromadose.io.dicom_sr import read_dicom_sr

        np.save(tmp_path / "d.npy", np.array([[1.0, 3.0], [np.nan, 2.0]]))
        out = tmp_path / "sr.dcm"
        assert main(["export-sr", "--measured", str(tmp_path / "d.npy"), "-o", str(out)]) == 0
        assert "1 of 4 pixels are NaN" in capsys.readouterr().err
        report = read_dicom_sr(out)
        assert report["Maximum dose"] == pytest.approx(3.0)
        assert report["Mean dose"] == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("command", "dose", "message"),
        [
            ("export-sr", np.full((2, 2), np.nan), "holds no dose"),
            ("export-sr", np.ones((2, 2, 2)), "must be a 2-D dose map"),
            ("export-sr", np.zeros((0, 5)), "is empty"),
            ("export-dicom", np.array([[1.0, np.nan]]), "NaN or infinite values, which RT Dose cannot store"),
            ("report", np.zeros((0, 5)), "is empty"),
        ],
    )
    def test_one_line_error(
        self, command: str, dose: np.ndarray, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        np.save(tmp_path / "d.npy", dose)
        option = "--dose" if command == "export-dicom" else "--measured"
        out = tmp_path / "out"
        assert main([command, option, str(tmp_path / "d.npy"), "-o", str(out)]) == 1
        err = capsys.readouterr().err
        assert err.startswith("Error:") and message in err and err.count("\n") == 1
        assert not out.exists()


class TestFileNames:
    def test_the_name_printed_is_the_file_written(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """NumPy adds .npy to a name without it; the message gave the name as typed."""
        dose = tmp_path / "d.npy"
        np.save(dose, np.ones((4, 4)))
        out, ref = tmp_path / "gamma", tmp_path / "ref.npy"
        args = ["gamma", "--measured", str(dose), "--reference", str(dose), "--pixel-size", "1"]
        assert main([*args, "-o", str(out), "--save-reference", str(ref)]) == 0
        printed = capsys.readouterr().out
        assert f"Gamma map saved to {out}.npy\n" in printed
        assert f"Reference saved to {ref}\n" in printed
        assert Path(f"{out}.npy").is_file() and ref.is_file()

    def test_a_folder_as_calibration_is_a_one_line_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        film = tmp_path / "f.tif"
        _write_uniform_film(film, 1.0)
        assert main(["solve", "--film", str(film), "--cal", str(tmp_path), "-o", str(tmp_path / "o.npy")]) == 1
        assert capsys.readouterr().err == f"Error: {tmp_path} is a folder, not a file\n"
