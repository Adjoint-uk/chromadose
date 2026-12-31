"""End-to-end tests for the chromadose web API using FastAPI's TestClient."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
import tifffile

from .conftest import (
    HAS_PYDICOM,
    npy_bytes,
    rtplan_bytes,
    uniform_film_bytes,
)

# Doses used to build a synthetic calibration.
_CAL_DOSES = [0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0]


def _calibrate(client) -> dict:  # type: ignore[no-untyped-def]
    files = [
        ("films", (f"cal{i}.tif", uniform_film_bytes(d), "image/tiff"))
        for i, d in enumerate(_CAL_DOSES)
    ]
    resp = client.post(
        "/api/calibrate",
        data={"doses": ",".join(str(d) for d in _CAL_DOSES)},
        files=files,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestCalibrationWarnings:
    """The library's warnings about calibration films only reached the server log."""

    def test_none_for_good_films(self, client) -> None:  # type: ignore[no-untyped-def]
        assert _calibrate(client)["warnings"] == []

    def test_doses_in_the_wrong_order(self, client) -> None:  # type: ignore[no-untyped-def]
        films = [("films", (f"{d}.tif", uniform_film_bytes(d), "image/tiff")) for d in (0.0, 1.0, 2.0, 4.0)]
        resp = client.post("/api/calibrate", data={"doses": "0,2,1,4"}, files=films)
        assert resp.status_code == 200, resp.text
        notes = resp.json()["warnings"]
        assert len(notes) == 1 and "2 Gy film is not darker than the 1 Gy film" in notes[0]

    def test_a_film_is_named_by_its_dose(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import tifffile

        films = [uniform_film_bytes(d) for d in (0.0, 1.0, 2.0, 4.0)]
        buffer = io.BytesIO()
        tifffile.imwrite(
            buffer, tifffile.imread(io.BytesIO(films[2])), photometric="rgb",
            resolution=(150, 75), resolutionunit="INCH",
        )
        films[2] = buffer.getvalue()
        resp = client.post(
            "/api/calibrate", data={"doses": "0,1,2,4"},
            files=[("films", (f"{i}.tif", f, "image/tiff")) for i, f in enumerate(films)],
        )
        notes = resp.json()["warnings"]
        assert len(notes) == 1 and notes[0].startswith("The 2 Gy film was scanned at 150 x 75")


class TestMeta:
    def test_health(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "micke" in body["methods"]


class TestDosimetry:
    def test_calibrate_then_solve(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        assert "fit_params" in cal and "red" in cal["fit_params"]

        from .conftest import film_bytes

        dose_grid = np.broadcast_to(np.linspace(0, 5, 16), (16, 16)).copy()
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", film_bytes(dose_grid), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["method"]
        assert body["shape"] == [16, 16]
        # The film fixture carries no resolution tag, so the scale is a flagged guess.
        assert body["dpi_assumed"] is True
        assert body["pixel_size_mm"] == pytest.approx(25.4 / 72)
        assert body["max_dose_gy"] == pytest.approx(5.0, abs=0.2)
        assert body["preview_png"].startswith("data:image/png;base64,")
        assert body["dose_npy_b64"]

    @pytest.mark.parametrize(("dose", "warned"), [(9.0, False), (40.0, True)])
    def test_solve_reports_film_above_the_calibration(self, client, dose, warned) -> None:  # type: ignore[no-untyped-def]
        """The highest calibration dose here is 9 Gy, so 40 Gy reads 13.5 Gy: that must be said."""
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", uniform_film_bytes(dose), "image/tiff"),
                "calibration": ("cal.json", json.dumps(_calibrate(client)).encode(), "application/json"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert any("highest calibration dose, 9 Gy" in w for w in resp.json()["warnings"]) == warned

    @pytest.mark.parametrize(("pixel", "warned"), [(0.5, False), (0.0, True)])
    def test_solve_reports_film_too_dark_for_the_curves(self, client, pixel, warned) -> None:  # type: ignore[no-untyped-def]
        """Black film reads 0 Gy, which looks like no dose: that must be said."""
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, np.full((16, 16, 3), pixel, dtype=np.float32), photometric="rgb")
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", buffer.getvalue(), "image/tiff"),
                "calibration": ("cal.json", json.dumps(_calibrate(client)).encode(), "application/json"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert any("too dark for the calibration curves" in w for w in resp.json()["warnings"]) == warned

    @pytest.mark.parametrize("grey", [False, True])
    def test_solve_reports_a_greyscale_film(self, client, grey) -> None:  # type: ignore[no-untyped-def]
        """The calibration is from colour scans, so a greyscale film reads a plausible wrong dose."""
        film = uniform_film_bytes(3.0)
        if grey:
            buffer = io.BytesIO()
            tifffile.imwrite(buffer, tifffile.imread(io.BytesIO(film))[..., 0], photometric="minisblack")
            film = buffer.getvalue()
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", film, "image/tiff"),
                "calibration": ("cal.json", json.dumps(_calibrate(client)).encode(), "application/json"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert any("greyscale scan" in w for w in resp.json()["warnings"]) == grey

    def test_solve_reports_a_scan_with_uneven_resolution(self, client) -> None:  # type: ignore[no-untyped-def]
        """One pixel size is used both ways, so distances down such a film are wrong: that must be said."""
        buffer = io.BytesIO()
        film = np.full((16, 16, 3), 0.5, dtype=np.float32)
        tifffile.imwrite(buffer, film, photometric="rgb", resolution=(150, 75), resolutionunit="INCH")
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", buffer.getvalue(), "image/tiff"),
                "calibration": ("cal.json", json.dumps(_calibrate(client)).encode(), "application/json"),
            },
        )
        assert resp.status_code == 200, resp.text
        notes = [w for w in resp.json()["warnings"] if "not square" in w]
        assert len(notes) == 1 and notes[0].startswith("The film was scanned at 150 x 75")

    def test_solve_rejects_unknown_method(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        resp = client.post(
            "/api/solve",
            data={"method": "bogus"},
            files={
                "film": ("film.tif", uniform_film_bytes(2.0), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
            },
        )
        assert resp.status_code == 422

    def test_gamma(self, client) -> None:  # type: ignore[no-untyped-def]
        ref = np.ones((20, 20)) * 2.0
        meas = ref + 0.01
        resp = client.post(
            "/api/gamma",
            data={"criteria": "3/3", "pixel_size_mm": "0.353"},
            files={
                "measured": ("m.npy", npy_bytes(meas), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(ref), "application/octet-stream"),
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["pass_rate_pct"] > 95.0
        assert body["points_evaluated"] > 0

    def test_gamma_shape_mismatch(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = client.post(
            "/api/gamma",
            data={"pixel_size_mm": "0.353"},
            files={
                "measured": ("m.npy", npy_bytes(np.ones((10, 10))), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(np.ones((12, 12))), "application/octet-stream"),
            },
        )
        assert resp.status_code == 422

    def test_gamma_bad_criteria(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = client.post(
            "/api/gamma",
            data={"criteria": "3", "pixel_size_mm": "0.353"},
            files={
                "measured": ("m.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream"),
            },
        )
        assert resp.status_code == 422

    def test_gamma_invalid_npy(self, client) -> None:  # type: ignore[no-untyped-def]
        """A garbage upload is a clean 422, not an unhandled 500."""
        resp = client.post(
            "/api/gamma",
            data={"pixel_size_mm": "0.353"},
            files={
                "measured": ("m.npy", b"not a npy file", "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream"),
            },
        )
        assert resp.status_code == 422

    @pytest.mark.parametrize("path", ["/api/gamma", "/api/export/sr", "/api/export/rtdose"])
    def test_pixel_size_is_required(self, client, path) -> None:  # type: ignore[no-untyped-def]
        """No silent 1 mm default: the scale changes gamma's DTA and the DICOM spacing."""
        arr = ("a.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream")
        files = {"dose": arr} if path.endswith("rtdose") else {"measured": arr, "reference": arr}
        resp = client.post(path, files=files)
        assert resp.status_code == 422
        assert "pixel_size_mm" in resp.text

    def test_gamma_nonpositive_pixel_size(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = client.post(
            "/api/gamma",
            data={"pixel_size_mm": "0"},
            files={
                "measured": ("m.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(np.ones((8, 8))), "application/octet-stream"),
            },
        )
        assert resp.status_code == 422


@pytest.mark.skipif(not HAS_PYDICOM, reason="pydicom not installed")
class TestDicom:
    def test_plan_geometry(self, client) -> None:  # type: ignore[no-untyped-def]
        plan = rtplan_bytes([
            {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
            {"number": 2, "name": "LLAT", "gantry": 90.0, "collimator": 45.0, "couch": 10.0},
        ])
        resp = client.post(
            "/api/plan-geometry",
            files={"rtplan": ("plan.dcm", plan, "application/dicom")},
        )
        assert resp.status_code == 200, resp.text
        beams = resp.json()["beams"]
        assert len(beams) == 2
        assert beams[1]["gantry_angle"] == 90.0
        assert beams[1]["beam_name"] == "LLAT"

    def test_export_rtdose(self, client) -> None:  # type: ignore[no-untyped-def]
        dose = np.linspace(0, 5, 400).reshape(20, 20)
        resp = client.post(
            "/api/export/rtdose",
            data={"pixel_size_mm": "0.353"},
            files={"dose": ("dose.npy", npy_bytes(dose), "application/octet-stream")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/dicom"
        # DICOM files carry the "DICM" magic at byte offset 128.
        assert resp.content[128:132] == b"DICM"

    def test_solve_reports_scale_from_tiff(self, client) -> None:  # type: ignore[no-untyped-def]
        from .conftest import film_bytes

        cal = _calibrate(client)
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", film_bytes(np.full((16, 16), 2.0), dpi=150), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
            },
        )
        body = resp.json()
        assert body["dpi_assumed"] is False
        assert body["pixel_size_mm"] == pytest.approx(25.4 / 150)

    def test_export_sr(self, client) -> None:  # type: ignore[no-untyped-def]
        meas = np.ones((20, 20)) * 2.01
        ref = np.ones((20, 20)) * 2.0
        resp = client.post(
            "/api/export/sr",
            data={"criteria": "3/3", "method": "micke", "pixel_size_mm": "0.353"},
            files={
                "measured": ("m.npy", npy_bytes(meas), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(ref), "application/octet-stream"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.content[128:132] == b"DICM"

    def _plan(self) -> bytes:
        return rtplan_bytes([
            {"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0},
            {"number": 2, "name": "LLAT", "gantry": 90.0, "collimator": 45.0, "couch": 10.0},
        ])

    def _post_dose(self, client, **extra):  # type: ignore[no-untyped-def]
        files = {"dose": ("dose.npy", npy_bytes(np.linspace(0, 5, 400).reshape(20, 20)), "x")}
        data = {"pixel_size_mm": "0.353", "patient_name": "A", "patient_id": "1", "plan_label": "p"}
        data.update(extra.pop("data", {}))
        files.update(extra.pop("files", {}))
        return client.post("/api/export/rtdose", data=data, files=files)

    def _post_sr(self, client, **extra):  # type: ignore[no-untyped-def]
        files = {"measured": ("m.npy", npy_bytes(np.ones((20, 20)) * 2.0), "x")}
        data = {"pixel_size_mm": "0.353"}
        data.update(extra.pop("data", {}))
        files.update(extra.pop("files", {}))
        return client.post("/api/export/sr", data=data, files=files)

    def test_export_rtdose_names_the_beam(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        resp = self._post_dose(
            client, data={"beam": "LLAT"}, files={"plan": ("p.dcm", self._plan(), "application/dicom")}
        )
        assert resp.status_code == 200, resp.text
        ds = pydicom.dcmread(io.BytesIO(resp.content))
        assert "GantryAngle" not in ds  # not part of RT Dose
        assert self._beam_numbers(ds) == [2]
        # By beam number too.
        resp = self._post_dose(
            client, data={"beam": "2"}, files={"plan": ("p.dcm", self._plan(), "application/dicom")}
        )
        assert self._beam_numbers(pydicom.dcmread(io.BytesIO(resp.content))) == [2]

    @staticmethod
    def _beam_numbers(ds) -> list[int]:  # type: ignore[no-untyped-def]
        assert ds.DoseSummationType == "BEAM"
        group = ds.ReferencedRTPlanSequence[0].ReferencedFractionGroupSequence[0]
        assert group.ReferencedFractionGroupNumber == 1
        return [int(b.ReferencedBeamNumber) for b in group.ReferencedBeamSequence]

    def test_export_rtdose_beam_without_fraction_group_422(self, client) -> None:  # type: ignore[no-untyped-def]
        plan = rtplan_bytes(
            [{"number": 1, "name": "AP", "gantry": 0.0, "collimator": 0.0, "couch": 0.0, "group": None}]
        )
        resp = self._post_dose(client, data={"beam": "1"}, files={"plan": ("p.dcm", plan, "application/dicom")})
        assert resp.status_code == 422
        assert "fraction group" in resp.json()["detail"]

    def test_export_rtdose_with_plan_references_plan(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        plan = self._plan()
        plan_ds = pydicom.dcmread(io.BytesIO(plan))
        resp = self._post_dose(client, files={"plan": ("p.dcm", plan, "application/dicom")})
        assert resp.status_code == 200, resp.text
        ds = pydicom.dcmread(io.BytesIO(resp.content))
        ref = ds.ReferencedRTPlanSequence[0]
        assert ref.ReferencedSOPInstanceUID == plan_ds.SOPInstanceUID
        assert ref.ReferencedSOPClassUID == plan_ds.SOPClassUID
        # No beam chosen: the dose is of the whole plan.
        assert ds.DoseSummationType == "PLAN"
        assert "ReferencedFractionGroupSequence" not in ref

    def test_export_rtdose_without_plan_has_no_plan_reference(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        resp = self._post_dose(client)
        assert resp.status_code == 200, resp.text
        assert "ReferencedRTPlanSequence" not in pydicom.dcmread(io.BytesIO(resp.content))

    def test_export_rtdose_invalid_plan_422(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = self._post_dose(client, files={"plan": ("p.dcm", b"not a dicom file", "application/dicom")})
        assert resp.status_code == 422
        assert resp.json()["detail"]

    def test_export_sr_with_plan_stamps_beam(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        resp = self._post_sr(
            client, data={"beam": "LLAT"}, files={"plan": ("p.dcm", self._plan(), "application/dicom")}
        )
        assert resp.status_code == 200, resp.text
        ds = pydicom.dcmread(io.BytesIO(resp.content))

        def values(items):  # type: ignore[no-untyped-def]
            for it in items:
                if hasattr(it, "MeasuredValueSequence"):
                    yield float(it.MeasuredValueSequence[0].NumericValue)
                yield from values(getattr(it, "ContentSequence", []))

        vals = list(values(ds.ContentSequence))
        assert {90.0, 45.0, 10.0} <= set(vals)

    def test_export_without_plan_unchanged(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        # No plan: no geometry attributes in the dose file; a stray beam is ignored.
        resp = self._post_dose(client, data={"beam": "LLAT"})
        assert resp.status_code == 200
        ds = pydicom.dcmread(io.BytesIO(resp.content))
        assert "GantryAngle" not in ds
        assert "BeamName" not in ds

    def test_export_unknown_beam_422(self, client) -> None:  # type: ignore[no-untyped-def]
        plan = {"plan": ("p.dcm", self._plan(), "application/dicom")}
        for resp in (
            self._post_dose(client, data={"beam": "NOPE"}, files=plan),
            self._post_sr(client, data={"beam": "NOPE"}, files=plan),
        ):
            assert resp.status_code == 422
            assert "AP" in resp.json()["detail"] and "LLAT" in resp.json()["detail"]

    def test_export_garbage_plan_422(self, client) -> None:  # type: ignore[no-untyped-def]
        plan = {"plan": ("p.dcm", b"not a dicom file" * 20, "application/dicom")}
        for resp in (self._post_dose(client, files=plan), self._post_sr(client, files=plan)):
            assert resp.status_code == 422
            assert "RT Plan" in resp.json()["detail"]

    def test_plan_geometry_garbage_422(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = client.post(
            "/api/plan-geometry",
            files={"rtplan": ("p.dcm", b"not a dicom file" * 20, "application/dicom")},
        )
        assert resp.status_code == 422
        assert "RT Plan" in resp.json()["detail"]

    def test_beam_number_wins_over_a_beam_named_after_it(self, client) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        plan = rtplan_bytes([
            {"number": 1, "name": "2", "gantry": 10.0, "collimator": 0.0, "couch": 0.0},
            {"number": 2, "name": "LAT", "gantry": 90.0, "collimator": 0.0, "couch": 0.0},
        ])
        resp = self._post_dose(
            client, data={"beam": "2"}, files={"plan": ("p.dcm", plan, "application/dicom")}
        )
        assert resp.status_code == 200, resp.text
        assert self._beam_numbers(pydicom.dcmread(io.BytesIO(resp.content))) == [2]


class TestReport:
    def test_report_pdf(self, client) -> None:  # type: ignore[no-untyped-def]
        dose = np.ones((20, 20)) * 2.0
        resp = client.post(
            "/api/report",
            data={"title": "Test QA"},
            files={"measured": ("m.npy", npy_bytes(dose), "application/octet-stream")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.content[:4] == b"%PDF"

    def test_report_empty_reference_is_ignored(self, client) -> None:  # type: ignore[no-untyped-def]
        """An empty reference file field is treated as 'no reference', not an error."""
        dose = np.ones((20, 20)) * 2.0
        resp = client.post(
            "/api/report",
            files={
                "measured": ("m.npy", npy_bytes(dose), "application/octet-stream"),
                "reference": ("", b"", "application/octet-stream"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.content[:4] == b"%PDF"

    def _shifted_pair(self) -> tuple[np.ndarray, np.ndarray]:
        """A reference and a 4-pixel-shifted measurement whose pass rate depends on pixel size."""
        y, x = np.mgrid[0:60, 0:60]
        ref = 2.0 * np.exp(-((x - 30.0) ** 2 + (y - 30.0) ** 2) / 50.0)
        meas = np.roll(ref, 4, axis=1)
        return ref, meas

    def test_report_gamma_matches_compare_step(self, client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        """The PDF's gamma uses the caller's criteria and pixel size, like /api/gamma."""
        import chromadose.io.report as report_mod

        captured: dict = {}

        def fake_generate_report(out, dose_map, *, gamma_result=None, **kwargs):  # type: ignore[no-untyped-def]
            captured["gamma"] = gamma_result
            out.write_bytes(b"%PDF-1.4 stub")

        monkeypatch.setattr(report_mod, "generate_report", fake_generate_report)
        ref, meas = self._shifted_pair()
        common = {"criteria": "2/1", "threshold": "10", "pixel_size_mm": "0.353"}
        files = {
            "measured": ("m.npy", npy_bytes(meas), "application/octet-stream"),
            "reference": ("r.npy", npy_bytes(ref), "application/octet-stream"),
        }
        resp = client.post("/api/report", data=common, files=files)
        assert resp.status_code == 200, resp.text
        files = {
            "measured": ("m.npy", npy_bytes(meas), "application/octet-stream"),
            "reference": ("r.npy", npy_bytes(ref), "application/octet-stream"),
        }
        gamma = client.post("/api/gamma", data=common, files=files).json()
        assert captured["gamma"].criteria == gamma["criteria"]
        assert captured["gamma"].pass_rate == pytest.approx(gamma["pass_rate"])
        assert gamma["pass_rate"] < 1.0  # the case is sensitive to pixel size

    def test_report_with_reference_requires_pixel_size(self, client) -> None:  # type: ignore[no-untyped-def]
        ref, meas = self._shifted_pair()
        resp = client.post(
            "/api/report",
            files={
                "measured": ("m.npy", npy_bytes(meas), "application/octet-stream"),
                "reference": ("r.npy", npy_bytes(ref), "application/octet-stream"),
            },
        )
        assert resp.status_code == 422
        assert "pixel_size_mm" in resp.text


@pytest.mark.skipif(not HAS_PYDICOM, reason="pydicom not installed")
class TestReference:
    """A DICOM RT Dose becomes a reference on the measured dose's grid."""

    def _dose(self, tmp_path, volume, spacing=1.0) -> bytes:  # type: ignore[no-untyped-def]
        from chromadose.io.dicom import save_dicom_dose

        path = tmp_path / "dose.dcm"
        save_dicom_dose(
            volume, path, pixel_spacing_mm=(spacing, spacing), slice_spacing_mm=spacing,
            origin_mm=(10.0, 20.0, 30.0),
        )
        return path.read_bytes()

    def _post(self, client, measured, dose, **fields):  # type: ignore[no-untyped-def]
        return client.post(
            "/api/reference",
            files={
                "measured": ("m.npy", npy_bytes(measured), "application/octet-stream"),
                "dose": ("d.dcm", dose, "application/dicom"),
            },
            data={"pixel_size_mm": "1.0", **fields},
        )

    def _volume(self) -> np.ndarray:
        z, y, x = np.meshgrid(np.arange(21.0), np.arange(15.0), np.arange(25.0), indexing="ij")
        return 1.0 + 0.05 * z + 0.1 * y + 0.02 * x

    def test_plane_of_a_volume_reaches_gamma(self, client, tmp_path) -> None:  # type: ignore[no-untyped-def]
        volume = self._volume()
        film = volume[::-1, 4, :]  # coronal, y = 20 + 4 mm, head at the top
        resp = self._post(
            client, film, self._dose(tmp_path, volume), plane="coronal", position_mm="24"
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["source"] == "coronal plane at 24 mm"
        assert body["shift"] is None
        ref = base64.b64decode(body["reference_npy_b64"])
        np.testing.assert_allclose(np.load(io.BytesIO(ref)), film, atol=1e-6)
        gamma = client.post(
            "/api/gamma",
            files={
                "measured": ("m.npy", npy_bytes(film), "application/octet-stream"),
                "reference": ("r.npy", ref, "application/octet-stream"),
            },
            data={"criteria": "1/1", "pixel_size_mm": "1.0"},
        )
        assert gamma.json()["pass_rate"] == 1.0

    def test_volume_without_a_plane_says_which_slice(self, client, tmp_path) -> None:  # type: ignore[no-untyped-def]
        volume = self._volume()
        body = self._post(client, volume[-1], self._dose(tmp_path, volume)).json()
        assert body["source"] == "slice 21 of 21 at 50 mm"
        assert "highest dose" in body["warnings"][0]
        assert any("same centre" in w for w in body["warnings"])

    def test_align_moves_the_dose_onto_the_film(self, client, tmp_path) -> None:  # type: ignore[no-untyped-def]
        y, x = np.mgrid[0:60, 0:60] - 29.5
        plane = 2.0 * np.exp(-((x / 12) ** 4) - (y / 9) ** 4)
        film = 2.0 * np.exp(-(((x - 3) / 12) ** 4) - ((y + 2) / 9) ** 4)
        body = self._post(
            client, film, self._dose(tmp_path, plane[None]), align_mm="8"
        ).json()
        assert body["shift"]["dx_mm"] == pytest.approx(3.0, abs=0.1)
        assert body["shift"]["dy_mm"] == pytest.approx(-2.0, abs=0.1)
        assert not body["warnings"]

    @pytest.mark.parametrize(
        ("fields", "text"),
        [
            ({"plane": "coronal"}, "go together"),
            ({"position_mm": "3"}, "go together"),
            ({"plane": "oblique", "position_mm": "3"}, "plane must be"),
            ({"plane": "axial", "position_mm": "500"}, "outside the dose grid"),
            ({"align_mm": "0"}, "align_mm"),
            ({"pixel_size_mm": "0"}, "pixel_size_mm"),
        ],
    )
    def test_bad_input_422(self, client, tmp_path, fields, text) -> None:  # type: ignore[no-untyped-def]
        resp = self._post(client, np.ones((5, 5)), self._dose(tmp_path, self._volume()), **fields)
        assert resp.status_code == 422
        assert text in resp.json()["detail"]

    def test_not_dicom_422(self, client) -> None:  # type: ignore[no-untyped-def]
        resp = self._post(client, np.ones((5, 5)), b"not dicom")
        assert resp.status_code == 422
        assert "Invalid RT Dose upload" in resp.json()["detail"]


class TestWrongFiles:
    """A wrong upload is a 422 with a readable message, never a 500."""

    @pytest.mark.parametrize("payload", [b"II*\x00\xc2\xff", b"[1]", b"{}"])
    def test_calibration(self, client, payload: bytes) -> None:  # type: ignore[no-untyped-def]
        response = client.post(
            "/api/solve", files={"film": ("f.tif", uniform_film_bytes(2.0)), "calibration": ("c.json", payload)}
        )
        assert response.status_code == 422
        assert "calibration" in response.json()["detail"]
        assert "/tmp" not in response.json()["detail"]

    def test_calibration_coefficient_not_a_number(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        cal["fit_params"]["red"]["r"] = float("nan")
        response = client.post(
            "/api/solve",
            files={"film": ("f.tif", uniform_film_bytes(2.0)), "calibration": ("c.json", json.dumps(cal))},
        )
        assert response.status_code == 422
        assert "red r is nan" in response.json()["detail"]

    @pytest.mark.parametrize("smoothing", ["inf", "1e9"])
    def test_smoothing_longer_than_the_film(self, client, smoothing: str) -> None:  # type: ignore[no-untyped-def]
        response = client.post(
            "/api/solve",
            data={"method": "smoothed", "smoothing_mm": smoothing},
            files={
                "film": ("f.tif", uniform_film_bytes(2.0)),
                "calibration": ("c.json", json.dumps(_calibrate(client))),
            },
        )
        assert response.status_code == 422
        assert "longer than the film" in response.json()["detail"]

    def test_fit_that_does_not_converge(self, client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        def fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError("Calibration curve fit failed to converge")

        monkeypatch.setattr("chromadose.calibration.calibration.fit_all_channels", fail)
        response = client.post(
            "/api/calibrate",
            data={"doses": "0 2 4"},
            files=[("films", (f"{d}.tif", uniform_film_bytes(d), "image/tiff")) for d in (0, 2, 4)],
        )
        assert response.status_code == 422
        assert "converge" in response.json()["detail"]


class TestOddDoseMaps:
    def _post(self, client, url: str, measured: bytes, reference: bytes):  # type: ignore[no-untyped-def]
        return client.post(
            url, data={"pixel_size_mm": "1"},
            files={"measured": ("m.npy", measured), "reference": ("r.npy", reference)},
        )

    def test_gamma_says_why_nothing_was_evaluated(self, client) -> None:  # type: ignore[no-untyped-def]
        dose = npy_bytes(np.ones((10, 10)))
        body = self._post(client, "/api/gamma", dose, npy_bytes(np.zeros((10, 10)))).json()
        assert body["points_evaluated"] == 0
        assert ["Gamma evaluated no points" in w for w in body["warnings"]] == [True]
        assert self._post(client, "/api/gamma", dose, dose).json()["warnings"] == []

    def test_unusable_arrays_are_422(self, client) -> None:  # type: ignore[no-untyped-def]
        def raw(array: np.ndarray) -> bytes:
            buffer = io.BytesIO()
            np.save(buffer, array)
            return buffer.getvalue()

        archive = io.BytesIO()
        np.savez(archive, dose=np.ones((3, 3)))
        for payload, text in (
            (raw(np.zeros((0, 3))), "empty"),
            (raw(np.ones((3, 3), dtype=complex)), "real numbers"),
            (archive.getvalue(), ".npz archive"),
        ):
            response = self._post(client, "/api/gamma", payload, npy_bytes(np.ones((3, 3))))
            assert response.status_code == 422
            assert text in response.json()["detail"]

    @pytest.mark.skipif(not HAS_PYDICOM, reason="pydicom not installed")
    def test_sr_leaves_nan_out_of_the_statistics(self, client) -> None:  # type: ignore[no-untyped-def]
        import pydicom

        dose = np.full((10, 10), 2.0)
        dose[0, 0] = np.nan
        response = client.post(
            "/api/export/sr", data={"pixel_size_mm": "1"},
            files={"measured": ("m.npy", npy_bytes(dose))},
        )
        assert response.status_code == 200
        text = str(pydicom.dcmread(io.BytesIO(response.content)))
        assert "nan" not in text.lower()
        nothing = client.post(
            "/api/export/sr", data={"pixel_size_mm": "1"},
            files={"measured": ("m.npy", npy_bytes(dose * np.nan))},
        )
        assert nothing.status_code == 422
        assert "holds no dose" in nothing.json()["detail"]
