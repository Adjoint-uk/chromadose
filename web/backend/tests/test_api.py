"""End-to-end tests for the chromadose web API using FastAPI's TestClient."""

from __future__ import annotations

import json

import numpy as np
import pytest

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

    def test_export_rtdose_with_plan_stamps_beam(self, client) -> None:  # type: ignore[no-untyped-def]
        import io

        import pydicom

        resp = self._post_dose(
            client, data={"beam": "LLAT"}, files={"plan": ("p.dcm", self._plan(), "application/dicom")}
        )
        assert resp.status_code == 200, resp.text
        ds = pydicom.dcmread(io.BytesIO(resp.content))
        assert float(ds.GantryAngle) == 90.0
        assert float(ds.BeamLimitingDeviceAngle) == 45.0
        assert float(ds.PatientSupportAngle) == 10.0
        # By beam number too.
        resp = self._post_dose(
            client, data={"beam": "2"}, files={"plan": ("p.dcm", self._plan(), "application/dicom")}
        )
        assert float(pydicom.dcmread(io.BytesIO(resp.content)).GantryAngle) == 90.0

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
