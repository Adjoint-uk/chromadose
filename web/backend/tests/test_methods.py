"""Tests for the newer solvers, lateral correction and the upload cap."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from chromadose.calibration.lateral import LateralCorrection
from fastapi.testclient import TestClient

from app.limits import UploadLimitMiddleware
from app.main import create_app

from .conftest import _BLUE, _GREEN, _RED, film_bytes, uniform_film_bytes
from .test_api import _calibrate

_PARAMS = (_RED, _GREEN, _BLUE)


def _dose(body: dict) -> np.ndarray:  # type: ignore[type-arg]
    return np.load(io.BytesIO(base64.b64decode(body["dose_npy_b64"])))


def _solve(client, film: bytes, cal: dict, **data) -> dict:  # type: ignore[no-untyped-def,type-arg]
    files = {
        "film": ("film.tif", film, "image/tiff"),
        "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
    }
    lateral = data.pop("lateral", None)
    if lateral is not None:
        files["lateral"] = ("lateral.json", lateral, "application/json")
    resp = client.post("/api/solve", data=data, files=files)
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestHealthMethods:
    def test_lists_new_methods_with_validation_status(self, client) -> None:  # type: ignore[no-untyped-def]
        body = client.get("/api/health").json()
        assert body["methods"] == ["micke", "mayer", "weighted", "smoothed"]
        info = {m["name"]: m for m in body["method_info"]}
        assert info["micke"]["validated"] is True
        assert info["weighted"]["validated"] is True
        assert info["smoothed"]["validated"] is False
        assert "not yet validated" in info["smoothed"]["description"]
        assert body["max_upload_mb"] == pytest.approx(100.0)


class TestNewSolvers:
    @pytest.mark.parametrize("method", ["micke", "mayer", "weighted", "smoothed"])
    def test_recovers_dose_gradient(self, client, method: str) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        grid = np.broadcast_to(np.linspace(0.5, 5, 24), (24, 24)).copy()
        body = _solve(client, film_bytes(grid, dpi=150), cal, method=method)
        assert body["method"] == method
        assert body["shape"] == [24, 24]
        np.testing.assert_allclose(_dose(body), grid, rtol=0.03, atol=0.03)
        assert body["validated"] is (method != "smoothed")
        assert body["lateral_corrected"] is False

    def test_smoothed_warns_it_is_experimental(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        body = _solve(client, uniform_film_bytes(2.0), cal, method="smoothed", smoothing_mm="2.5")
        assert any("not yet validated" in w for w in body["warnings"])
        # The fixture film has no dpi, so the library's assumed-dpi warning comes through too.
        assert any("resolution" in w for w in body["warnings"])

    def test_validated_method_has_no_experimental_warning(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        body = _solve(client, film_bytes(np.full((8, 8), 2.0), dpi=150), cal, method="weighted")
        assert body["warnings"] == []

    @pytest.mark.parametrize("bad", ["0", "-1"])
    def test_smoothing_must_be_positive(self, client, bad: str) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        resp = client.post(
            "/api/solve",
            data={"method": "smoothed", "smoothing_mm": bad},
            files={
                "film": ("film.tif", uniform_film_bytes(2.0), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
            },
        )
        assert resp.status_code == 422


# Lateral scanner response: the scanner reads p(x) = (p_centre - A(x)) / B(x),
# strongest in blue (Lewis & Chan 2015 affine model).
_POS = np.arange(-90.0, 91.0, 30.0)
_A = np.array([0.002, 0.003, 0.004])
_B = np.array([-0.03, -0.05, -0.08])


def _ab(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(x) / 100.0
    return _A[k] * u**2, 1.0 + _B[k] * u**2


def _lateral_json() -> bytes:
    doses = (0.0, 2.0, 5.0, 9.0)
    pv = np.empty((len(doses), _POS.size, 3))
    for i, d in enumerate(doses):
        for k, fp in enumerate(_PARAMS):
            a, b = _ab(_POS, k)
            pv[i, :, k] = (float(fp.pixel(np.array(d))) - a) / b
    return json.dumps(LateralCorrection.fit(_POS, pv).to_dict()).encode()


def _distorted_film(dose: float, cols: int = 19, dpi: float = 2.54) -> bytes:
    """A uniform film 180 mm wide (10 mm pixels), centred on the bed, as the scanner reads it."""
    import tifffile

    x = (np.arange(cols) - (cols - 1) / 2) * 25.4 / dpi
    chans = []
    for k, fp in enumerate(_PARAMS):
        a, b = _ab(x, k)
        row = (float(fp.pixel(np.array(dose))) - a) / b
        chans.append(np.broadcast_to(row, (4, cols)))
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer, np.stack(chans, axis=-1).astype(np.float32), photometric="rgb",
        resolution=(dpi, dpi), resolutionunit="INCH",
    )
    return buffer.getvalue()


class TestLateral:
    def test_correction_removes_edge_error(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        film = _distorted_film(3.0)
        plain = _dose(_solve(client, film, cal, method="micke"))
        body = _solve(client, film, cal, method="micke", lateral=_lateral_json())
        fixed = _dose(body)
        assert body["lateral_corrected"] is True
        assert np.max(np.abs(plain - 3.0)) > 0.05
        assert np.max(np.abs(fixed - 3.0)) < 0.02

    def test_origin_outside_range_is_reported(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        body = _solve(
            client, _distorted_film(3.0), cal, method="micke",
            lateral=_lateral_json(), lateral_origin_mm="-150",
        )
        assert any("lateral correction was measured over" in w for w in body["warnings"])

    @pytest.mark.parametrize(
        "payload", [b"not json", b'{"format": "something-else"}', b'{"format": "x"']
    )
    def test_bad_lateral_file_is_422(self, client, payload: bytes) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        resp = client.post(
            "/api/solve",
            data={"method": "micke"},
            files={
                "film": ("film.tif", uniform_film_bytes(2.0), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
                "lateral": ("lateral.json", payload, "application/json"),
            },
        )
        assert resp.status_code == 422

    def test_bad_axis_is_422(self, client) -> None:  # type: ignore[no-untyped-def]
        cal = _calibrate(client)
        resp = client.post(
            "/api/solve",
            data={"method": "micke", "lateral_axis": "2"},
            files={
                "film": ("film.tif", _distorted_film(2.0), "image/tiff"),
                "calibration": ("cal.json", json.dumps(cal).encode(), "application/json"),
                "lateral": ("lateral.json", _lateral_json(), "application/json"),
            },
        )
        assert resp.status_code == 422

    def test_calibrate_with_lateral(self, client) -> None:  # type: ignore[no-untyped-def]
        doses = [0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 9.0]
        files = [
            ("films", (f"cal{i}.tif", _distorted_film(d), "image/tiff"))
            for i, d in enumerate(doses)
        ]
        files.append(("lateral", ("lateral.json", _lateral_json(), "application/json")))
        resp = client.post(
            "/api/calibrate", data={"doses": ",".join(map(str, doses))}, files=files
        )
        assert resp.status_code == 200, resp.text
        red = resp.json()["fit_params"]["red"]
        assert red["r"] == pytest.approx(_RED.r, rel=0.02)


class TestUploadLimit:
    def _small_client(self, limit: int) -> TestClient:
        app = create_app()
        # Rebuild the stack with a tiny cap; the env-var path is tested below.
        app.user_middleware = [
            m if m.cls is not UploadLimitMiddleware else type(m)(UploadLimitMiddleware, max_bytes=limit)
            for m in app.user_middleware
        ]
        app.middleware_stack = None
        return TestClient(app)

    def test_content_length_over_cap_is_413(self) -> None:
        client = self._small_client(1000)
        resp = client.post(
            "/api/gamma",
            data={"pixel_size_mm": "1"},
            files={"measured": ("m.npy", b"x" * 5000, "application/octet-stream")},
        )
        assert resp.status_code == 413
        assert "limit" in resp.json()["detail"]

    def test_chunked_body_over_cap_is_413(self) -> None:
        client = self._small_client(1000)

        def body():  # type: ignore[no-untyped-def]
            for _ in range(10):
                yield b"y" * 500

        resp = client.post(
            "/api/gamma", content=body(),
            headers={"content-type": "multipart/form-data; boundary=zzz"},
        )
        assert resp.status_code == 413

    def test_small_request_passes(self) -> None:
        client = self._small_client(10_000)
        assert client.get("/api/health").status_code == 200

    def test_env_var_sets_cap(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.setenv("CHROMADOSE_MAX_UPLOAD_MB", "0.001")
        client = TestClient(create_app())
        assert client.get("/api/health").json()["max_upload_mb"] == pytest.approx(0.001)
        resp = client.post(
            "/api/gamma",
            data={"pixel_size_mm": "1"},
            files={"measured": ("m.npy", b"x" * 5000, "application/octet-stream")},
        )
        assert resp.status_code == 413
