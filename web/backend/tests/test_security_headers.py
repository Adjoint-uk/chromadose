"""Every response carries the security headers."""

from __future__ import annotations

import pytest

from app.security_headers import SECURITY_HEADERS

from .conftest import uniform_film_bytes


def _assert_headers(resp) -> None:  # type: ignore[no-untyped-def]
    for name, value in SECURITY_HEADERS:
        assert resp.headers[name.decode()] == value.decode()
    csp = resp.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert resp.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize("path", ["/", "/app.js", "/styles.css", "/api/health", "/openapi.json"])
def test_get_responses(client, path) -> None:  # type: ignore[no-untyped-def]
    resp = client.get(path)
    assert resp.status_code == 200
    _assert_headers(resp)


def test_404(client) -> None:  # type: ignore[no-untyped-def]
    resp = client.get("/api/nope")
    assert resp.status_code == 404
    _assert_headers(resp)


def test_validation_error(client) -> None:  # type: ignore[no-untyped-def]
    resp = client.post("/api/calibrate", data={"doses": "0,1"})
    assert resp.status_code == 422
    _assert_headers(resp)


def test_upload_limit_413(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("CHROMADOSE_MAX_UPLOAD_MB", "0.001")
    client = TestClient(create_app())
    resp = client.post(
        "/api/calibrate",
        data={"doses": "0"},
        files=[("films", ("a.tif", uniform_film_bytes(0.0), "image/tiff"))],
    )
    assert resp.status_code == 413
    _assert_headers(resp)


def test_frontend_has_no_inline_code() -> None:
    """The strict CSP blocks inline script/style, so the UI must not use them."""
    import re
    from pathlib import Path

    html = (Path(__file__).resolve().parents[2] / "frontend" / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)
    assert "<style" not in html
    assert not re.search(r"\sstyle=|\son[a-z]+=", html)


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_docs_get_relaxed_csp(client, path) -> None:  # type: ignore[no-untyped-def]
    resp = client.get(path)
    assert resp.status_code == 200
    csp = resp.headers["content-security-policy"]
    assert "https://cdn.jsdelivr.net" in csp
    assert "'unsafe-inline'" in csp
    assert "img-src 'self' data: blob: https://fastapi.tiangolo.com" in csp
    assert "frame-ancestors 'none'" in csp
    assert resp.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("path", ["/", "/api/health", "/openapi.json"])
def test_other_paths_keep_strict_csp(client, path) -> None:  # type: ignore[no-untyped-def]
    csp = client.get(path).headers["content-security-policy"]
    assert "jsdelivr" not in csp
    assert "'unsafe-inline'" not in csp
    _assert_headers(client.get(path))
