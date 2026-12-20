"""CORS is off unless CHROMADOSE_CORS_ORIGINS is set."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app

ACAO = "access-control-allow-origin"


def test_no_cors_headers_by_default(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("CHROMADOSE_CORS_ORIGINS", raising=False)
    client = TestClient(create_app())
    resp = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 200
    assert ACAO not in resp.headers


def test_empty_variable_means_no_cors(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHROMADOSE_CORS_ORIGINS", " , ")
    client = TestClient(create_app())
    resp = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert ACAO not in resp.headers


def test_listed_origin_allowed_others_not(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHROMADOSE_CORS_ORIGINS", "https://a.example")
    client = TestClient(create_app())
    ok = client.get("/api/health", headers={"Origin": "https://a.example"})
    assert ok.headers[ACAO] == "https://a.example"
    bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert ACAO not in bad.headers
