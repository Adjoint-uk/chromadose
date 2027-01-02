"""The CPU-heavy endpoints are guarded by a process-wide concurrency limit."""

from __future__ import annotations

import threading

import numpy as np
from fastapi.testclient import TestClient

from app import services
from app.main import create_app

from .conftest import npy_bytes


def _gamma_request(client: TestClient):  # type: ignore[no-untyped-def]
    arr = npy_bytes(np.ones((8, 8)))
    return client.post(
        "/api/gamma",
        data={"pixel_size_mm": "1.0"},
        files={"measured": ("m.npy", arr), "reference": ("r.npy", arr)},
    )


def test_second_request_gets_503_when_busy(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHROMADOSE_MAX_CONCURRENT", "1")
    monkeypatch.setenv("CHROMADOSE_QUEUE_TIMEOUT_S", "0.2")
    started = threading.Event()
    release = threading.Event()

    def slow_gamma(*args, **kwargs):  # type: ignore[no-untyped-def]
        started.set()
        release.wait(timeout=10)
        return {"ok": True}

    monkeypatch.setattr(services, "run_gamma", slow_gamma)

    # `with` keeps one event loop for all requests, like a real server.
    with TestClient(create_app()) as client:
        first: dict = {}
        t = threading.Thread(target=lambda: first.update(resp=_gamma_request(client)))
        t.start()
        assert started.wait(timeout=5)

        busy = _gamma_request(client)
        assert busy.status_code == 503
        assert int(busy.headers["retry-after"]) >= 1

        # Health is never limited, even while the slot is taken.
        assert client.get("/api/health").status_code == 200

        release.set()
        t.join(timeout=10)
        assert first["resp"].status_code == 200

        # The slot is free again afterwards.
        assert _gamma_request(client).status_code == 200


def test_normal_requests_unaffected(client) -> None:  # type: ignore[no-untyped-def]
    arr = npy_bytes(np.ones((8, 8)))
    resp = client.post(
        "/api/gamma",
        data={"pixel_size_mm": "1.0"},
        files={"measured": ("m.npy", arr), "reference": ("r.npy", arr)},
    )
    assert resp.status_code == 200


def test_invalid_env_falls_back_to_defaults(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CHROMADOSE_MAX_CONCURRENT", "lots")
    monkeypatch.setenv("CHROMADOSE_QUEUE_TIMEOUT_S", "")
    from app.concurrency import ConcurrencyLimiter

    limiter = ConcurrencyLimiter()
    assert limiter.max_concurrent == 2
    assert limiter.queue_timeout_s == 10.0


def test_report_generation_holds_lock(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """generate_report (matplotlib is not thread-safe) must run under the report lock."""
    import chromadose.io.report as report_mod

    held: list[bool] = []

    def fake_generate_report(out, *args, **kwargs):  # type: ignore[no-untyped-def]
        held.append(services._REPORT_LOCK.locked())
        out.write_bytes(b"%PDF-fake")

    monkeypatch.setattr(report_mod, "generate_report", fake_generate_report)
    pdf = services.build_report(
        npy_bytes(np.ones((4, 4))), None, title="t", patient_id="p", plan_name="n"
    )
    assert pdf == b"%PDF-fake"
    assert held == [True]
    assert not services._REPORT_LOCK.locked()
