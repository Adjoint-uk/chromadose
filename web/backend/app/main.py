"""FastAPI application factory for the chromadose web backend.

RESEARCH USE ONLY — NOT A MEDICAL DEVICE. This service exposes the chromadose
library over HTTP for research and method development; it is not intended for
clinical decision-making. See the chromadose DISCLAIMER.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.concurrency import ConcurrencyLimiter
from app.limits import UploadLimitMiddleware
from app.routers import dicom_io, dosimetry, health
from app.security_headers import SecurityHeadersMiddleware

# web/backend/app/main.py -> web/frontend. Override with CHROMADOSE_FRONTEND_DIR
# (the Docker image does, because the package is installed into site-packages).
_DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def _frontend_dir() -> Path | None:
    """The directory holding the static UI, or None if it isn't present."""
    path = Path(os.environ.get("CHROMADOSE_FRONTEND_DIR", _DEFAULT_FRONTEND_DIR))
    return path if (path / "index.html").is_file() else None


def create_app() -> FastAPI:
    app = FastAPI(
        title="chromadose web API",
        version="0.1.0",
        description="HTTP API over the chromadose radiochromic-film dosimetry library.",
    )

    # Limit on concurrent CPU-heavy requests (see app/concurrency.py).
    app.state.limiter = ConcurrencyLimiter()

    # CORS: off by default (the backend serves the UI itself, so same-origin is
    # enough). Set CHROMADOSE_CORS_ORIGINS to a comma-separated allow-list to
    # let other origins call the API.
    origins = [
        o.strip() for o in os.environ.get("CHROMADOSE_CORS_ORIGINS", "").split(",") if o.strip()
    ]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Cap request bodies (CHROMADOSE_MAX_UPLOAD_MB). Added last so it runs
    # first, before anything reads the body.
    app.add_middleware(UploadLimitMiddleware)

    # Security headers (CSP etc.) on every response. Added last so it is the
    # outermost layer and also covers 413s and other middleware responses.
    docs_paths = [
        p
        for p in (app.docs_url, app.redoc_url, app.swagger_ui_oauth2_redirect_url)
        if p is not None
    ]
    app.add_middleware(SecurityHeadersMiddleware, docs_paths=docs_paths)

    app.include_router(health.router)
    app.include_router(dosimetry.router)
    app.include_router(dicom_io.router)

    # Serve the single-page UI last so it never shadows an /api route. Absent in
    # an API-only deployment, in which case "/" is simply a 404.
    frontend = _frontend_dir()
    if frontend is not None:
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
