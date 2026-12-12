"""Health / metadata endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.limits import max_upload_bytes
from app.services import CLI_METHODS, METHODS

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe plus the backing chromadose version and available methods."""
    from chromadose import __version__

    return {
        "status": "ok",
        "chromadose_version": __version__,
        "methods": list(CLI_METHODS),
        # Label, description and validation status of each method, for the UI.
        "method_info": [{"name": name, **info} for name, info in METHODS.items()],
        "max_upload_mb": max_upload_bytes() / 1_000_000,
    }
