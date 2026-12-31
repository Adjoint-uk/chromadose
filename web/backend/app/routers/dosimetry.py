"""Core dosimetry endpoints: calibrate, solve, gamma."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app import services
from app.concurrency import run_limited

router = APIRouter(prefix="/api", tags=["dosimetry"])


def _parse_floats(raw: str) -> list[float]:
    """Parse a comma/space-separated list of floats from a form field."""
    tokens = [t for t in raw.replace(",", " ").split() if t]
    try:
        return [float(t) for t in tokens]
    except ValueError:
        raise HTTPException(status_code=422, detail=f"could not parse numbers from {raw!r}") from None


@router.post("/calibrate")
async def calibrate(
    request: Request,
    doses: str = Form(..., description="Known doses in Gy, e.g. '0,0.5,1,2,4,7'"),
    films: list[UploadFile] = File(..., description="Calibration film TIFFs, one per dose"),
    lateral: UploadFile | None = File(
        None, description="Optional lateral scanner correction JSON (chromadose lateral-fit)"
    ),
    lateral_axis: int = Form(1, description="Image axis across the scanner bed (1 = columns)"),
) -> dict[str, Any]:
    """Build a calibration from calibration film scans and their known doses.

    With a lateral correction, each calibration film is corrected first and
    assumed to be centred on the scanner bed.
    """
    dose_values = _parse_floats(doses)
    film_bytes = [await f.read() for f in films]
    lateral_bytes = await lateral.read() if lateral is not None else None
    try:
        return await run_limited(
            request, services.build_calibration,
            film_bytes, dose_values, lateral=lateral_bytes, lateral_axis=lateral_axis,
        )
    except (ValueError, RuntimeError) as exc:  # RuntimeError: the curve fit did not converge
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/solve")
async def solve(
    request: Request,
    film: UploadFile = File(..., description="Treatment film TIFF"),
    calibration: UploadFile = File(..., description="Calibration JSON from /api/calibrate"),
    method: str = Form(
        "micke", description="Dose solving method: " + ", ".join(services.METHODS)
    ),
    smoothing_mm: float | None = Form(
        None, description="Smoothing kernel SD in mm (smoothed method only; default 1.0)"
    ),
    lateral: UploadFile | None = File(
        None, description="Optional lateral scanner correction JSON (chromadose lateral-fit)"
    ),
    lateral_origin_mm: float | None = Form(
        None,
        description="Lateral position (mm from bed centre) of the film's first pixel; "
        "default: film centred on the bed",
    ),
    lateral_axis: int = Form(1, description="Image axis across the scanner bed (1 = columns)"),
) -> dict[str, Any]:
    """Convert a scanned film to a dose map."""
    try:
        cal = json.loads(await calibration.read())
    except ValueError as exc:  # not JSON, or not even text, such as a TIFF
        raise HTTPException(status_code=422, detail="calibration is not valid JSON") from exc
    film_bytes = await film.read()
    lateral_bytes = await lateral.read() if lateral is not None else None
    try:
        return await run_limited(
            request, services.solve_dose, film_bytes, cal, method,
            lateral=lateral_bytes,
            lateral_origin_mm=lateral_origin_mm,
            lateral_axis=lateral_axis,
            smoothing_mm=smoothing_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/gamma")
async def gamma(
    request: Request,
    measured: UploadFile = File(..., description="Measured dose (.npy)"),
    reference: UploadFile = File(..., description="Reference dose (.npy)"),
    criteria: str = Form("3/3", description="Dose%/DTA(mm), e.g. '3/3'"),
    threshold: float = Form(10.0, description="Dose threshold (% of max)"),
    pixel_size_mm: float = Form(..., description="Pixel size in mm (25.4 / scan DPI)"),
) -> dict[str, Any]:
    """Run 2D gamma analysis between a measured and reference dose distribution."""
    try:
        return await run_limited(
            request, services.run_gamma,
            await measured.read(),
            await reference.read(),
            criteria=criteria,
            threshold=threshold,
            pixel_size_mm=pixel_size_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
