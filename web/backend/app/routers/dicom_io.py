"""DICOM and report endpoints: plan-geometry, export RT Dose / SR, PDF report.

These depend on the optional pydicom extra; a missing dependency is surfaced as
a clean 400 rather than a 500.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from app import services
from app.concurrency import run_limited

router = APIRouter(prefix="/api", tags=["dicom"])


def _run(fn, *args, **kwargs):  # type: ignore[no-untyped-def]
    """Call a service function, mapping known errors to HTTP responses."""
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _file_response(data: bytes, filename: str, media_type: str) -> Response:
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/plan-geometry")
async def plan_geometry(
    rtplan: UploadFile = File(..., description="DICOM RT Plan file"),
    include_setup: bool = Form(False, description="Include setup beams"),
) -> dict[str, Any]:
    """List IEC 61217 beam geometry (gantry / collimator / couch) from an RT Plan."""
    beams = _run(services.plan_geometry, await rtplan.read(), include_setup=include_setup)
    return {"beams": beams}


@router.post("/reference")
async def reference(
    request: Request,
    measured: UploadFile = File(..., description="Measured dose (.npy); sets the grid"),
    dose: UploadFile = File(..., description="DICOM RT Dose, one plane or a volume"),
    pixel_size_mm: float = Form(..., description="Pixel size in mm (25.4 / scan DPI)"),
    plane: str = Form(
        "", description="axial, coronal or sagittal, with position_mm; "
        "default: the slice with the highest dose"
    ),
    position_mm: float | None = Form(
        None, description="Patient z (axial), y (coronal) or x (sagittal) of the plane, in mm"
    ),
    align_mm: float | None = Form(
        None, description="Move the dose onto the film by up to this many mm (default: don't)"
    ),
) -> dict[str, Any]:
    """Turn a DICOM RT Dose into a reference on the film's grid, for gamma, SR and report."""
    return await run_limited(  # type: ignore[no-any-return]
        request, _run, services.prepare_reference, await measured.read(), await dose.read(),
        pixel_size_mm=pixel_size_mm, plane=plane, position_mm=position_mm, align_mm=align_mm,
    )


@router.post("/export/rtdose")
async def export_rtdose(
    dose: UploadFile = File(..., description="Dose map (.npy), in Gy"),
    pixel_size_mm: float = Form(..., description="Pixel size in mm (25.4 / scan DPI)"),
    patient_name: str = Form(""),
    patient_id: str = Form(""),
    plan_label: str = Form(""),
    plan: UploadFile | None = File(None, description="Optional DICOM RT Plan that gave the dose"),
    beam: str = Form("", description="Number or name of the one beam that gave the dose (default: the whole plan)"),
) -> Response:
    """Export a dose map to a DICOM RT Dose file."""
    data = _run(
        services.export_rtdose, await dose.read(),
        pixel_size_mm=pixel_size_mm, patient_name=patient_name,
        patient_id=patient_id, plan_label=plan_label,
        rtplan=await plan.read() if plan is not None else None, beam=beam,
    )
    return _file_response(data, "dose.dcm", "application/dicom")


@router.post("/export/sr")
async def export_sr(
    measured: UploadFile = File(..., description="Measured dose (.npy)"),
    reference: UploadFile | None = File(None, description="Reference dose (.npy); enables gamma"),
    criteria: str = Form("3/3"),
    threshold: float = Form(10.0),
    pixel_size_mm: float = Form(..., description="Pixel size in mm (25.4 / scan DPI)"),
    method: str = Form(""),
    film_type: str = Form(""),
    patient_name: str = Form(""),
    patient_id: str = Form(""),
    plan_label: str = Form(""),
    plan: UploadFile | None = File(None, description="Optional DICOM RT Plan for beam geometry"),
    beam: str = Form("", description="Beam name or number from the plan (default: first beam)"),
) -> Response:
    """Export a QA result to a DICOM Structured Report."""
    ref_bytes = await reference.read() if reference is not None else None
    data = _run(
        services.export_sr, await measured.read(), ref_bytes,
        criteria=criteria, threshold=threshold, pixel_size_mm=pixel_size_mm,
        method=method, film_type=film_type, patient_name=patient_name,
        patient_id=patient_id, plan_label=plan_label,
        rtplan=await plan.read() if plan is not None else None, beam=beam,
    )
    return _file_response(data, "qa_sr.dcm", "application/dicom")


@router.post("/report")
async def report(
    request: Request,
    measured: UploadFile = File(..., description="Measured dose (.npy)"),
    reference: UploadFile | None = File(None, description="Reference dose (.npy)"),
    title: str = Form("Film Dosimetry QA Report"),
    patient_id: str = Form(""),
    plan_name: str = Form(""),
    criteria: str = Form("3/3", description="Dose%/DTA(mm) for the gamma section"),
    threshold: float = Form(10.0, description="Dose threshold (% of max)"),
    pixel_size_mm: float | None = Form(
        None, description="Pixel size in mm (25.4 / scan DPI); required with a reference"
    ),
) -> Response:
    """Generate a PDF QA report."""
    ref_bytes = await reference.read() if reference is not None else None
    data = await run_limited(
        request, _run, services.build_report, await measured.read(), ref_bytes,
        title=title, patient_id=patient_id, plan_name=plan_name,
        criteria=criteria, threshold=threshold, pixel_size_mm=pixel_size_mm,
    )
    return _file_response(data, "report.pdf", "application/pdf")
