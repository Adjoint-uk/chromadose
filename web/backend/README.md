# chromadose web backend

A small [FastAPI](https://fastapi.tiangolo.com/) service that exposes the
`chromadose` film-dosimetry library over HTTP, so a browser front-end (for
researchers and clinical physics departments) can drive the same pipeline the
CLI does. The heavy lifting (numpy/scipy/tifffile/pydicom) stays server-side;
the library and CLI are untouched.

> **RESEARCH USE ONLY — NOT A MEDICAL DEVICE.** See the chromadose `DISCLAIMER.md`.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET  | `/api/health` | Liveness, chromadose version, methods (with validation status), upload cap |
| POST | `/api/calibrate` | Build a calibration from calibration film TIFFs + doses (optional lateral correction JSON) |
| POST | `/api/solve` | Convert a film TIFF to a dose map with `micke`, `mayer`, `weighted` or `smoothed` (experimental), optionally lateral corrected; returns stats, warnings, PNG preview, `.npy` |
| POST | `/api/gamma` | Gamma analysis between measured and reference `.npy` |
| POST | `/api/reference` | DICOM RT Dose → reference `.npy` on the measured dose's grid: one plane of a volume, optionally moved onto the film |
| POST | `/api/plan-geometry` | IEC 61217 beam geometry from a DICOM RT Plan |
| POST | `/api/export/rtdose` | Dose `.npy` → DICOM RT Dose download, with a reference to an RT Plan and one of its beams if given |
| POST | `/api/export/sr` | QA result → DICOM Structured Report download |
| POST | `/api/report` | Measured (± reference) → PDF QA report download |

Multigaussian and ANN are not offered: they need calibration objects built from
the full pixel distributions of the calibration films, which the calibration
JSON does not hold. Lateral correction files come from `chromadose lateral-fit`.

Every request body is capped at `CHROMADOSE_MAX_UPLOAD_MB` (default 100 MB, which is also the Cloudflare free-plan limit);
larger uploads get a 413.

Interactive docs are served at `/docs` (Swagger) and `/redoc` when running.

## Run locally

```bash
cd web/backend
uv sync --extra dev          # installs FastAPI + the sibling chromadose package
uv run uvicorn app.main:app --reload --port 8000
```

Then open <http://localhost:8000/> for the web UI, or <http://localhost:8000/docs> for the API.

## Test

```bash
cd web/backend
uv run pytest -q
```

## Configuration

- `CHROMADOSE_CORS_ORIGINS` — comma-separated allowed origins. Unset (the
  default) sends no CORS headers: the backend serves the UI itself, so
  same-origin is enough. Set it only to let another origin call the API.

- `CHROMADOSE_MAX_CONCURRENT` — how many calibrate / solve / gamma / report
  requests run at once (default 2). The work runs in a thread so the event loop
  stays free; `/api/health` is never limited.
- `CHROMADOSE_QUEUE_TIMEOUT_S` — seconds a request waits for a free slot before
  getting `503` with a `Retry-After` header (default 10).

## Docker

```bash
docker build -f web/backend/Dockerfile -t chromadose-web .   # build from repo root
docker run -p 8000:8000 chromadose-web
```

The container runs as an unprivileged user (uid 1000) and reports its health
from `/api/health`. CI builds the image and checks that it starts on every pull
request.
