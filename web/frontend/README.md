# chromadose web UI (first pass)

A dependency-free single-page app over the backend API in `../backend`. There
is no build step: plain HTML, CSS and one classic script, so it can be served
as static files and edited directly.

```
index.html   the four workflow steps + the batch QA and RT Plan geometry tools
styles.css   light/dark themes, responsive down to phone width, system fonts only
app.js       state, API calls, rendering (no framework, no external requests)
```

## Workflow

1. **Calibrate**: drop calibration film TIFFs, confirm each film's dose (guessed from
   filenames like `cal_2Gy.tif`), and fit the response curves. Or load a saved
   `calibration.json`. Shows the fitted curves and parameters.
2. **Calculate dose**: upload the treatment film, pick a method, get a dose map.
3. **Compare**: gamma analysis against a reference, a DICOM RT Dose or `.npy` (criteria, threshold, pixel size).
4. **Export & report**: DICOM RT Dose, DICOM Structured Report, or a PDF QA report. With
   an RT Plan, the RT Dose refers to the plan or to one of its beams, and the Structured
   Report lists that beam's angles.
5. **Tool: Batch QA**: steps 2 and 3 for many films, with the calibration, method, reference
   and gamma settings chosen in those steps. Films run one after the other through the same
   endpoints; the results download as a `summary.csv` with `chromadose batch-qa`'s columns.
6. **Tool: RT Plan geometry**: IEC 61217 beam angles from a DICOM RT Plan.

## Run it

The backend serves this directory at `/`, so one process runs the whole app:

```bash
cd web/backend
uv sync --extra dev
uv run uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```

Set `CHROMADOSE_FRONTEND_DIR` to serve a different directory (the Docker image does).

## Design notes

- **Nothing is persisted in the browser.** State is in memory only; exports can
  carry patient identifiers, so there is no `localStorage` or cookie use.
- **Steps are deep-linkable** (`/#compare`) and Back/Forward move between them.
- **Untrusted text is never inserted as HTML.** File names and RT Plan beam names
  go through `textContent`.
- The measured dose and the reference are exchanged as NumPy `.npy` files, because
  that is what the API takes. `/api/reference` turns a DICOM RT Dose into one.

## Known gaps

- Multigaussian and ANN are not offered; see `../backend/README.md`.
- This is a first pass to prove the flow end to end; it is not the final design.
