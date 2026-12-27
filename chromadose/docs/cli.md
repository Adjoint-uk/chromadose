# Command Line Interface

chromadose provides a CLI for the full dosimetry pipeline.

## Commands

### `chromadose calibrate`

Build calibration from scanned film strips.

```bash
chromadose calibrate \
  --films cal_0Gy.tif cal_1Gy.tif cal_2Gy.tif cal_4Gy.tif \
  --doses 0 1 2 4 \
  -o calibration.json
```

Pass `--lateral lateral.json` (and `--lateral-origin-mm` if the films were not centred on the bed) to apply a [lateral scanner correction](methods/lateral.md) before the ROI means are taken.

### `chromadose lateral-fit`

Fit a lateral scanner response correction (Lewis and Chan 2015) from scans of uniformly exposed strips laid across the bed, one per dose level.

```bash
chromadose lateral-fit \
  --strips strip_0Gy.tif strip_3Gy.tif strip_8Gy.tif \
  --origin-mm -110 \
  --interpolation linear \
  -o lateral.json
```

Options:

- `--origin-mm`: lateral position (mm from bed centre) of each strip's first pixel; one value for all strips or one per strip. Default: each strip centred on the bed.
- `--axis`: image axis across the bed (`1`, columns, by default).
- `--bin-mm`: lateral bin width (default 5 mm).
- `--interpolation`: `linear` (Lewis and Chan), `pchip` (Guo and Wang) or `polynomial` (`--degree`, default 4).

For the moved-pieces protocol, fit from ROI means with the [Python API](methods/lateral.md).

### `chromadose solve`

Convert a treatment film to a dose map.

```bash
chromadose solve \
  --film treatment.tif \
  --cal calibration.json \
  --method micke \
  -o dose.npy
```

Options:

- `--method`: `micke` (default), `mayer`, `weighted`, `smoothed`, `multigaussian` or `ann`
- `--plot`: display the dose map
- `--lateral`, `--lateral-origin-mm`, `--lateral-axis`: apply a lateral scanner correction to the film first (also on `calibrate` and `batch-qa`)

Methods and the calibration file each one takes:

| `--method` | `--cal` |
|---|---|
| `micke`, `mayer`, `weighted`, `smoothed` | the JSON written by `chromadose calibrate` |
| `multigaussian` | the JSON saved by `MultigaussianCalibration.save` |
| `ann` | the JSON saved by `ANNCalibration.save` |

`chromadose calibrate` does not make the last two files: create them with the [Python API](api.md). Loading the wrong
kind of file stops with an error. `batch-qa` takes the first four methods only.

If part of the film reads above the highest calibration dose, `solve` and `batch-qa` say so on stderr. Those doses are extrapolated and
stop at 1.5 times that dose. Pen marks and the area around the film can cause it too; if it is the film itself, calibrate to a higher dose.

A film can also be too dark for the calibration curves to give any dose, for example far above the calibrated dose or
black. It can then read 0 Gy or some other low dose. With the first four methods, `solve` and `batch-qa` warn about that too.

### `chromadose gamma`

Run gamma analysis between measured and reference dose.

```bash
chromadose gamma \
  --measured dose.npy \
  --reference tps_dose.npy \
  --criteria 3/3 \
  --threshold 10 \
  --pixel-size 0.353 \
  -o gamma.npy
```

Add `--align-mm MAX` to move the reference onto the film first, by at most `MAX` mm each way and 5 degrees. The command
prints the shift it used and warns if the search stopped at its limit. **Alignment hides a real setup error of that
size, so read the shift before you trust the pass rate.** Add `--save-reference moved.npy` to keep the moved reference
and pass it to `report` or `export-sr`.

### `chromadose report`

Generate a PDF QA report.

```bash
chromadose report \
  --measured dose.npy \
  --reference tps_dose.npy \
  --title "IMRT QA Report" \
  --patient "PATIENT001" \
  --plan "Head & Neck VMAT" \
  --cal calibration.json \
  -o report.pdf
```

`--cal` is optional. With the calibration the dose came from, the report gives
its dose range and says how much of the film reads above the highest
calibration dose.

### `chromadose batch-qa`

Solve many treatment films with a shared calibration and, optionally,
gamma-compare each one against a single reference dose. Per-film dose maps,
gamma maps, and a `summary.csv` are written to the output directory.

> **Check alignment before interpreting gamma.** With a DICOM reference and
> no `--film-origin-mm`, `batch-qa` centres the maximum-dose slice on each
> film. It discards the in-plane position in `ImagePositionPatient`
> (`origin_mm`). This can give a plausible pass rate for the wrong location.
> A zero origin alone does not establish alignment. Check the slice,
> orientation, pixel spacing and centre against the film setup. If you know
> where the film sat, pass `--film-origin-mm X Y` (patient x, y in mm of the
> centre of the film's first pixel) to place it in patient coordinates;
> only axial orientation is handled. Otherwise register the reference
> separately and pass a `.npy` array on the film grid (`--film-origin-mm` is
> ignored for a `.npy` reference). Use separate batches when films require
> different reference grids.

```bash
chromadose batch-qa *.tif \
  --cal calibration.json \
  --ref tps_dose.dcm \
  --criteria 3/3 \
  --threshold 10 \
  --pixel-size 0.353 \
  --outdir batch_qa_out
```

Options:

- `--cal`: calibration JSON (required)
- `--method`: `micke` (default), `mayer`, `weighted` or `smoothed`
- `--ref`: shared reference dose, either a NumPy `.npy` array (already on the
  film grid) or a DICOM RT Dose file (resampled to the film grid, using the
  maximum-dose slice). Omit to solve without gamma analysis.
- `--criteria`, `--threshold`, `--pixel-size`: gamma parameters (as in
  `chromadose gamma`)
- `--align-mm`: as in `chromadose gamma`. Adds `dx_mm`, `dy_mm` and `angle_deg` to `summary.csv` and saves each moved
  reference as `FILM_reference.npy`
- `--outdir`: output directory (default `batch_qa_out`)

Results are named after each film's file name, so two films with the same name are refused.

The command exits non-zero if any film fails to process, while still
completing the rest of the batch.

### `chromadose export-dicom`

Export a measured dose map back to a DICOM RT Dose file so it can be archived
or round-tripped into the treatment planning system. Dose is stored as
unsigned 32-bit integers with a `DoseGridScaling` factor (units Gy), matching
how a TPS exports RT Dose.

```bash
chromadose export-dicom \
  --dose dose.npy \
  --pixel-size 0.353 \
  --patient "PATIENT001" \
  --plan "Head & Neck VMAT" \
  -o dose.dcm
```

The written file round-trips through `chromadose.io.load_dicom_dose` (and any
DICOM-aware TPS). 2D dose maps are written as a single-frame export; 3D arrays
`(n_slices, H, W)` are written as a multi-frame dose volume. Pass `--rtplan
plan.dcm` to refer to the plan that gave the dose, which DICOM requires. If one
beam gave it, add `--beam` with the beam's number or name. RT Dose has no place
for beam angles: they are in the plan, and `export-sr` can report them. Requires the `dicom` extra (`pip install chromadose[dicom]`).

### `chromadose export-sr`

Export a QA result to a DICOM Structured Report (Comprehensive SR) for formal,
archivable QA documentation. The report records the dosimetry method, the gamma
analysis (criteria, pass rate, points evaluated/passed, dose threshold), and
dose statistics as coded content items. Pass `--reference` to compute and
include the gamma section.

```bash
chromadose export-sr \
  --measured dose.npy \
  --reference tps_dose.npy \
  --criteria 3/3 \
  --pixel-size 0.353 \
  --method micke \
  --film-type EBT3 \
  --patient "PATIENT001" \
  --plan "Head & Neck VMAT" \
  -o qa_sr.dcm
```

Pass `--study-uid` / `--series-uid` to place the report in an existing clinical
study/series in PACS; otherwise fresh UIDs are generated. Pass `--rtplan
plan.dcm` to add a "Beam geometry" section with a treatment beam's IEC 61217
angles: the first beam's, or those of the beam given with `--beam` (number or
name).

The written document can be read back with `chromadose.io.read_dicom_sr` (a
flat `{concept: value}` dict) or by any DICOM SR viewer. Requires the `dicom`
extra (`pip install chromadose[dicom]`).

### `chromadose plan-geometry`

List the treatment beam geometry (IEC 61217 gantry / collimator / couch angles)
from a DICOM RT Plan. Setup beams are excluded unless `--include-setup` is
given.

```bash
chromadose plan-geometry --plan rtplan.dcm
```

```
2 beam(s) — IEC 61217 angles in degrees:
    #  name            gantry    coll   couch  energy
    1  AP                 0.0     0.0     0.0  6 MV
    2  RPO              225.0    90.0     0.0  10 MV
```

RT Plan angles are already in the IEC 61217 convention, so no conversion is
applied. Requires the `dicom` extra (`pip install chromadose[dicom]`).
