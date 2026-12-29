# Command Line Interface

chromadose provides a CLI for the full dosimetry pipeline. `chromadose --version` prints the installed version, and
`chromadose COMMAND --help` lists a command's options.

## Shared options

These mean the same in every command that takes them:

- `-o`, `--output`: the file to write. Without it, `calibrate` writes `calibration.json`, `lateral-fit` `lateral.json`,
  `solve` `dose.npy`, `report` `report.pdf`, `export-dicom` `dose.dcm` and `export-sr` `qa_sr.dcm`. `gamma` saves its map only
  if you give this option.
- `--pixel-size`: pixel size in mm. It is 25.4 divided by the scan DPI, so 0.169 at 150 dpi. A `.npy` file carries no
  scale: without this option 1 mm is assumed, with a warning. `batch-qa` reads it from each TIFF instead.
- `--criteria`: dose difference in % and distance to agreement in mm, such as `3/3` (default) or `2/2`.
- `--threshold`: leave out points below this percentage of the maximum reference dose (default 10).
- `--local`: local gamma, where the dose criterion is a percentage of the reference dose at each point. The default is
  global gamma, a percentage of the maximum reference dose. Local gamma is stricter where the dose is low.
- `--lateral`: the file written by `lateral-fit`, to apply a [lateral scanner correction](methods/lateral.md) to every film
  first. `--lateral-origin-mm` is the position of the film's first pixel in mm from the bed centre (default: film centred
  on the bed) and `--lateral-axis` the image axis across the bed (`1`, columns, by default).

`gamma`, `report`, `batch-qa` and `export-sr` take the gamma options (`--criteria`, `--threshold`, `--local`);
`calibrate`, `solve` and `batch-qa` take the lateral ones. For example:

```bash
chromadose gamma --measured dose.npy --reference tps_dose.npy --pixel-size 0.353 --criteria 2/2 --local
```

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

`--dpi` is ignored and will be removed in 1.0.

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

Without `--reference` the report has no gamma page. `--method` names the solving method in the report (default `micke`);
it does not change the dose.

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

A film in a coronal plane, 50 mm along the patient y axis:

```bash
chromadose batch-qa film.tif \
  --cal calibration.json \
  --ref tps_dose.dcm \
  --ref-plane coronal \
  --ref-position-mm 50
```

Options:

- `--cal`: calibration JSON (required)
- `--method`: `micke` (default), `mayer`, `weighted` or `smoothed`
- `--ref`: shared reference dose, either a NumPy `.npy` array (already on the
  film grid) or a DICOM RT Dose file (resampled to the film grid, using the
  maximum-dose slice). Omit to solve without gamma analysis.
- `--ref-plane`, `--ref-position-mm`: the plane the film lay in, for a DICOM `--ref` that holds a dose volume: `axial`,
  `coronal` or `sagittal`, and its patient coordinate in mm (z for axial, y for coronal, x for sagittal). Give both. A film
  lying across a beam from above is coronal. Default: the axial slice with the highest dose
- `--film-origin-mm`: where the film lay in the patient (see the note above)
- `--criteria`, `--threshold`, `--local`, `--pixel-size`: gamma parameters (see [Shared options](#shared-options))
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
for beam angles: they are in the plan, and `export-sr` can report them. `--patient` is the patient's name and
`--patient-id` the ID. Requires the `dicom` extra (`pip install chromadose[dicom]`).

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
name). `--patient` is the patient's name and `--patient-id` the ID. `--method` and `--film-type` are recorded as given.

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
