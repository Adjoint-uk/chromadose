# Changelog

All notable changes to chromadose will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `benchmarks/multilot_simulator.py` and `benchmarks/calibration_design.py`: simulated calibrations of many film lots, and a study of how few films a new lot needs when past lots are used. Results and limits are in `benchmarks/calibration_design.md`. Simulation only; the package is unchanged.
- Web app: a Batch QA tool runs many films with one calibration, method, reference and set of gamma criteria, shows a table of doses and pass rates, and downloads it as `summary.csv`. A film that fails is reported and the rest go on, as in `chromadose batch-qa` (#26).
- Web app: choose an RT Plan, and the whole plan or one beam of it, on the export page. The RT Dose refers to them and the Structured Report lists the beam's gantry, collimator and couch angles (#26).
- `solve`, `batch-qa` and the web app say when part of a film reads above the highest calibration dose, how much of it and up to what dose. Such doses are extrapolated and stop at 1.5 times that dose, so a film given 40 Gy with a 7 Gy calibration reads 10.5 Gy; nothing said so. Doses do not change.
- `py.typed`: an installed wheel now carries the package's type information, so mypy and editors type-check code that imports `chromadose` (#23).
- `docs/cli.md` describes every command-line option, such as `--local`, `--ref-plane` and `--patient-id`. A test fails when an option is added without being documented (#180).
- `export-dicom --beam` and `export-sr --beam` choose a beam of `--rtplan` by number or name. Before, the first beam was always taken.
- `chromadose calibrate` prints how well the curves fit: the root mean square residual of each channel, and the dose whose film is furthest from its curve, which shows a swapped film or a mistyped dose. `Calibration.residuals()` gives every value.

### Changed
- Web app: the page footer says how uploaded data is handled, and `web/README.md` explains how to run your own copy behind your own login (#25).
- Web app Docker image: runs as an unprivileged user and has a health check. CI builds the image, starts it and checks that the API and the UI respond (#24).
- **RT Dose files only hold what the DICOM standard defines for them** (#20). `save_dicom_dose` no longer writes `GantryAngle`, `BeamLimitingDeviceAngle`, `PatientSupportAngle`, `BeamName` or `RTPlanLabel`. A dose of one beam has `DoseSummationType` `BEAM` and names the beam and its fraction group in `ReferencedRTPlanSequence`; the angles are in that plan and in the Structured Report. The plan label is in `DoseComment`. `export-dicom --rtplan` without `--beam` refers to the whole plan. Older files still load with their label. The Structured Report keeps the label in its content and no longer repeats it in `RTPlanLabel`.

### Fixed
- `register_manual` and `apply_rigid_transform` rotate about the centre of the image. They used a point half a pixel further down and to the right, so a dose map turned by 180 degrees came out one pixel off with an empty row and column. Alignment with `register_auto` and `--align-mm` finds the same position as before, apart from the half pixel in how the shift of a rotated film is stated (at most 0.05 pixels at 5 degrees).
- Importing `chromadose.io` no longer changes matplotlib's backend. It switched it to `Agg`, so in a notebook or a script every plot made afterwards failed to show. Reports no longer use `pyplot` at all; their contents are the same.
- **ANN doses change.** `ANNCalibration.fit` no longer leaves some networks reading zero over part of the dose range, which made the method read low doses too low. Training used the output after negative doses were set to 0, so a network got no correction where it read zero; it now uses the output before that. Refit saved ANN calibrations: the files still load, but keep the old networks. The ANN rows in `benchmarks/measured_film.md` are updated. No other method changes.
- The "typical EBT3" response curves in the tests, the quick-start notebook and the lateral benchmark were wrong: green got brighter with dose. They are now fits to a measured film. The simulated lateral results in the documentation are rerun: the correction still brings the mean systematic error below 1 % for every solver, but Micke, not Mayer, is the most sensitive to the artefact. No package code changes.
- A file that is missing or not a TIFF in `calibrate` and `lateral-fit`, a file that is not DICOM in `plan-geometry`, and a reference that holds only NaN in `gamma`, `report` and `export-sr` give a one-line error that names the file instead of a traceback.
- `solve`, `batch-qa` and the web app warn when part of a film is too dark for the calibration curves. Such pixels have no dose on the curves and could read 0 Gy or another low dose with no message: black areas always, and sometimes film far above the calibrated dose. Doses do not change.
- A calibration in which some films are greyscale scans and others colour gives a warning that names their doses, in `calibrate`. In a test, one greyscale film among seven bent the green and blue curves and only showed as a larger fit residual.
- `solve`, `batch-qa` and the web app warn when a greyscale film is solved with a calibration from colour scans, or the other way round. A 3 Gy test film saved as greyscale read 4.2 to 5.5 Gy, depending on the method, with no message. Doses do not change.
- `report --cal` was read by nothing. The report now gives that calibration's dose range and says how much of the film reads above its highest dose. A long note in a report wraps instead of running off the page.
- A calibration needs films at three or more different doses, in `calibrate`, the web app and `Calibration`. Three films at only two doses, such as 0, 4 and 4 Gy, used to give a curve that is right at those doses and arbitrary between them: in a test, a film given 2 Gy read 1.28 Gy.
- An RT Dose file that holds a difference between two doses (`DoseType` `ERROR`) is refused, and one that holds a dose corrected for biological effect (`EFFECTIVE`) gives a warning, in the web app too. Both used to be compared with the film as if they were physical dose.
- A scan with a pixel type whose scale is not known (32-bit or signed integers, black and white), or with float values below 0 or above 65535, is refused with a clear message. It used to be divided by 65535 whatever its type, so pixel values fell outside 0 to 1.
- The energy of an electron or proton beam is given in MeV, in `plan-geometry`, the web app and the Structured Report. A 9 MeV electron beam used to be recorded as 9 MV. `BeamGeometry` has a `radiation_type` and an `energy_unit`.
- Web app: a gamma analysis that could evaluate no point, for example against a reference that is all zero, shows no pass rate and says why. It showed a red 0.0 %. The Structured Report leaves pixels without a dose (NaN) out of the maximum and mean, as `export-sr` does, instead of failing. An empty `.npy` file, an `.npz` archive and complex numbers are refused.
- Alignment (`--align-mm`, the web app and `register_auto`) works at low doses. In a test with a film moved 2.3 mm and turned 0.8 degrees, it found 0 mm at 0.1 Gy, and only 0.1 degrees at 0.5 Gy, because the optimizer's stopping limit was in Gy. At ordinary doses the result moves by less than 0.01 mm.
- Web app: a wrong file given as the calibration or lateral correction, such as a TIFF, and a smoothing length longer than the film give a clear message instead of "Request failed (500)". A calibration with a coefficient that is not a finite number is refused, in `solve` too; it gave a dose map without any dose. `solve` names the file when a calibration or lateral correction is not JSON.
- A film scanned at different resolutions across and down gives a warning, in the web app too. Only the resolution across is used, so distances down the film, gamma and DICOM exports were wrong without a word.
- A TIFF with several colour pages gives a warning, in the web app too: only the first page is read, so other films or repeat scans in the file were left out without a word. So does a TIFF that asks to be shown turned or mirrored, because the dose map is laid out as the file is stored. Doses do not change.
- **Gamma of a film dose that holds NaN**, for example outside the film or in a masked mark: only the points without a dose are left out, with a warning that says how many. Before, every point within the distance criterion of a NaN was left out without a word, failing ones too. With one NaN in every 7 by 7 pixels, no point was left at all.
- `--criteria 3/3/50` says that the third part is not used. It always was ignored, so the threshold stayed at 10 % without a word; set it with `--threshold 50`.
- **Planes from the dose of a patient lying feet first are the right way up.** `--ref-plane`, the web app and `extract_plane` took patient z with the wrong sign for these RT Dose files: a coronal or sagittal reference came out head to foot, and an axial plane at z was refused or taken from -z. The slice position that is printed had the wrong sign too. Doses of patients lying head first are unchanged.
- A TIFF that holds its colours as CMYK, YCbCr, CIELAB or a palette, or greyscale with 0 as white, is refused. Its numbers used to be read as red, green and blue brightness, which gave a wrong dose without a word. JPEG-compressed files are read as before.
- A TIFF with several greyscale pages is refused. Its first three pages used to be read as red, green and blue, which gave a wrong dose without a word. Save repeat scans as separate files and average them with `load_tiff_averaged`.
- `solve` and `gamma` print the real name of the file they write. With `-o dose` they wrote `dose.npy` but said `dose`. A folder given as an input file is a one-line error instead of a traceback.
- Dose maps saved as whole numbers, such as cGy in 16 bits, work in `gamma`, `report`, `export-sr`, `batch-qa` and the functions `gamma_2d`, `register_auto` and `register_manual`. They ended in a traceback in gamma, and alignment rounded the moved map to whole numbers. An `.npz` file given as a dose map is a one-line error instead of a traceback.
- `--pixel-size` must be a positive number and `--threshold` a percentage, checked before anything is read. Before, `export-dicom --pixel-size -0.35` wrote an RT Dose file with a negative pixel spacing, and `gamma` ended in a traceback. `save_dicom_dose` raises `ValueError` for such a spacing. `batch-qa` with a missing calibration file gives a one-line error.
- `export-sr` leaves NaN pixels out of the maximum and mean dose, and says how many there are; they used to end in a traceback. A dose map with NaN in `export-dicom`, an empty one in any command and one that is not 2-D in `export-sr` give a one-line error.
- Documentation: the method comparison has an accuracy column from one measured film, and says that the ANN needs many calibration doses (#3). The quick start gives gamma and the report the film's pixel size; without it they assume 1 mm. The `ann-gpu` extra is no longer advertised: it installs PyTorch, which nothing in chromadose uses.
- Web app: a file that is not DICOM gives a clear message in the RT Plan geometry tool instead of "Request failed (500)". When a plan has a beam named after another beam's number, `beam` in the export endpoints means the number.
- Web app: the calibration step shows the warnings about its films, such as doses in the wrong order or pixels that are not square. They only went to the server log, and the page said the calibration was ready.
- `chromadose batch-qa` quotes a film name that holds a comma in `summary.csv`. Before, the name was split and every number in that row moved one column to the right.
- **Doses of 8-bit scans change in `weighted` and `smoothed`.** The noise estimated from such a film could come out as almost zero in some channels, because most neighbouring pixels are equal. Those channels then decided the dose, and the stated uncertainty was up to 100 times too small. In a simulated 2 Gy film the error of `weighted` fell from 7.8 % to 4.7 %, and the uncertainty now agrees with it. 16-bit scans give the same doses as before.

## [0.11.0] - 2026-12-22

**Gamma pass rates change.** They now agree with PyMedPhys and are higher than 0.10.0 reported, most on coarse grids. `gamma_2d(..., interp_fraction=0)` gives the old numbers.

### Changed
- The PDF report with a reference shows the difference between film and reference and a profile across the field, so a shift that passes gamma can be seen. Its axes are in mm, the pixel size that gamma used is stated next to the pass rate, and every page carries the chromadose version and "research use only".
- `gamma_2d` interpolates the evaluated dose between pixels, as PyMedPhys does and as the definition of gamma requires, with a new argument `interp_fraction`. Before, it compared pixel centres only, which failed points that agree. **Pass rates rise**, most on coarse grids: for a synthetic field moved 1.3 mm, 2%/2mm gives 99.7 % instead of 39 % on a 2 mm grid (PyMedPhys 99.7 %) and 100 % instead of 94 % on a 1 mm grid. This applies to the command line, `batch-qa`, the reports and the web app. `interp_fraction=0` gives the earlier results.
- `ANNCalibration.fit` computes its gradient by backpropagation instead of one forward pass per weight, about 20 times faster in a small benchmark (8 hidden neurons, 500 iterations: 2.6 s to 0.1 s). Fitted weights differ slightly from earlier versions because the old gradient was approximate; the file format is unchanged (#120).
- `gamma_2d` ignores NaN voxels in the reference dose: they are not evaluated, are left out of the maximum used for the dose criterion and threshold, and are not in the pass-rate denominator. A reference that is entirely NaN raises `ValueError`. Before, a single NaN made the maximum NaN and nothing was evaluated (#112).
- `compare_profiles` computes the distance-to-agreement its module promised: `ProfileComparison.dta_mm`, the distance from each reference point to the nearest place where the evaluated profile, linear between samples, has the same dose. NaN where it never has (#142).
- `load_dicom_dose` raises `ValueError` when `DoseUnits` is present and not
  `GY` (e.g. `RELATIVE`) instead of returning relative dose as Gy, and warns
  when `PixelSpacing` is missing and 1.0 mm is assumed.
- Warn when film resampling discards the in-plane dose origin.
- Validate gamma inputs and preserve fractional criteria.
- Reject out-of-bounds dose profiles.
- Reject invalid calibration regions and identify the failing ROI.
- `CalibrationData` rejects non-finite or negative doses, non-finite pixel values
  (including `pre_irrad`) and a `pre_irrad` shape that differs from `pixel_values`,
  naming the offending index or row and channel.

### Fixed
- `Calibration` warns when a film with more dose is not darker than the one before it in the red channel, naming the two doses. Doses listed in a different order from the films used to give a wrong calibration without a clear message.
- `batch-qa` stops with an error when two films have the same file name. Before, the second film's dose and gamma maps silently replaced the first's.
- `save_dicom_dose` and `save_dicom_sr` write numbers that fit DICOM's 16-character limit, and the empty attributes the standard requires (`OperatorsName`; `ReferencedPerformedProcedureStepSequence` and `PerformedProcedureCodeSequence`). Every exported RT Dose file broke the limit in `DoseGridScaling`. `dciodvfy` now reports no errors for either, given a referenced RT Plan. The doses read back are unchanged.
- `compare_profiles` leaves NaN doses out of the mean, the maximum and the reference maximum, and raises `ValueError` when no point has a dose in both profiles. Before, one NaN made every summary NaN. A measured NaN is not interpolated across (#141).
- `save_dicom_dose` raises `ValueError` for a dose with NaN or infinite values. Before, one NaN was stored as about 2,000,000,000 Gy and rounded every other dose in the file to whole Gy, without an error.
- `register_auto` finds the shift when the dose reaches the edge of the image. Before, it returned exactly (0, 0, 0) without warning in that case, so the film was compared unregistered: the zeros filled in outside the image made the cost jump at any movement. Fields that lie inside the image are unaffected.
- `ANNCalibration.fit` no longer keeps networks that never trained. Some started with the output closed and predicted 0 Gy everywhere, which pulled the ensemble's dose low: about 22 % at 8 to 9 Gy on synthetic data with the default settings. A network that fits no better than a constant is now retrained, and `fit` raises `ValueError` if that keeps failing. Loading a saved calibration that contains such a network warns; **fit it again** (#130).
- `ANNCalibration` raises `ValueError` naming the argument for `n_hidden`, `n_ensemble` or `max_iter` that is not an integer >= 1, and in `fit` for `pixels` not (N, 3), `doses` not (N,), fewer than 2 points, non-finite values or negative doses; `predict` before `fit` raises `ValueError` instead of `AttributeError` (#121).
- `LateralCorrection.load`, `ANNCalibration.load` and `MultigaussianCalibration.load` raise a `ValueError` naming the file (and the missing key) for a file that is not JSON or is incomplete, like `Calibration.load`; `--lateral` with such a file prints a one-line `Error:` and exits 1 instead of a traceback (#122).
- `generate_report` raises `ValueError` when `reference_dose` or the gamma map does not have the dose map's shape, and `FileNotFoundError` when the output folder does not exist, before any file is created. Before, a misaligned reference gave a plausible but wrong PDF (#124).
- `load_tiff_averaged` raises `ValueError` listing the files and their DPI when the scans differ in DPI (0.5 % tolerance), instead of keeping the first scan's DPI and giving a wrong pixel size; the result is marked `dpi_assumed` if any input was (#123).
- Float RGB TIFFs are scaled by one factor for all channels. Before, each channel was divided by 65535 only if its own maximum exceeded 1.0, so a dark channel of a 16-bit-count float scan stayed unscaled next to the other two (#117).
- `DoseProfile` raises `ValueError` unless `position_mm` and `dose` are 1-D, equally long and non-empty, and `compare_profiles` raises `ValueError` for an evaluated profile with fewer than 2 points, instead of obscure numpy and scipy errors later (#114).
- `extract_row_profile`, `extract_col_profile` and `extract_line_profile` raise `ValueError` for a `pixel_size_mm` that is not finite and > 0 (zero gave duplicate positions and NaN in `compare_profiles`) and for a dose map that is not 2-D (#113).
- `gamma_2d` warns (`UserWarning`) when no points can be evaluated (reference maximum zero or not finite, or nothing above the dose threshold) and returns early with an all-NaN map instead of dividing by zero; results for valid inputs are unchanged. `generate_report` shows "n/a" for an all-NaN dose map without numpy warnings (#110).
- Fitting a calibration with fewer than 3 dose points raises a `ValueError` (the model has 3 parameters) instead of a scipy `TypeError`, and `Calibration.load` raises a `ValueError` naming the file and the missing key for a calibration file that is not JSON or is incomplete. `calibrate`, `solve` and `batch-qa` report both as one-line errors (#107).
- `gamma`, `report`, `export-dicom` and `export-sr` print a one-line `Error:` and exit 1 instead of a traceback when an input `.npy` is missing, unreadable or not numeric, when the dose maps are not 2-D (export-dicom: 2-D or 3-D) or differ in shape, and, with `solve` and `calibrate`, when the `-o` folder does not exist (#106).
- `compare_profiles` warns when reference positions lie outside the evaluated profile's range, where the evaluated dose is extrapolated rather than measured. Values are unchanged (#104).
- `MickeSolver`, `WeightedSolver`, `SmoothedPerturbationSolver`, `solve_perturbation` and `fit_dose_and_perturbation` raise `ValueError` naming `n_iterations` unless it is an integer >= 1. Before, 0 or a negative value silently skipped the Gauss-Newton loop and a float gave a bare `TypeError` (#102).
- `register_auto`, `register_manual` and `apply_rigid_transform` validate their inputs and raise `ValueError` naming the argument: `pixel_size_mm` must be finite and > 0, `max_shift_mm` and `max_angle_deg` finite and >= 0, `dose_threshold_pct` in [0, 100], images 2-D, and `register_auto` doses finite. Before, a zero pixel size gave `ZeroDivisionError` and negative limits an obscure scipy error (#99).
- Loading a TIFF with one or two channels no longer fails with a bare `IndexError`: a single-channel (H, W, 1) array loads as grayscale and a two-channel array raises a `ValueError` asking for an RGB or grayscale scan (#98).
- `Calibration.from_arrays` validates doses and pixel values before sorting, so
  errors name the caller's index and value; mismatched array lengths now raise a
  `ValueError` naming the lengths instead of a numpy error.
- Web API: a non-DICOM RT Plan upload to the SR (or RT Dose) export endpoint now
  returns 422 naming the RT Plan instead of 500; the check lives in `_select_geometry`.
- `resample_to_film` warns (`UserWarning`) with the number of film pixels that fall
  outside the dose grid and are filled with 0 Gy, and raises `ValueError` for a
  non-positive or non-finite `film_pixel_size_mm`, a non-positive `film_shape`
  entry, or a `slice_index` out of range.
- A missing `--lateral` correction file in `calibrate`, `solve` or `batch-qa` now
  exits 1 with `Error: <path> not found` instead of a traceback.

### Added
- `benchmarks/measured_film.py` checks every dose solver on one real scanned film with a known dose and a treatment plan. Results and limits are in `benchmarks/measured_film.md`. It is one sample film, not a validation.
- The `DoseMap.uncertainty` documentation says what the value means for each method, and that it never includes calibration error.
- `batch-qa` takes `--ref-plane axial|coronal|sagittal` with `--ref-position-mm MM`, and `extract_plane` does the same in Python, to compare a film with the plane of the dose volume it lay in. Before, a dose volume always gave its axial slice with the highest dose, without saying so, which is the wrong plane for a film across a beam from above. That is still the default, now with a warning naming the slice.
- `chromadose gamma`, `report`, `batch-qa` and `export-sr` take `--local` for a local dose criterion: a percentage of the reference dose at each point instead of its maximum. AAPM TG-218 sets its pass limits for global gamma and describes local gamma as the more sensitive check. Results without `--local` are unchanged (#139, #152).
- `RTDose` has `orientation` and `slice_positions_mm`, read from the file. `resample_to_film(film_origin_mm=...)` raises `ValueError` for a dose that is not axial with columns along +x and rows along +y, which it used to place wrongly without a message.
- `chromadose gamma` and `batch-qa` take `--align-mm MAX`, which moves the reference onto the film before gamma and reports the shift; `gamma --save-reference` keeps the moved reference for `report` and `export-sr`. On the sample film in this repo, 3%/3mm gamma goes from 43% (centred) to 99.9% (moved 1.7 mm, 8.0 mm and 0.8 degrees). Off by default, because it hides a real setup error of that size.
- `resample_to_film(..., film_origin_mm=(x, y))` places the film in patient
  coordinates: the dose axes come from the RT Dose `ImagePositionPatient`
  (centre of the first voxel, DICOM PS3.3 C.7.6.2.1.1) and the film axes from
  the patient (x, y) of the first film pixel, with columns along x and rows
  along y. Default (None) is unchanged, centred with the origin warning.
  `chromadose batch-qa --film-origin-mm X Y` passes it for DICOM references
  (ignored with a note for a `.npy` reference).
- `chromadose report` takes `--criteria` and `--threshold`, as `chromadose gamma` does. Before, the PDF always showed 3%/3mm, whatever had been used for the gamma analysis (#140).
- `load_rt_plan_reference(path)` returns the (SOPClassUID, SOPInstanceUID) of an
  RT Plan file. `chromadose export-dicom --rtplan plan.dcm` now uses it to write
  `ReferencedRTPlanSequence`, so the RT Dose file is DICOM-conformant and no
  longer raises the non-conformance warning. A bad plan file exits with a
  message (code 1).
- Web `POST /api/export/rtdose` with an uploaded RT Plan now writes
  `ReferencedRTPlanSequence` (via `load_rt_plan_reference`); an unreadable plan
  returns 422. Without a plan the export is unchanged.
- `chromadose solve --method multigaussian|ann --cal <file>` loads the method's
  own calibration JSON (checked against its `type` field; a mismatch exits 2)
  and solves with it. `batch-qa` and the other methods are unchanged.
- `GammaResult` has `mean_gamma` and `max_gamma_found`, and `chromadose gamma` prints both: two films with the same pass rate can fail very differently. A maximum at the cap is printed as `>= 2.00` (#143).
- `make_solver(method, calibration=None)` returns a ready solver instance for
  all six methods; `ann` and `multigaussian` take their calibration object and
  raise `TypeError` if it is missing or of the wrong type. `get_solver` is
  unchanged.
- `MultigaussianCalibration.to_dict`/`from_dict`/`save`/`load`: store a
  Multigaussian calibration as JSON (`type`, `version`, doses, pixel samples)
  and load it back with identical results.
- `ANNCalibration.to_dict`/`from_dict`/`save`/`load`: store a trained ANN
  calibration as JSON (`type`, `version`, architecture, normalisation and the
  weights of every ensemble member, no pickle) and load it back with identical
  predictions.

### Deprecated
- `calibrate --dpi` is ignored and prints a warning. It will be removed in 1.0.

## [0.10.0] — 2026-12-11

### Added
- **`WeightedSolver`** (`--method weighted`): Micke's channel-common
  perturbation model fitted by generalised least squares, with each channel
  weighted by its inverse noise variance. Optional normal prior on the
  perturbation (`perturbation_sd`), as in Méndez et al. (2014).
- **`SmoothedPerturbationSolver`** (`--method smoothed`): fits the perturbation
  per pixel, smooths the map spatially (`smoothing_mm`, default 1 mm), and
  refits the dose with it held fixed, after the anticorrelated noise reduction
  of dual-energy CT. Lowest dose noise of all solvers in simulation; not yet
  validated on measured film.
- `estimate_pixel_noise` estimates per-channel pixel noise from a film.

### Changed (dose results differ from 0.9.x)
- **Micke solver now implements Micke et al. (2011).** It solves, per pixel,
  for a perturbation factor shared by all channels and returns the mean of
  the corrected channel doses. The previous solver minimised the pixel-space
  residual over dose alone, with no perturbation term, so it did not correct
  nonuniformity (±3% thickness gave about ±7.5% dose error). The perturbation
  map is returned as `metadata["disturbance"]`; `uncertainty` is now the RMS
  spread of the corrected channel doses.
- **Multigaussian mean response uses the rational model** (or a PCHIP spline
  for dose-independent channels such as the pre-irradiation scan) instead of
  piecewise-linear interpolation, which biased doses by up to about 9% with a
  sparse calibration. `mean_model="linear"` keeps the old behaviour.
- **Multigaussian covariance** is interpolated linearly in Sigma (always
  positive definite), with the inverse and log-determinant computed from it,
  instead of interpolating the inverse and log-determinant separately.
- **Multigaussian uncertainty** now includes the 1/2 in the negative
  log-likelihood, so it is a standard uncertainty; previously it was too small
  by a factor of at least sqrt(2).
- Multigaussian searches up to 1.5x the maximum calibrated dose (was clipped
  at the maximum), refines to well below 1 mGy, and no longer holds an
  N x n_grid array in memory.
- `MultigaussianCalibration.from_film_rois` takes evenly spaced pixels from
  each ROI when equalising sample counts, rather than the first rows.

### Added
- **Lateral scanner response correction** (`chromadose.calibration.LateralCorrection`),
  following Lewis & Chan (Med. Phys. 2015): a per-channel affine map of pixel
  values to the bed centre, fitted jointly from two or more uniform films read
  at several lateral positions (doses need not be known), with linear, PCHIP or
  polynomial interpolation across the bed, an optional quadratic term, a
  covariance-based uncertainty, and JSON save/load. `from_strips` fits from
  long uniform strips. Applied to the `FilmScan` before any solver, so it works
  with Micke, Mayer, Multigaussian and ANN. CLI: `chromadose lateral-fit`, and
  `--lateral` on `calibrate`, `solve` and `batch-qa`. Validated by simulation
  only (`benchmarks/lateral_simulation.py`); no measured lateral data yet.
- `metadata["out_of_range"]` on Micke and Multigaussian dose maps, marking
  pixels above the calibrated dose range.
- `MultigaussianSolver.solve` rejects a 6-channel calibration with a clear error.
- Tests for nonuniformity rejection, Multigaussian interpolation bias and
  uncertainty calibration against empirical scatter.

### Fixed
- ANN module cited a non-existent "GANN, Phys. Med. Biol. 2025" paper; it now
  cites Chang et al., Sci. Rep. 2025, and says the architecture differs.

### Added
- IEC 61217 beam geometry can now be stamped into exports: `save_dicom_dose`
  and `save_dicom_sr` accept a `geometry` argument (RT Dose records the gantry /
  collimator / couch angle attributes; the SR gains a "Beam geometry" section).
  The `export-dicom` and `export-sr` CLI commands take `--rtplan` to pull that
  geometry from an RT Plan's first treatment beam.
- `chromadose batch-qa` CLI command: solve many films with a shared
  calibration and optionally gamma-compare each against a single reference
  (`.npy` or DICOM RT Dose), writing per-film dose/gamma maps and a
  `summary.csv`
- DICOM RT Dose **export**: `chromadose.io.save_dicom_dose` writes a measured
  dose map (2D or 3D, in Gy) to a valid RT Dose file that round-trips through
  `load_dicom_dose` and DICOM-aware treatment planning systems. Dose is stored
  as uint32 with a `DoseGridScaling` factor, as TPS systems do.
- `chromadose export-dicom` CLI command wrapping `save_dicom_dose`
- DICOM Structured Report (SR) export for QA documentation:
  `chromadose.io.save_dicom_sr` writes a Comprehensive SR documenting the
  dosimetry method, gamma analysis (criteria, pass rate, points
  evaluated/passed, dose threshold) and dose statistics as coded content items.
  `chromadose.io.read_dicom_sr` reads the document back into a flat dict.
- `chromadose export-sr` CLI command wrapping `save_dicom_sr` (computes the
  gamma section from `--measured` / `--reference`)
- IEC 61217 beam geometry support: a `BeamGeometry` type
  (`chromadose.BeamGeometry`) holding gantry / collimator / couch angles (plus
  beam name/number, energy, SSD) in the IEC 61217 convention, with range
  validation.
- `chromadose.io.load_beam_geometry` reads beam geometry from a DICOM RT Plan
  (first control point of each beam; treatment beams only by default).
- `chromadose plan-geometry` CLI command listing an RT Plan's beam angles.

### Fixed
- Pixel size no longer silently defaults to 1.0 mm (#18). Gamma converts the
  distance-to-agreement from mm to pixels, so a wrong scale changes the pass
  rate. `batch-qa` now derives it per film from the TIFF resolution (warning if
  the file has none); `gamma`, `report`, `export-dicom` and `export-sr` still
  fall back to 1.0 mm for `.npy` input but warn. TIFF loading now honours the
  ResolutionUnit tag (centimetre scans were read as pixels/inch) and no longer
  reads resolution-less files as 1 dpi; `FilmScan.dpi_assumed` flags a fallback.
  Web API: `pixel_size_mm` is now required on `/api/gamma`, `/api/export/rtdose`
  and `/api/export/sr` (contract change), `/api/solve` returns `pixel_size_mm`
  and `dpi_assumed`, and the UI fills the field from the scan.
- `FitParams.dose` divided by `pixel - s` with no guard, so a pixel on the
  response asymptote `s` raised a divide-by-zero warning and, in Mayer's solver,
  produced a NaN pixel. Mayer carried its own guard, but it used `np.sign`, which
  is `0` for an exact zero and left the division unprotected. There is now one
  guard in `FitParams` (the denominator is held at 1e-10 in magnitude with its
  sign preserved; NaN input stays NaN), shared through a new
  `FitParams.ddose_dpixel`. Ordinary pixel values are unaffected (#19)
- `chromadose --version` reported a hard-coded `1.0.0`; it now reports the
  installed package version (`chromadose.__version__`)
- `chromadose solve --method multigaussian` was advertised in the CLI help
  and docs but raised `ValueError` (the file-based CLI has no Multigaussian
  calibration object). The `solve` method choices are now restricted to the
  methods the CLI actually supports (`micke`, `mayer`), and the docs point to
  the Python API for Multigaussian/ANN

## [0.9.1] — 2026-04-11

Polish release. No new features — tightens the type-checking gate, cleans up
PyPI metadata, and adds CI coverage for mypy.

### Added
- `Documentation` URL in PyPI metadata pointing at the live mkdocs site
- mypy strict type-check step in the CI workflow (runs on Python 3.11/3.12/3.13)
- mypy overrides for scipy, matplotlib, tifffile, and pydicom (treated as
  untyped to avoid missing-stub noise)

### Changed
- `warn_return_any` disabled globally: numpy's typing surface returns `Any`
  from most array operations, which fights with strict mode on every
  function that returns an `NDArray`
- `chromadose.calibration.Calibration.plot_curves` now imports `Axes` and
  `Figure` from `matplotlib.axes` / `matplotlib.figure` directly, rather
  than relying on the runtime `plt.Axes` / `plt.Figure` aliases
- `tight_layout(rect=[...])` calls in `io/report.py` use tuple literals
  to match the typed signature

### Fixed
- `core.image._extract_dpi` now narrows `tif.pages[0]` to `TiffPage` via
  isinstance — `TiffFrame` doesn't carry `.tags`
- `methods.ann` casts `rng.integers(...)` to `int` before passing as seed;
  `NDArray` annotations in the L-BFGS-B inner closure now specify the
  element type
- `analysis.registration.cost` annotates its `params` argument with the
  numpy element type

## [0.9.0] — 2026-04-11

First public release on PyPI. Version `0.9.0` is a release candidate for
`1.0.0`; the major bump is reserved for the peer-reviewed publication and
clinical validation study.

### Added
- Initial public release
- `DISCLAIMER.md` — research-use-only / not-a-medical-device statement
- `SECURITY.md` — vulnerability and numerical-defect reporting policy
- `CONTRIBUTING.md` — contributor guide
- `CODE_OF_CONDUCT.md` — Contributor Covenant v2.1
- `CHANGELOG.md` — this file
- README disclaimer banner linking to DISCLAIMER.md
- Module docstring disclaimer in `chromadose/__init__.py`
- Four multichannel film dosimetry methods:
  - **Micke** (Micke, Lewis, Yu 2011) — Newton refinement
  - **Mayer** (Mayer et al. 2012) — analytical optimisation with disturbance correction
  - **Multigaussian** (Mendez et al. 2018) — MLE on multivariate Gaussian, first open-source implementation
  - **ANN** (Chang et al. 2025) — neural network with ensemble uncertainty
- 6-channel Multigaussian variant with pre-irradiation scan support
- Calibration framework with red/green/blue channel fitting
- Gamma analysis (configurable dose/distance criteria)
- Image registration and dose profile extraction
- DICOM RT Dose import with automatic resampling to film grid
- PDF report generation
- CLI entry point (`chromadose`)
- Method comparison utility
- mkdocs-material documentation site with method guides and API reference
- 92 tests across all methods, calibration, gamma, DICOM, profiles, registration, CLI, and reports
- mypy strict type checking, ruff linting and formatting
- Modern Python 3.11+ with minimal dependencies (numpy, scipy, tifffile, matplotlib, pydicom)
- MIT licence
