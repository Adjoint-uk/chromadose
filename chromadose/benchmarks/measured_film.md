# Dose solvers on one measured film

First check of the solvers on a real scanned film instead of simulated ones. Reproduce with
`uv run python benchmarks/measured_film.py` from the `chromadose/` folder (about four minutes on four cores).

**This is one sample film, not a validation.** See the limits below before quoting any number.

## Data

The FilmQA sample set in `imrt_qa_from_Ashland/`: a calibration film with strips at 0, 0.692, 1.383 and 3.688 Gy,
and a dose film that carries a rotational treatment plus its own strips at 0 and 3.13 Gy. The 3.13 Gy strip is not
used in the calibration, so it is an independent check. The planned dose is an image with a maximum of 2.48 Gy.

## 1. Independent strip, 3.13 Gy

| Method | Mean, Gy | Error | Error over 9 choices of area | Pixel SD, Gy | Stated uncertainty, Gy | Pixels within it |
|---|---|---|---|---|---|---|
| Micke | 3.081 | -1.6 % | -2.4 to -0.7 % | 0.043 | 0.011 | 15 % |
| Mayer | 3.117 | -0.4 % | -1.4 to +0.7 % | 0.037 | 0.015 | 34 % |
| Weighted | 3.093 | -1.2 % | -2.1 to 0.0 % | 0.044 | 0.038 | 47 % |
| Smoothed | 3.093 | -1.2 % | -2.1 to 0.0 % | 0.037 | 0.012 | 17 % |
| Multigaussian | 3.157 | +0.9 % | -0.4 to +2.8 % | 0.044 | 0.033 | 51 % |
| ANN | 3.363 | **+7.4 %** | +5.2 to +10.2 % | 0.035 | 0.035 | 0 % |

The nine choices use a third of the strip width for the calibration and a third for the check. Their spread, up to
about 3 %, is as large as the differences between the first five methods, so this film does not rank them.
On the unexposed strip every method reads 0.001 Gy or less.

To separate pixel noise from an error in the dose itself, this table counts pixels within the stated uncertainty of the
strip's **own mean**. A standard uncertainty of the pixel noise should give about 68 %.

| Method | 0.692 Gy | 1.383 Gy | 3.688 Gy | 3.13 Gy (check) |
|---|---|---|---|---|
| Micke | 19 % | 15 % | 15 % | 26 % |
| Mayer | 43 % | 31 % | 29 % | 36 % |
| Weighted | 63 % | 67 % | 63 % | 60 % |
| Smoothed | 31 % | 35 % | 39 % | 26 % |
| Multigaussian | 72 % | 70 % | 70 % | 53 % |
| ANN | 43 % | 87 % | 13 % | 69 % |

## 2. Treatment film against the plan

Absolute dose on a 1 mm grid, global gamma, points above 10 % of the plan maximum. The plan was aligned to the film with
`register_auto` (about 2 mm, 7.5 mm and 0.8 degrees for every method).

| Method | High-dose difference | 3 %/3 mm | 3 %/2 mm | 2 %/2 mm |
|---|---|---|---|---|
| Micke | -3.6 % | 91.8 % | 85.2 % | 71.8 % |
| Mayer | -1.9 % | 99.7 % | 99.1 % | 95.0 % |
| Weighted | -3.2 % | 97.3 % | 94.9 % | 86.4 % |
| Smoothed | -3.2 % | 97.2 % | 94.6 % | 86.0 % |
| Multigaussian | -1.5 % | 99.6 % | 99.0 % | 95.8 % |
| ANN | +3.5 % | 90.7 % | 84.2 % | 79.2 % |

The high-dose difference is the mean film dose over the mean plan dose where the plan is above 80 % of its maximum.
The rates were updated on 24 Dec 2026 for the gamma
calculation of 0.11.0, which interpolates between pixels; the first run gave up to 10 points less at 2 %/2 mm.
Without alignment the 3 %/3 mm rate is 36 to 39 % for every method.

## What it shows

- Five of the six methods read an independent known dose within 2 % using the whole strip, and within 3 % for every
  choice of area.
- **Do not use the ANN with a calibration this small.** Four doses leave it free to go wrong between them: here it
  reads 5 to 10 % high.
- The ANN rows were updated on 24 Dec 2026 for a training fix. Before it, one of the five networks read zero on the
  0.692 Gy calibration strip, so the method read that strip about 20 % low and stated a large uncertainty there. The
  check strip read 8.6 % high. The other methods are unchanged.
- **Only Weighted and Multigaussian state a per-pixel uncertainty that matches the pixel noise** (60 to 72 % of pixels,
  except 53 % for Multigaussian on the check strip). Smoothed states a third to a half of what is seen. For Micke and Mayer
  the value only measures how well the channels agree, and it is much smaller than the noise.
- **No method includes the error of the calibration itself.** That is why fewer pixels fall within the uncertainty of the
  known dose (first table) than of the strip's own mean. Do not read the uncertainty map as the total dose uncertainty.

## What it does not show

- One film pair, one scanner, one lot, one independent dose. No repeats, so nothing about reproducibility.
- The strip doses are taken as printed in the file names. Their own uncertainty is not given.
- The gamma rates compare film and plan together: a plan or delivery error counts against the film. The plan
  scale comes from text in its image, and the alignment was fitted to the same data.
- The film is not corrected for the scanner's lateral response, and four doses is fewer than a clinical calibration.
- Nothing here supports clinical use. See `DISCLAIMER.md`.
