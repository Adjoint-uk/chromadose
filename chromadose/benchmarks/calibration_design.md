# Which films does a new lot need? A simulated design study

Every new film lot needs its own calibration, usually 6 to 8 films. This study asks how few would do, and which doses
they should get, if the calibration also uses past lots. Reproduce with
`uv run python benchmarks/calibration_design.py` from the `chromadose/` folder (about four minutes on four cores).

**Everything here is simulated.** The numbers say which design to test on real lots. They are not an accuracy claim
for chromadose, and nothing here supports clinical use. See `DISCLAIMER.md`.

## Result

All designs include an unexposed film of the new lot. Test films are read at 0.5 to 6 Gy.

| Films of the new lot | Past lots used | Mean absolute dose error | Extra over full calibration | Calibration error alone, RMS | Lots with calibration error above 2 % |
|---|---|---|---|---|---|
| Full: 0, 0.5, 1, 2, 3, 5, 7, 10 Gy | none | 1.24 % | | 0.62 % | 0 % |
| 0 Gy only | 10 | 10.09 % | 8.85 points | 12.27 % | 92 % |
| 0 and 3 Gy | 10 | 1.53 % | 0.29 points | 1.28 % | 10 % |
| 0 and 3 Gy | none | 1.90 % | 0.66 points | 1.53 % | 18 % |
| 0, 2 and 8 Gy | 10 | 1.36 % | 0.12 points | 0.96 % | 2.6 % |
| 0, 2 and 8 Gy | none | 1.40 % | 0.16 points | 1.03 % | 3.9 % |

Monte Carlo standard errors of the extra error are 0.01 points, except 0.13 for the unexposed film alone. The study
plan's target is an extra error of at most 0.5 points.

- **One exposed film should get 2 to 4 Gy.** The extra error is 0.29 to 0.31 points there, and rises to 0.48 at 1 Gy
  and 0.65 at 10 Gy.
- **Two exposed films should get 1.5 to 2 Gy and 5 to 8 Gy.** These pairs are within 0.01 points of each other. For
  readings up to 10 Gy, 2 and 8 Gy is the best pair.
- **Past lots matter with one film and hardly with two.** An unexposed film and two exposed ones already fix a curve
  with three parameters per channel. Pooling then saves 0.04 points; with one film it saves 0.37.
- **Few past lots are enough, if they are like the new one.** With one film the extra error is 0.31 points with 4 past
  lots, 0.29 with 10 and 0.27 with a perfectly known population.
- **Rescaling another lot's curve through two points does not replace this.** With 0 and 3 Gy films it gives a mean error of
  6.1 %. This is the recalibration step of the one-scan protocol, which was designed for a curve of the *same* lot;
  the test says nothing against that use.

## Which assumptions matter

Extra error over a full calibration under the same assumption, in percentage points, with 10 past lots. The last column is
how many test readings fall within the stated 1-sigma uncertainty (68 % is right) with one exposed film.

| Simulated world | One film, 3 Gy | Two films, 2 and 8 Gy | Within 1 sigma |
|---|---|---|---|
| Baseline | 0.29 | 0.12 | 68 % |
| Lot spread halved | 0.25 | 0.12 | 68 % |
| Lot spread x 1.5 | 0.31 | 0.13 | 68 % |
| Channels vary together between lots (r = 0.8) | 0.29 | 0.12 | 68 % |
| Channel noise doubled | 0.33 | 0.16 | 68 % |
| New lot 3 SD away from past lots | 0.46 | 0.16 | 63 % |
| Film thickness error doubled | 0.49 | 0.14 | 68 % |
| Calibration dose error 1.5 % instead of 0.5 % | **0.57** | 0.27 | 68 % |
| Curve 1 % off the rational form | **0.62** | 0.34 | 53 % |
| Curve 2 % off the rational form | **0.97** | **0.71** | 43 % |

**The shape of the curve is the weak point, not the spread between lots.** If the real response departs from
`(r + sD)/(t + D)` by 1 % of net optical density, the stated uncertainty is too small for every design: with the full
calibration only 55 % of readings fall within 1 sigma. In the one measured 7-dose calibration in this repository (`gafchromic2.nb`),
single points at 1 Gy and above sit 0.1 to 3.4 % off the fit, film noise included. So the model needs a term for curve shape before
its uncertainty can be trusted, and real multi-lot scans are needed to size that term.

## Shipped solvers on the same films

Mean absolute dose error at 0.5 to 6 Gy with the full calibration, on simulated images of 160 lots (40 x 40 pixel
patches, 0.4 % pixel noise).

| Mayer | Weighted | Multigaussian | Micke | This study's estimator |
|---|---|---|---|---|
| 1.53 % | 2.00 % | 2.39 % | 2.45 % | 1.24 % |

The study's estimator is told the true size of the thickness and channel noise, and the shipped solvers are not. Multigaussian
learns its covariance from pixels inside one patch per dose, so it never sees how thickness differs between films.

## Model

`multilot_simulator.py` states the model and the source of every size. In short: each lot has its own rational curve per
channel; each film has a thickness error common to the channels, an independent error per channel and, for calibration films, a
delivered-dose error. The central curves are fits to the measured film in `gafchromic2.nb`.

| Quantity | Size | Source |
|---|---|---|
| Net optical density between lots | about 10 % at 6 Gy (red, green), 16 Gy (blue) | 14 EBT3 lots, [Liu et al. 2023](https://doi.org/10.1002/mp.16593) |
| Optical density between films of a lot | 0.7 % | under 1 % in a [recent review](https://pmc.ncbi.nlm.nih.gov/articles/PMC12672139/) |
| Independent error per channel | 0.2 % | scan to scan 0.09 to 0.17 %, [Lewis and Devic 2015](https://www.osti.gov/scitech/biblio/22482334) |
| Scan session | 0.3 % | [2024 EBT3 and EBT-XD study](https://doi.org/10.1007/s13246-024-01430-z) |
| Pixel noise, 150 dpi | 0.4 % | [Mendez et al. 2016](https://arxiv.org/abs/1608.05254) |
| Delivered calibration dose, film to film | 0.5 % | assumed |
| Unexposed value and high-dose limit between lots | 2 % and 5 % | assumed |

Liu et al. also report under 1.7 % variation above 10 Gy, which this model does not reproduce (it gives 7 % in red
at 16 Gy). Their spread includes five years of scanner and handling changes, so it may overstate the spread between lots.

- *Pooled* fits the population to the past lots' full calibrations by empirical Bayes, then updates it with the new lot's
  films. *Own* uses the same films with a very loose prior centred on a typical EBT3 curve.
- Test films are scanned in a later session, corrected with a second scan of the *same* unexposed strip. A fresh strip
  would bring its own thickness error into every reading.

## What it does not cover

- No lateral scanner response, film ageing or growth after irradiation, and one scanner only.
- The estimator knows the true noise sizes. On real film they must be estimated too.
- Test doses are exact, so a real comparison will show larger errors than these.
- Uniform patches only: no steep gradients and no clinical fields.
