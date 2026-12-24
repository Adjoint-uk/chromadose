# Lateral Scanner Response Correction

!!! info "References"
    Lewis D, Chan MF. "Correcting lateral response artifacts from flatbed scanners for radiochromic film dosimetry." *Med. Phys.* 2015;42(1):416-429. PMID: 25563282.

    Guo L, Wang KK-H. "Explicit pixel-value correction of lateral response artifacts in radiochromic film dosimetry: evaluation of single-, double-, and triple-channel methods." arXiv:2609.27224 (2026).

    van Battum LJ, Huizenga H, Verdaasdonk RM, Heukelom S. "How flatbed scanners upset accurate film dosimetry." *Phys. Med. Biol.* 2016;61(2):625-649.

## The artefact

A flatbed scanner reads the same film differently depending on where it lies across the bed, perpendicular to the scan direction (along the CCD array). The effect grows towards the edges of the bed and with dose, and it differs between colour channels: for EBT3/EBT4 it is smallest in red and largest in blue. Uncorrected, it biases dose by several percent 5-10 cm off centre (Guo and Wang report mean profile errors of 3% in red, 10% in green and 29% in blue for EBT4, falling to 1.5%, 1.4% and 5% with correction).

Multichannel methods do **not** remove it. Micke and Mayer remove a perturbation that is common to all channels, and the lateral artefact is not; Multigaussian treats it as a shift of the mean that its calibration never saw. It has to be corrected in the pixel values before any solver runs.

## Model

Lewis and Chan showed that, for each channel $k$, the pixel value a film would give at the bed centre is an affine function of the value it gives at lateral position $x$, with coefficients that depend on $x$ but not on dose:

$$p_k^{\text{centre}} = A_k(x) + B_k(x)\, p_k(x), \qquad A_k(0) = 0,\; B_k(0) = 1.$$

chromadose writes this as an additive correction, $p^{\text{centre}} = p + g_0(x) + g_1(x)\,p$, with $g_0 = A$ and $g_1 = B - 1$. Setting `response_order=2` adds $g_2(x)\,p^2$ for a scanner whose correction is not affine in pixel value; this is an extension of the published model (in the spirit of Guo and Wang's "full" correction) and needs three or more dose levels.

## Fitting

The coefficients are fitted from films at two or more dose levels, each read at several lateral positions. **Doses need not be known**, only that each film is uniform. All films and positions are fitted together by linear least squares, with the unknown centre value of each film as a free parameter. This uses every measurement, rather than the two anchor films (unexposed and 8-16 Gy) of the original paper, and gives a covariance for the coefficients.

Between measured positions the coefficients are interpolated:

| `interpolation` | Between positions | Source |
|---|---|---|
| `"linear"` (default) | linear interpolation of $A$, $B$ | Lewis and Chan 2015 |
| `"pchip"` | monotone cubic (PCHIP) | Guo and Wang 2026 |
| `"polynomial"` | each $g_m(x)$ a polynomial in $x$ with no constant term (`degree`, default 4) | smooth fit; does not need a reading at the centre |

Outside the measured range the edge values are held, with a warning, so commission the full width you will use.

### Protocols

**Moved pieces (recommended).** Expose small pieces uniformly (for example 0, 2, 5 and 10 Gy) and scan each at several lateral positions, ideally in a cyclic shift so every piece is read everywhere, as Lewis and Chan and Guo and Wang did. Beam and film nonuniformity cancel because the same piece is read at every position.

```python
import numpy as np
from chromadose.calibration import LateralCorrection

positions = np.array([-90, -60, -30, 0, 30, 60, 90])  # mm from bed centre
# ROI means: (n_pieces, n_positions, 3), NaN where a piece was not read
lat = LateralCorrection.fit(positions, roi_means)
print(lat.summary())       # rms residual per channel: compare with your ROI noise
lat.save("lateral_epson_ebt3_landscape.json")
```

**Long strips.** Strips exposed to a large uniform field and laid across the bed (the layout OMG Dosimetry uses). Any nonuniformity of the exposure along the strip is read as scanner response, so use a flat field or correct for its profile first.

```python
from chromadose.core.image import load_tiff

strips = [load_tiff(p) for p in ["strip_0Gy.tif", "strip_3Gy.tif", "strip_8Gy.tif"]]
lat = LateralCorrection.from_strips(strips, origin_mm=-110.0, bin_mm=5.0)
```

`origin_mm` is the lateral position, relative to the bed centre, of the centre of the first pixel along the lateral image axis (`axis=1`, columns, by default). Leave it as `None` if each scan was centred on the bed.

## Applying it

Correct **every** film before it is used, calibration films included, so all pixel values refer to the bed centre. Then use any solver as usual:

```python
lat = LateralCorrection.load("lateral_epson_ebt3_landscape.json")
film = lat.apply(load_tiff("treatment.tif"), origin_mm=-60.0)

dose_map = MickeSolver().solve(film, calibration)          # or Mayer
dose_map = MultigaussianSolver(mg_cal).solve(film, calibration)
```

For ROI means read off centre (for example a calibration patch at $x = 40$ mm), use `lat.correct_values(values, 40.0, "red")`.

From the command line:

```bash
chromadose lateral-fit --strips s0.tif s3.tif s8.tif --origin-mm -110 -o lateral.json
chromadose calibrate --films cal*.tif --doses 0 0.5 1 2 4 8 --lateral lateral.json -o cal.json
chromadose solve --film plan.tif --cal cal.json --lateral lateral.json --lateral-origin-mm -60
```

The correction belongs to the scanner, film model and film orientation (landscape and portrait need separate corrections), not to a film lot, so one correction serves many calibrations.

## Uncertainty

`lat.correction_std(values, x, channel)` gives the standard uncertainty of the corrected pixel value due to the fitted correction, from the least-squares covariance (exact for linear and polynomial interpolation, approximate for PCHIP). It is NaN when the fit has no residual degrees of freedom (for example two films and the node model). It is not yet propagated into the solvers' dose uncertainty.

## Validation (simulation only)

!!! warning "No measured multichannel lateral data yet"
    chromadose has not yet been checked against measured lateral scans. The numbers below are from a simulated scanner, in `benchmarks/lateral_simulation.py`.

The simulated artefact is deliberately not the fitted model: a dose- and channel-dependent change of optical density, quadratic in lateral position with a small asymmetry, $OD_x = OD_c + (\alpha_k + \beta_k OD_c)u^2 + \gamma_k OD_c u$ with $u = x/100$ mm, which is not affine in pixel value. Its size is set to give uncorrected errors of the order reported in the papers above. Commissioning used four pieces (0, 2, 5, 10 Gy) at seven positions from -90 to 90 mm; test patches were at 0.5-8 Gy from -100 to 100 mm.

Mean absolute dose error over doses and positions within ±90 mm (worst position after the slash):

**Systematic error only (no noise):**

| Solver | Ideal scanner | No correction | Lewis (linear) | PCHIP | Polynomial |
|---|---|---|---|---|---|
| Red only | 0.00 | 2.3 / 11 % | 0.14 / 0.5 % | 0.14 / 0.5 % | 0.13 / 0.5 % |
| Micke | 0.00 | 18 / 100 % | 0.89 / 2.8 % | 0.23 / 1.2 % | 0.16 / 0.6 % |
| Mayer | 0.00 | 8.5 / 37 % | 0.54 / 1.3 % | 0.18 / 0.6 % | 0.15 / 0.6 % |
| Multigaussian | 0.00 | 5.2 / 24 % | 0.22 / 0.7 % | 0.17 / 0.7 % | 0.14 / 0.7 % |

**With noise** (0.4% independent pixel noise per channel, 1% channel-common thickness variation, commissioning ROI noise $2\times10^{-4}$; patch means of 60 pixels):

| Solver | Ideal scanner | No correction | Lewis (linear) | PCHIP | Polynomial |
|---|---|---|---|---|---|
| Red only | 0.5 / 2.2 % | 2.6 / 12 % | 0.5 / 2.4 % | 0.5 / 2.2 % | 0.5 / 2.1 % |
| Micke | 1.0 / 3.8 % | 18 / 93 % | 1.2 / 4.7 % | 0.9 / 5.1 % | 0.9 / 5.2 % |
| Mayer | 0.7 / 2.4 % | 8.4 / 36 % | 0.9 / 3.4 % | 0.7 / 2.4 % | 0.7 / 2.5 % |
| Multigaussian | 0.4 / 2.3 % | 2.8 / 17 % | 0.5 / 1.7 % | 0.5 / 1.9 % | 0.5 / 1.7 % |

With correction, every solver's mean error is within 0.3 percentage points of its "ideal scanner" floor, the error set by noise and by the solver itself. (The higher Micke and Mayer floors are not a lateral effect: both amplify independent channel noise at low dose.)

What this shows: the correction brings the mean systematic error below 1% within the commissioned range for every solver, even when the true artefact is not of the fitted form. Linear interpolation between positions 30 mm apart leaves up to 0.9% on average, and 2.8% at worst, with Micke; PCHIP or polynomial interpolation leaves about 0.2% or less on average and 1.2% at worst. Micke suffers most from the artefact and gains most from a smooth interpolation, because it averages the channels without weighting and blue, which responds least to dose, carries the largest lateral error. 10 mm beyond the commissioned range, where the edge values are held, noise-free errors reach 3% (red only), 5% (Multigaussian), 9% (Mayer) and 22% (Micke), so commission the full width you will use.

These numbers were rerun in December 2026 with response curves fitted to a measured film. The earlier ones used curves in which the green channel got brighter with dose, and wrongly made Mayer the most sensitive solver.

## Room for later work

The correction acts on the mean response. The scanner also changes noise across the bed, and after correction the noise is scaled by $B_k(x)$. Modelling the lateral dependence of the covariance as well as the mean (for Multigaussian) and propagating `correction_std` into dose uncertainty are natural next steps, as is a joint fit of lateral and calibration parameters across film lots.
