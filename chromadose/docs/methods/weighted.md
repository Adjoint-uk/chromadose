# Weighted and smoothed-perturbation solvers

Two solvers that use the same per-pixel model as [Micke](micke.md), a thickness
or scanner perturbation shared by all channels, but handle noise better.

In log pixel space the model is linear in the perturbation:

$$
\ln p_k = \ln f_k(D) + \delta + \varepsilon_k, \qquad
\varepsilon_k \sim N\!\left(0, \sigma_k^2 / p_k^2\right)
$$

where $f_k$ is the calibrated response of channel $k$, $\delta = \ln\Delta$ the
common perturbation and $\sigma_k$ the pixel noise.

## WeightedSolver

Fits $D$ and $\delta$ per pixel by generalised least squares, weighting each
channel by its inverse noise variance. Micke averages channel doses with equal
weight, so a noisy channel (blue at low dose) adds noise; weighting removes that
excess, about 1.7x at low dose in simulation.

```python
from chromadose.methods import WeightedSolver

dose_map = WeightedSolver().solve(film, calibration.result)              # perturbation free
dose_map = WeightedSolver(perturbation_sd=0.01).solve(film, cal.result)  # 1% normal prior
```

`perturbation_sd` sets a normal prior on $\delta$. The default, infinity, leaves
it free (Micke's correction); 0 removes it (an inverse-variance weighted channel
combination); a finite value is the normal model of
[Méndez et al. 2014](https://arxiv.org/abs/1401.1603).

## SmoothedPerturbationSolver

Any pixel-by-pixel correction for $\delta$ costs noise. The cost is
$1/\text{selectivity}$, where selectivity is the sine of the noise-whitened
angle between the dose sensitivity vector $d\ln f/dD$ and the all-ones vector
(the net analyte signal of chemometrics). For EBT3 it is about 2.5x at 0.1 Gy
and rises to about 4x at 8 Gy.

Film thickness varies slowly across a sheet, while pixel noise does not. The
smoothed solver uses that:

1. fit $D$ and $\delta$ per pixel, $\delta$ free, with noise weighting;
2. low-pass filter the $\delta$ map with a Gaussian of `smoothing_mm`, weighting
   each pixel by the precision of its $\delta$;
3. refit $D$ per pixel with the smoothed $\delta$ held fixed.

This is the anticorrelated noise reduction used for dual-energy CT material
images ([Kalender et al. 1988](https://doi.org/10.1109/42.7785)).

```python
from chromadose.methods import SmoothedPerturbationSolver

dose_map = SmoothedPerturbationSolver(smoothing_mm=1.0).solve(film, calibration.result)
dose_map.metadata["disturbance"]      # smoothed perturbation factor
dose_map.metadata["disturbance_raw"]  # per-pixel perturbation factor
```

In simulation (EBT3 curves, 1% thickness variation with a 5 mm correlation
length, 0.2% pixel noise, 150 dpi) the total dose error at 1 Gy was 1.4%,
against 5.3% for Micke, 4.2% for Mayer and 3.2% for Multigaussian. When the
thickness varied on a 1 mm scale it was 2.8%, still the lowest.

!!! warning "Not yet validated on measured film"
    The gain depends on how fast real film thickness varies, which chromadose has
    not measured. The 1 mm default is a starting point. Use a kernel shorter than
    the thickness variation and longer than a few pixels. The film's dpi must be
    right, since the kernel is set in mm.

## Noise

Both solvers need the per-channel pixel noise. Pass it as `noise=` (normalised
pixel units, a scalar or `[r, g, b]`), or leave it out and it is estimated from
the film with `estimate_pixel_noise`, from the median difference between
neighbouring pixels. In an 8-bit scan that median is often zero or one whole
step between pixel values, so the root mean square difference is used instead.

## Uncertainty

`uncertainty` is the standard uncertainty of the dose from pixel noise in the
linearised model. For the smoothed solver it leaves out the error remaining in
the smoothed perturbation. Calibration-curve uncertainty is not included.
