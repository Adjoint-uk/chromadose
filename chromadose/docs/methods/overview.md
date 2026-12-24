# Dosimetry Methods

chromadose implements six multichannel film dosimetry methods. All share the same calibration model — the rational function $\text{pixel}(D) = \frac{r + sD}{t + D}$ — but differ in how they combine information from multiple color channels to estimate dose.

## Comparison

| Method | Year | Approach | Speed | Error on a known dose | Best for |
|---|---|---|---|---|---|
| [Micke](micke.md) | 2011 | Channel-common perturbation (nonuniformity correction) | 0.6s | -1.6 % (-2.4 to -0.7) | Reference method, as in FilmQA Pro |
| [Mayer](mayer.md) | 2012 | Linearised Micke, analytical | 0.04s | -0.4 % (-1.4 to +0.7) | Speed-critical applications |
| [Weighted](weighted.md) | 2014 | Noise-weighted joint fit (Méndez 2014 with a free or normal perturbation) | 0.5s | -1.2 % (-2.1 to 0.0) | Lower noise than Micke, same correction |
| [Smoothed perturbation](weighted.md#smoothedperturbationsolver) | — | Weighted fit with the perturbation map smoothed spatially | 0.9s | -1.2 % (-2.1 to 0.0) | Lowest noise in simulation; checked on one film only |
| [Multigaussian](multigaussian.md) | 2018 | Maximum likelihood (MLE) | 5s | +0.9 % (-0.4 to +2.8) | Research; needs per-pixel ROI samples |
| [ANN](ann.md) | 2025 | Neural network | ~1s | **+8.6 %** (+6.1 to +11.5) | Research with many calibration doses; reads high with few |

*Times measured on a 550x500 pixel film image.*

**Where the error column comes from.** One scanned sample film with a strip given 3.13 Gy that was not used in the calibration. The calibration had four doses (0, 0.692, 1.383 and 3.688 Gy). The first figure uses the whole strip; the range is for nine choices of a smaller area. That range is as wide as the differences between the first five methods, so **this film does not rank them**. It does show that the neural network should not be used with so few calibration doses. This is a check on one film, not a validation: method, limits and the comparison with a treatment plan are in [the benchmark notes](https://github.com/Adjoint-uk/chromadose/blob/main/chromadose/benchmarks/measured_film.md).

## Unified API

All methods share the same interface:

```python
solver = SomeMethod()
dose_map = solver.solve(film, calibration)

# Every method returns:
dose_map.dose          # (H, W) dose in Gy
dose_map.uncertainty   # (H, W) per-pixel uncertainty (meaning differs by method, see below)
dose_map.dose_r        # (H, W) red channel dose
dose_map.dose_g        # (H, W) green channel dose
dose_map.dose_b        # (H, W) blue channel dose
dose_map.method        # "micke", "mayer", "weighted", "smoothed", "multigaussian", or "ann"
```

## Lateral scanner response

Flatbed scanners read films differently across the bed, and differently in each channel, so no multichannel method removes the effect on its own. Correct the films first with the [lateral scanner correction](lateral.md) (Lewis and Chan 2015), then use any solver:

```python
film = LateralCorrection.load("lateral.json").apply(film, origin_mm=-60.0)
```

## What `uncertainty` means

The field is not yet comparable across methods:

- **Micke**: RMS spread of the corrected channel doses (a consistency measure).
- **Mayer**: the residual error RE of Mayer et al. (eq. 2).
- **Weighted, smoothed**: standard uncertainty from pixel noise in the linearised model.
- **Multigaussian**: standard uncertainty from the likelihood curvature, given the calibration's noise model. Calibration-curve uncertainty is not included.
- **ANN**: standard deviation across the ensemble.
