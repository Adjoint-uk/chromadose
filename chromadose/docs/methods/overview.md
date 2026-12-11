# Dosimetry Methods

chromadose implements four multichannel film dosimetry methods. All share the same calibration model — the rational function $\text{pixel}(D) = \frac{r + sD}{t + D}$ — but differ in how they combine information from multiple color channels to estimate dose.

## Comparison

| Method | Year | Approach | Speed | Best for |
|---|---|---|---|---|
| [Micke](micke.md) | 2011 | Channel-common perturbation (nonuniformity correction) | 0.6s | Reference method, as in FilmQA Pro |
| [Mayer](mayer.md) | 2012 | Linearised Micke, analytical | 0.04s | Speed-critical applications |
| [Multigaussian](multigaussian.md) | 2018 | Maximum likelihood (MLE) | 5s | Research; needs per-pixel ROI samples |
| [ANN](ann.md) | 2025 | Neural network | ~1s | Batch-independent calibration |

*Times measured on a 550x500 pixel film image.*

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
dose_map.method        # "micke", "mayer", "multigaussian", or "ann"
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
- **Multigaussian**: standard uncertainty from the likelihood curvature, given the calibration's noise model. Calibration-curve uncertainty is not included.
- **ANN**: standard deviation across the ensemble.
