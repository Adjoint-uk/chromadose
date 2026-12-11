# Multigaussian Method (2018)

!!! success "Open-source implementation"
    As far as we know, chromadose is the first open-source implementation of the Multigaussian method. It has been checked on simulated films but not yet against measured films or the original authors' results.

!!! info "Reference"
    Mendez I, Polsak A, Hudej R, Casar B. "The Multigaussian method: a new approach to mitigating spatial heterogeneities with multichannel radiochromic film dosimetry." *Phys. Med. Biol.* 2018;63(17):175013.

## Theory

Models the full joint probability distribution of pixel values as a multivariate Gaussian at each dose:

$$p(\mathbf{x} | D) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}(D), \boldsymbol{\Sigma}(D))$$

Dose estimation by maximum likelihood:

$$D^* = \arg\min_D \; \tfrac12 \left[ (\mathbf{x} - \boldsymbol{\mu}(D))^T \boldsymbol{\Sigma}(D)^{-1} (\mathbf{x} - \boldsymbol{\mu}(D)) + \ln|\boldsymbol{\Sigma}(D)| \right]$$

The standard uncertainty is the inverse square root of the curvature of this negative log-likelihood at $D^*$.

Key advantages:

- Uses the **full covariance structure** between channels
- Naturally handles **inter-channel correlations**
- Provides **principled uncertainty** from the probabilistic model
- Mendez et al. report 1.0-1.2% standard deviation against a MatriXX array with pre-irradiation channels and lateral scanner correction. Those are their results with their implementation; chromadose has not reproduced them. Apply the [lateral scanner correction](lateral.md) to calibration and treatment films alike.

## How the model is built

- **Mean response $\mu(D)$**: per channel, the Micke rational model fitted to the calibration means where the channel responds to dose, and a monotone cubic (PCHIP) spline otherwise (for example the pre-irradiation channels). Mendez et al. use natural cubic splines. Pass `mean_model="spline"` for splines throughout, or `"linear"` for the piecewise-linear behaviour of 0.9.x, which biased doses by up to about 9% between sparse calibration points.
- **Covariance $\Sigma(D)$**: linear between calibration doses, held constant outside them. A convex combination of covariance matrices stays positive definite, and the inverse and log-determinant are computed from the interpolated matrix, so the three stay consistent.
- **Search**: a 150-point grid over [min calibrated dose, 1.5 x max calibrated dose], then parabolic refinement to well below 1 mGy. Doses above the calibrated range are flagged in `metadata["out_of_range"]`.

## 3-Channel Mode

```python
from chromadose.methods import MultigaussianCalibration, MultigaussianSolver

# Build calibration from ROI pixel samples
mg_cal = MultigaussianCalibration(doses=doses, pixel_samples=samples)

solver = MultigaussianSolver(mg_cal)
dose_map = solver.solve(film, calibration)
```

## 6-Channel Mode (Pre-Irradiation)

When pre-irradiation scans are available, the response vector becomes `[R_pre, G_pre, B_pre, R_post, G_post, B_post]`:

```python
mg_cal = MultigaussianCalibration.from_film_rois(
    doses=doses, films=post_films, rois=rois, pre_films=pre_films,
)

solver = MultigaussianSolver(mg_cal)
dose_map = solver.solve_6channel(film, pre_film, calibration)
```

## Performance

- 550x500 image: about **5 s** (3-channel)
- On simulated films with known noise, the reported uncertainty matches the scatter of repeated estimates to within a few percent.
