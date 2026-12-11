# Micke Method (2011)

!!! info "Reference"
    Micke A, Lewis DF, Yu X. "Multichannel film dosimetry with nonuniformity correction." *Med. Phys.* 2011;38(5):2523-34.

## Theory

The defining idea of the method is a perturbation shared by all colour channels, such as film thickness or a scanner effect. Micke et al. work in optical density, where this is an additive offset; in pixel values it is a common scale factor $\Delta$:

$$p_c = \Delta \cdot p_c(D), \qquad p_c(D) = \frac{r_c + s_c D}{t_c + D}$$

Removing the perturbation gives a dose per channel, $D_c(\Delta) = p_c^{-1}(p_c / \Delta)$. For each pixel, $\Delta$ is chosen so that the channel doses agree as closely as possible, and the dose is their mean at that $\Delta$:

$$\Delta^* = \arg\min_\Delta \sum_{c \in \{R,G,B\}} \left[ D_c(\Delta) - \bar D(\Delta) \right]^2, \qquad D = \bar D(\Delta^*)$$

The $\Delta$ map is returned as the film's *disturbance*. [Mayer et al. (2012)](mayer.md) is the linearised solution of the same problem, with the perturbation additive in pixel value rather than in optical density.

!!! warning "Changed in the next release"
    Releases up to 0.9.x shipped a solver under this name that minimised $\sum_c [p_c - p_c(D)]^2$ over dose alone, with no perturbation term. That is a plain least-squares fit and does not correct nonuniformity: a ±3% thickness change moved the dose by about ±7.5%, slightly worse than the red channel alone. The current solver removes a channel-common scale factor exactly.

## Implementation

Gauss-Newton on $\Delta$, vectorised over the whole image (the mean dose is eliminated analytically, so it is a one-parameter problem per pixel). $\Delta$ is bounded to [0.8, 1.25].

## Usage

```python
from chromadose.methods import MickeSolver

solver = MickeSolver()
dose_map = solver.solve(film, calibration)
dose_map.metadata["disturbance"]   # per-pixel perturbation factor
dose_map.metadata["out_of_range"]  # pixels above the calibrated dose range
```

## Notes

- 550x500 image: about **0.6 s**
- `uncertainty` is the RMS spread of the corrected channel doses, a consistency measure rather than a calibrated standard uncertainty.
- The channel doses are averaged without weights, as in the original method, so the less sensitive blue channel adds noise at low dose.
