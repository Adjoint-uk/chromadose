# Neural Network Method (ANN)

!!! info "Reference"
    Chang L-Y, et al. "GANN: a generalized artificial neural network for multichannel radiochromic film dosimetry." *Phys. Med. Biol.* 2025.

!!! warning "Needs many calibration doses"
    On [one measured film](overview.md#comparison) calibrated with four doses, this method read a known 3.13 Gy strip 7.4 % high, while the other methods were within 2 %. With few doses nothing holds the network to a sensible curve between them, and its stated uncertainty did not cover the error.

## Theory

A feedforward neural network that learns the nonlinear mapping from RGB pixel values to dose directly from calibration data. Key advantages:

- No rational function assumption
- Can potentially generalize across film batches
- Uncertainty from ensemble of networks

**Architecture:**

```
Input: [R, G, B] (3 neurons)
  → Hidden 1: 32 neurons, ReLU
  → Hidden 2: 32 neurons, ReLU
  → Output: dose (1 neuron, linear)
```

A negative output is set to 0 Gy when predicting, but not while training. Up to version 0.11.0 it was also set to 0 while training. A network that read zero for a calibration dose then could not learn from it, and some networks stayed at zero over part of the dose range, so the method could read low doses too low. Refit calibrations made with those versions.

## Usage

```python
from chromadose.methods import ANNCalibration, ANNSolver

# Train on calibration data
ann_cal = ANNCalibration(n_hidden=32, n_ensemble=5)
ann_cal.fit(pixels, doses)  # (N, 3), (N,)

# Solve
solver = ANNSolver(ann_cal)
dose_map = solver.solve(film, calibration)
```

## Implementation Details

- Pure numpy/scipy: no PyTorch and no GPU support
- L-BFGS-B optimization with He initialization
- Bootstrap sampling for ensemble diversity
- Uncertainty from standard deviation across ensemble members

## Performance

- Training: depends on data size and `max_iter`
- Inference on 550x500: **~1s** (forward pass through ensemble)
