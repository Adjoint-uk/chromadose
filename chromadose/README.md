# chromadose

[![PyPI](https://img.shields.io/pypi/v/chromadose.svg)](https://pypi.org/project/chromadose/)
[![Python](https://img.shields.io/pypi/pyversions/chromadose.svg)](https://pypi.org/project/chromadose/)
[![CI](https://github.com/Adjoint-uk/chromadose/actions/workflows/ci.yml/badge.svg)](https://github.com/Adjoint-uk/chromadose/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-blue)](https://chromadose.adjoint.uk/docs/)
[![Status](https://img.shields.io/pypi/status/chromadose.svg)](https://pypi.org/project/chromadose/)

Modern multichannel radiochromic film dosimetry in Python.

**chromadose** implements all major multichannel film dosimetry methods in one library, with built-in uncertainty estimation, gamma analysis, and PDF reporting.

> ⚠️ **Research use only — not a medical device.** chromadose is open-source
> software for academic research and method development in radiochromic film
> dosimetry. It is **not** intended for diagnosis, treatment planning, or
> clinical decision-making, and has not been evaluated by the FDA, MHRA, or
> any Notified Body under EU MDR. Clinical use is the sole responsibility of
> a qualified medical physicist operating under their institution's QA
> programme. See [DISCLAIMER.md](DISCLAIMER.md) for the full statement.

## Methods

| Method | Reference | Description |
|---|---|---|
| **Micke** | Micke, Lewis, Yu (2011) | Channel-common perturbation removed per pixel (nonuniformity correction) |
| **Mayer** | Mayer et al. (2012) | Linearised, analytical form of the same correction |
| **Weighted** | Mendez (2014) | Noise-weighted fit of dose and perturbation |
| **Smoothed** | [Docs](https://chromadose.adjoint.uk/docs/methods/weighted/) | Weighted fit with the perturbation map smoothed spatially |
| **Multigaussian** | Mendez et al. (2018) | MLE on multivariate Gaussian N(mu(D), Sigma(D)) |
| **ANN** | Chang et al. (2025) | Neural network with ensemble uncertainty |

As far as we know, the Multigaussian implementation is the first open-source version of this method. It has been checked on simulated films and on [one measured sample film](https://github.com/Adjoint-uk/chromadose/blob/main/chromadose/benchmarks/measured_film.md); proper validation on measured films is still to come.

## Quick Start

```python
import chromadose as cd
from chromadose.core.image import load_tiff
from chromadose.methods import MickeSolver

# Load and calibrate
film = load_tiff("treatment_film.tif")
cal = cd.Calibration.from_arrays(
    doses=[0, 0.5, 1, 2, 4, 7, 9],
    red_pixels=red_means,
    green_pixels=green_means,
    blue_pixels=blue_means,
)

# Convert to dose
solver = MickeSolver()
dose_map = solver.solve(film, cal.result)
print(f"Max dose: {dose_map.dose.max():.2f} Gy")
```

## Gamma Analysis

```python
from chromadose.analysis import gamma_2d

result = gamma_2d(
    reference=tps_dose,
    evaluated=dose_map.dose,
    dose_criteria=3.0,        # 3%
    distance_criteria_mm=3.0, # 3mm
    pixel_size_mm=film.pixel_size_mm,  # without it, 1 mm is assumed
)
print(f"Pass rate: {result.pass_rate * 100:.1f}%")
```

## PDF Reports

```python
from chromadose.io import generate_report

generate_report(
    "qa_report.pdf",
    dose_map,
    gamma_result=result,
    reference_dose=tps_dose,
    title="IMRT QA Report",
    patient_id="PATIENT001",
)
```

## CLI

```bash
chromadose calibrate --films cal*.tif --doses 0 0.5 1 2 4 7 9 -o cal.json
chromadose solve --film treatment.tif --cal cal.json --method micke -o dose.npy
# A .npy file has no scale: give the film's pixel size, 25.4 / scan DPI (here 150 dpi)
chromadose gamma --measured dose.npy --reference tps.npy --criteria 3/3 --pixel-size 0.1693
chromadose report --measured dose.npy --reference tps.npy --pixel-size 0.1693 -o report.pdf
```

## Installation

```bash
pip install chromadose
```

Optional extras:
```bash
pip install chromadose[dicom]    # DICOM RT Dose import
pip install chromadose[dev]      # Development tools
```

## Features

- **6 dosimetry methods** with a unified API
- **Uncertainty estimation** built into every method: pixel noise, channel disagreement or ensemble spread, depending on the method. Calibration error is not included
- **2D gamma analysis** (Low 1998) with global/local dose criteria
- **Dose profiles** — row, column, or arbitrary line extraction
- **Film-to-TPS registration** — automatic or manual rigid alignment
- **DICOM RT Dose import** with resampling to film grid
- **PDF QA reports** — dose maps, gamma, profiles in one document
- **CLI** — full pipeline from command line
- **Lateral scanner response correction** (Lewis & Chan 2015), per channel, for every method
- **6-channel Multigaussian** — uses pre-irradiation scans for improved accuracy
- **Fully vectorized** — no per-pixel Python loops
- **Pure Python** — numpy and scipy do the maths; no GPU or PyTorch needed

## Performance

| Method | 550x500 image | Notes |
|---|---|---|
| Mayer | 0.04s | Analytical — fastest |
| Micke | 0.6s | Gauss-Newton on the shared perturbation |
| Multigaussian | 5s | Grid search + parabolic refinement |
| ANN | ~1s | Depends on ensemble size |

## Requirements

- Python >= 3.11
- numpy >= 1.24
- scipy >= 1.10
- tifffile >= 2023.1
- matplotlib >= 3.7

## References

1. Micke A, Lewis DF, Yu X. "Multichannel film dosimetry with nonuniformity correction." *Med. Phys.* 2011;38(5):2523-34.
2. Mayer RR, Ma F, Chen Y, et al. "Enhanced dosimetry procedures and assessment for EBT2 radiochromic film." *Med. Phys.* 2012;39(4):2147-55. doi:10.1118/1.3694100
3. Mendez I, Polsak A, Hudej R, Casar B. "The Multigaussian method: a new approach to mitigating spatial heterogeneities with multichannel radiochromic film dosimetry." *Phys. Med. Biol.* 2018;63(17):175013.
4. Chang L-Y, et al. "GANN: a generalized artificial neural network for multichannel radiochromic film dosimetry." *Phys. Med. Biol.* 2025.
5. Low DA, et al. "A technique for the quantitative evaluation of dose distributions." *Med. Phys.* 1998;25(5):656-61.
6. Lewis D, Chan MF. "Correcting lateral response artifacts from flatbed scanners for radiochromic film dosimetry." *Med. Phys.* 2015;42(1):416-29.

## License

MIT
