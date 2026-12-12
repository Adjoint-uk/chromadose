---
title: 'chromadose: multichannel radiochromic film dosimetry in Python'
tags:
  - Python
  - medical physics
  - radiotherapy
  - dosimetry
  - radiochromic film
authors:
  - name: Christopher Finch
    orcid: 0009-0001-9557-890X
    affiliation: 1
affiliations:
  - name: Adjoint Research (Adjoint Ltd), United Kingdom
    index: 1
date: 11 December 2026
bibliography: paper.bib
---

<!--
DRAFT for JOSS, written 2026-12-11, updated 2026-12-12. Items marked TODO
need Chris.
Target length 750-1,750 words (JOSS). Build the PDF with the
"Draft JOSS paper" GitHub Action (.github/workflows/draft-pdf.yml).
-->

# Summary

Radiochromic film darkens in proportion to absorbed radiation dose, and when
scanned on a flatbed colour scanner it gives a two-dimensional dose map at
sub-millimetre resolution. Radiotherapy physicists use it to commission
treatment machines and to check that complex treatment plans are delivered as
planned [@Darafsheh2025]. Turning a scan into dose is a statistical problem:
the red, green and blue channels respond differently to dose, while film
thickness variations, scanner noise and the scanner's position-dependent
response perturb all of them. Several published methods use the three channels
together to separate dose from these perturbations.

`chromadose` is a Python library and command-line tool that implements these
multichannel methods behind one interface. From calibration scans and a film
scan it produces a dose map with a per-pixel uncertainty, then supports gamma
analysis against a reference dose [@Low1998], DICOM RT Dose and Structured
Report export, and PDF reports. It is MIT-licensed, installable from PyPI, and
intended for research and method development, not for clinical decisions.

# Statement of need

Multichannel film dosimetry has a substantial literature but few open
implementations, and most clinical users rely on closed software. Methods are
therefore usually compared by reimplementing them from the papers, which is
slow and error-prone. In preparing `chromadose` we found that small departures
from the published models, such as omitting the shared perturbation term in
the Micke model or interpolating the Multigaussian parameters piecewise
linearly, change doses by several percent. Researchers need implementations
that follow the papers closely, are tested against them, and can be run on
the same data side by side.

`chromadose` serves medical physicists and students who develop, compare or
validate film dosimetry methods, and groups who want a scriptable, auditable
pipeline they can run in-house. It provides:

- **Dose solvers.** The channel-common perturbation model of @Micke2011; its
  linearised analytical form [@Mayer2012]; a noise-weighted joint fit with an
  optional prior on the perturbation, following @Mendez2014; the Multigaussian
  maximum-likelihood method of @Mendez2018; a smoothed-perturbation solver that
  fits the perturbation per pixel, smooths it spatially and refits the dose; and
  a feed-forward neural-network ensemble inspired by @Chang2025.
- **Lateral scanner correction** following @Lewis2015, fitted from uniform
  films read at several bed positions and applied before any solver.
- **A per-pixel uncertainty map** from every solver: a standard uncertainty for
  the likelihood-based solvers, and a measure of channel agreement for Micke
  and Mayer.
- **Analysis and interchange:** 2D gamma, profiles, rigid registration, DICOM RT
  Dose import with resampling onto the film grid, DICOM RT Dose and SR export,
  RT Plan beam geometry, and PDF reports.

# State of the field

Commercial tools dominate clinical use. FilmQA Pro [@FilmQAPro], from the
film's manufacturer, implements a Micke-type triple-channel method, and
Radiochromic.com [@Radiochromiccom] is a regulated cloud service built on the
Multigaussian method. Neither is open, so their implementations cannot be
inspected or extended.

Three open-source Python projects exist. OMG Dosimetry [@OMGDosimetry]
implements the Mayer method with per-pixel lateral correction, registration
and gamma analysis. Dosepy [@Dosepy] offers a desktop interface, lateral
correction and uncertainty analysis. FilmQADose [@FilmQADose] provides single-
and Micke-type multichannel conversion with a desktop interface and plan
comparison, without lateral correction. Each is built around one
conversion method and a clinical workflow.

`chromadose` differs in aim: it is a platform for comparing methods. It
offers the Micke, Mayer, noise-weighted, Multigaussian and smoothed solvers
behind one `solve(film, calibration)` interface with a common output
format. To our knowledge, its Multigaussian solver is the first open-source
implementation. Adding several solvers and shared uncertainty to an existing
project would have meant re-architecting it around a solver abstraction, so we
built a new library. Its file formats (TIFF in, DICOM out) let it sit
alongside the other tools rather than replace them.

# Software design

The library separates four concerns: image loading (`core.image`, which
normalises 8- and 16-bit TIFFs and reads the scan resolution), calibration
(`calibration`, which fits per-channel response models and the lateral
correction and saves them as JSON), dose solving (`methods`), and analysis and
input/output (`analysis`, `io`). Every solver subclasses one base class and
returns the same `DoseMap` (dose, uncertainty and per-solver metadata such as
the perturbation map). Comparing methods therefore takes one loop, and a new
method needs only one class.

Fidelity to the source papers was chosen over speed. The Micke solver solves
the per-pixel nonlinear problem with a shared perturbation instead of the faster
pixel-space approximation. The Multigaussian mean response uses the rational
model rather than linear interpolation, and its covariance is interpolated in
Sigma so that it stays positive definite. Mayer's analytical solution is
available when speed matters. The lateral correction is applied to the scan
before solving, so it composes with every solver.

Numerical work uses NumPy and SciPy [@Harris2020; @Virtanen2020], and
`pydicom` is an optional dependency for DICOM. The test suite (about 200 tests,
run in CI on Python 3.11 to 3.13 with strict type checking) includes simulated
films with known dose, thickness variation and scanner noise, so each solver
is tested against the behaviour its paper describes. The same pipeline is
exposed through a command-line interface for batch QA and through an optional
FastAPI web service, which reuse the library rather than reimplement it.

# Research impact statement

TODO: this section needs real evidence before submission. Candidates:

- Analysis of measured calibration films from a clinical partner (requested
  December 2026), comparing all solvers on the same scans.
- The planned multi-lot calibration study (hierarchical model across film
  lots), for which `chromadose` is the analysis platform.
- Any conference abstract, thesis or external user who has run it.

Simulation studies during development already show that the choice between
published methods, and small departures from them, change dose by several
percent under realistic nonuniformity. That supports the case for a common, tested
implementation, but it is not yet evidence of use.

# AI usage disclosure

<!--
DRAFT written by Claude from the project history, 2026-12-12. Chris: this is
your statement, so correct anything that is wrong or overstated, then delete
this comment.
-->

Generative AI was used extensively in developing `chromadose`. Claude
(Anthropic; Claude Opus models, 2026) wrote most of the code, the tests, the
documentation and a first draft of this paper, and carried out literature
reviews and simulation studies at the author's request.

The author directed the work and made its scientific decisions: setting the
scope of the library, choosing which published methods to implement and which
papers to follow, and deciding which additions to make, namely the lateral
scanner correction of @Lewis2015 and the noise-weighted and smoothed solvers.
When an AI-assisted review of the code against the source papers found
discrepancies, the author decided which to correct, including the missing
shared perturbation term in the Micke solver and the piecewise-linear
interpolation in the Multigaussian solver. The author also chose the research
direction that the library supports (a calibration study across film lots),
sought measured films from a clinical partner, reviewed each change before it
was merged, and decided to publish.

Correctness was checked with tests that encode the published models,
simulation studies with known dose, and comparison with the equations in the
cited papers. The AI-generated text of this paper was reviewed and edited by
the author, who takes responsibility for all of the content.

# Acknowledgements

This work received no external funding.

TODO: any people or clinical partners to thank.

# References
