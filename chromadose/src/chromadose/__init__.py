"""chromadose — Modern multichannel radiochromic film dosimetry.

RESEARCH USE ONLY — NOT A MEDICAL DEVICE.

chromadose is open-source software for academic research and method
development in radiochromic film dosimetry. It is NOT intended for
diagnosis, treatment planning, or clinical decision-making, and has
not been evaluated by the FDA, MHRA, or any Notified Body under EU MDR.
Clinical use is the sole responsibility of a qualified medical physicist
operating under their institution's QA programme. See DISCLAIMER.md.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

from chromadose.calibration import Calibration, LateralCorrection
from chromadose.core.types import BeamGeometry, CalibrationData, DoseMap, FilmScan

try:
    __version__ = _dist_version("chromadose")
except PackageNotFoundError:  # running from an uninstalled source tree
    __version__ = "0+unknown"
__all__ = ["BeamGeometry", "Calibration", "CalibrationData", "DoseMap", "FilmScan", "LateralCorrection"]
