"""Dose solving methods for chromadose."""

from chromadose.methods.ann import ANNCalibration, ANNSolver
from chromadose.methods.base import DoseSolver
from chromadose.methods.mayer import MayerSolver
from chromadose.methods.micke import MickeSolver
from chromadose.methods.multigaussian import MultigaussianCalibration, MultigaussianSolver
from chromadose.methods.weighted import SmoothedPerturbationSolver, WeightedSolver

__all__ = [
    "ANNCalibration",
    "ANNSolver",
    "DoseSolver",
    "MayerSolver",
    "MickeSolver",
    "MultigaussianCalibration",
    "MultigaussianSolver",
    "SmoothedPerturbationSolver",
    "WeightedSolver",
    "get_solver",
    "make_solver",
]

_SOLVERS: dict[str, type] = {
    "micke": MickeSolver,
    "mayer": MayerSolver,
    "weighted": WeightedSolver,
    "smoothed": SmoothedPerturbationSolver,
}


def get_solver(method: str) -> type:
    """Get a dose solver class by method name.

    Parameters:
        method: One of "micke", "mayer", "weighted", "smoothed".

    Returns:
        The solver class (not an instance).
        Note: "multigaussian" and "ann" require special calibration objects
        and should be instantiated directly.
    """
    method = method.lower()
    if method not in _SOLVERS:
        available = ", ".join(sorted(_SOLVERS.keys()))
        raise ValueError(f"Unknown method '{method}'. Available: {available}")
    return _SOLVERS[method]


def make_solver(method: str, calibration: ANNCalibration | MultigaussianCalibration | None = None) -> DoseSolver:
    """Build a ready-to-use dose solver instance by method name.

    Parameters:
        method: One of "micke", "mayer", "weighted", "smoothed", "ann",
            "multigaussian".
        calibration: Method-specific calibration object. Required for "ann"
            (an ``ANNCalibration``) and "multigaussian" (a
            ``MultigaussianCalibration``). Ignored for the other methods.

    Returns:
        A solver instance with default parameters.

    Raises:
        ValueError: If the method is unknown.
        TypeError: If "ann" or "multigaussian" is given a missing or wrongly
            typed calibration.
    """
    key = method.lower()
    if key == "ann":
        if not isinstance(calibration, ANNCalibration):
            raise TypeError(f"Method 'ann' requires an ANNCalibration, got {type(calibration).__name__}")
        return ANNSolver(calibration)
    if key == "multigaussian":
        if not isinstance(calibration, MultigaussianCalibration):
            raise TypeError(
                f"Method 'multigaussian' requires a MultigaussianCalibration, got {type(calibration).__name__}"
            )
        return MultigaussianSolver(calibration)
    if key not in _SOLVERS:
        available = ", ".join(sorted([*_SOLVERS, "ann", "multigaussian"]))
        raise ValueError(f"Unknown method '{key}'. Available: {available}")
    solver: DoseSolver = _SOLVERS[key]()
    return solver
