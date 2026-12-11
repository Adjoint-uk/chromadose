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
