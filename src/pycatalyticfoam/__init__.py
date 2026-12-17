"""pycatalyticfoam：catalyticFoam（OpenFOAM + OpenSMOKE++）の PyTorch 版ソルバー（GPL-3.0-or-later）。"""

from .convergence import CheckTolerances, Convergence, NonConvergenceError
from .geometry import Reactor
from .result import Result
from .solver import CatalyticFoam

__all__ = ["CatalyticFoam", "CheckTolerances", "Convergence", "NonConvergenceError", "Reactor", "Result"]
__version__ = "0.1.0"
