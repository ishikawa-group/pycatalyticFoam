"""pycatalyticfoam：catalyticFoam（OpenFOAM + OpenSMOKE++）の PyTorch 版ソルバー（GPL-3.0-or-later）。"""

from .convergence import CheckTolerances, Convergence, NonConvergenceError
from .geometry import Reactor
from .result import Result
from .solver import CatalyticFoam

__all__ = ["CatalyticFoam", "CheckTolerances", "Convergence", "Electrolyzer", "FuelCell", "NonConvergenceError",
           "Reactor", "Result"]


def __getattr__(name):
    # 燃料電池（pyopenfuelcell）は使うときだけ読み込む。触媒反応器だけを使うときの読み込みを増やさない
    if name in ("FuelCell", "Electrolyzer"):
        import pyopenfuelcell

        return getattr(pyopenfuelcell, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.2.0.dev0"
