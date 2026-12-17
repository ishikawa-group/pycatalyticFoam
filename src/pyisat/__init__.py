"""pyisat: ISAT（in situ adaptive tabulation）の移植。pycatalyticFoam の一部（GPL-3.0-or-later）。

上流 catalyticFoam の `libraries/isat`（ISATLib、Bracconi・Cuoci・Maestri）と
`solver/isat`（OpenFOAM 側の呼び出し）を写したもの。詳細は mlip-cfd の `docs/pycatalyticfoam/pyisat.md`。

- `ISAT`：二分木・EOA・検索（BTS/BTSR/MRU/MFU/CL）・grow/add・cleanAndBalance（numpy、CPU）
- `IsatChemistry`：catalyticFoam の ISAT 化学（DI をバッチ化する replay 方式つき）
- `read_isat_options`：``isatOptions`` の読み込み（上流の項目名・既定値）
"""
from .catalytic import IsatChemistry, IsatStepStats, heterogeneous_names, homogeneous_names
from .isat import ISAT, IsatCounters
from .mapping import mapping_gradient, numerical_jacobian
from .options import IsatOptions, IsatPhaseOptions, read_isat_options, read_isat_options_file
from .qr import qr_r
from .tree import BinaryTree, Leaf, Node

__all__ = [
    "ISAT",
    "BinaryTree",
    "IsatChemistry",
    "IsatCounters",
    "IsatOptions",
    "IsatPhaseOptions",
    "IsatStepStats",
    "Leaf",
    "Node",
    "heterogeneous_names",
    "homogeneous_names",
    "mapping_gradient",
    "numerical_jacobian",
    "qr_r",
    "read_isat_options",
    "read_isat_options_file",
]
