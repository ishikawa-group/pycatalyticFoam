"""物理定数（OpenSMOKE++ `math/PhysicalConstants.h` と同じ値）。

OpenSMOKE++ と数値を揃えるため、CODATA 最新値ではなく上流の値をそのまま使う。
物質量の単位は kmol（濃度 kmol/m³、表面濃度 kmol/m²、エネルギー J/kmol）。
"""

import math

import torch

R_J_KMOL = 8314.4621  # 気体定数 [J/(kmol K)]
R_J_MOL = 8.3144621  # 気体定数 [J/(mol K)]
R_CAL_MOL = 8.3144621 / 4.18443  # 気体定数 [cal/(mol K)]（OpenSMOKE++ の換算係数 4.18443 をそのまま使う）
R_KCAL_MOL = 8.3144621 / 4184.43  # 気体定数 [kcal/(mol K)]（UBI-QEP の吸着熱で使う）
K_BOLTZMANN = 1.3806504e-23  # ボルツマン定数 [J/K]
N_AVOGADRO_KMOL = 6.0221417930e26  # アボガドロ数 [1/kmol]
P_ATM = 101325.0  # 標準圧力 [Pa]（平衡定数の基準）
PI = math.pi
LN_10 = math.log(10.0)

# 熱拡散比を持たせる軽い化学種の分子量の上限 [kg/kmol]（PhysicalConstants::MAX_MW_THERMALDIFFUSION_RATIOS）
MAX_MW_THERMAL_DIFFUSION_RATIOS = 20.0


@torch.compiler.assume_constant_result
def static_any(mask) -> bool:
    """機構で決まる（実行中に変わらない）真偽マスクの any()。

    torch.compile では定数として扱われ、データ依存の分岐によるグラフの分断を避ける。
    """
    return bool(mask.any())
