"""上流の表面速度のうち、実装の誤りが分かっている項だけを解析値に差し替える。"""

import math

import numpy as np

from pyopensmoke.constants import R_J_KMOL


def reference_progress_rates(ref, surf):
    rates = np.array(ref["surface_net_reaction_rates"]).reshape(-1)
    if ref["folder"].endswith("/features/kinetics"):
        # 第1反応 H2 + 2 PT(S) => 2 H(S)。旧参照は被覆率補正の前に MW を掛けている。
        ih2 = surf.gas_species_names.index("H2")
        c = ref["x"][ih2] * ref["P"] / (R_J_KMOL * ref["T"])
        gamma = min(1., .046 / (ref["z"][surf.site_index("H(S)")] + 1e-20))
        collision = c * math.sqrt(R_J_KMOL * ref["T"] / (2 * math.pi * float(surf.mw_all[ih2])))
        rates[0] = collision * gamma / (1 - gamma / 2) * ref["z"][surf.site_index("PT(S)")] ** 2
    return rates
