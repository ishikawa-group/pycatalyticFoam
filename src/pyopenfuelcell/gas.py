"""燃料電池の気相の物性（理想気体の多成分混合物）。

openFuelCell2 の SOFC 例題（``constant/{fuel,air}/thermophysicalProperties``）と同じ物性モデル：
- 熱力学：JANAF（NASA 7 係数）。OpenFOAM の ``janaf`` と同じく、T < Tcommon で低温側、それ以外で高温側。
- 状態方程式：完全気体 ρ = p W / (R T)。
- 粘度：Sutherland。混合物の係数は質量分率で重み付けした As・Ts（OpenFOAM ``sutherlandTransport::operator+=``）。

単位は SI（分子量は kg/mol、圧力 Pa、温度 K）。化学種のデータは ``SPECIES`` に足せば使える。
係数はセル全体のテンソルで評価する（GPU 上でそのまま動く）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

R_GAS = 8.314462618  # 気体定数 [J/(mol K)]
F_CONST = 96485.33212  # Faraday 定数 [C/mol]
P_STD = 1.0e5  # 熱力学の標準圧力 [Pa]（OpenFOAM の Pstd）

__all__ = ["P_STD", "R_GAS", "SPECIES", "GasMixture"]

# 名前: (分子量 [g/mol], Tcommon [K], 高温側 7 係数, 低温側 7 係数, Sutherland As [Pa s / K^0.5], Ts [K])
# 値は openFuelCell2 run/SOFC の thermophysicalProperties から写した。
SPECIES = {
    "H2": (2.01594, 1000.0,
           (3.33728, -4.94025e-05, 4.99457e-07, -1.79566e-10, 2.00255e-14, -950.159, -3.20502),
           (2.34433, 0.00798052, -1.94782e-05, 2.01572e-08, -7.37612e-12, -917.935, 0.68301),
           1.67212e-06, 170.672),
    "H2O": (18.0153, 1000.0,
            (3.03399, 0.00217692, -1.64073e-07, -9.7042e-11, 1.68201e-14, -30004.3, 4.96677),
            (4.19864, -0.00203643, 6.5204e-06, -5.48797e-09, 1.77198e-12, -30293.7, -0.849032),
            1.67212e-06, 170.672),
    # run/SOFC_CO_H2/constant/fuel/thermo。輸送係数は上流の例示値。
    "CO": (28.0106, 1000.0,
           (3.04849, 0.00135173, -4.85794e-07, 7.88536e-11, -4.69807e-15, -14266.1, 6.0171),
           (3.57953, -0.000610354, 1.01681e-06, 9.07006e-10, -9.04424e-13, -14344.1, 3.50841),
           1.67212e-06, 170.672),
    "CO2": (44.01, 1000.0,
            (4.63651, 0.00274146, -9.95898e-07, 1.60387e-10, -9.16199e-15, -49024.9, -1.9349),
            (2.35681, 0.00898413, -7.12206e-06, 2.4573e-09, -1.42885e-13, -48372, 9.9009),
            1.67212e-06, 170.672),
    "O2": (31.9988, 1000.0,
           (3.69758, 0.00061352, -1.25884e-07, 1.77528e-11, -1.13644e-15, -1233.93, 3.18917),
           (3.21294, 0.00112749, -5.75615e-07, 1.31388e-09, -8.76855e-13, -1005.25, 6.03474),
           1.67212e-06, 170.672),
    "N2": (28.0134, 1000.0,
           (2.92664, 0.00148798, -5.68476e-07, 1.0097e-10, -6.75335e-15, -922.798, 5.98053),
           (3.29868, 0.00140824, -3.96322e-06, 5.64152e-09, -2.44486e-12, -1020.9, 3.95037),
           1.67212e-06, 170.672),
}


@dataclass
class GasMixture:
    """化学種の並び ``names`` の混合物。テンソルは (化学種,) か (セル, 化学種)。"""

    names: list[str]
    W: torch.Tensor  # 分子量 [kg/mol] (n,)
    t_common: torch.Tensor  # (n,)
    a_high: torch.Tensor  # (n, 7)
    a_low: torch.Tensor  # (n, 7)
    As: torch.Tensor  # (n,)
    Ts: torch.Tensor  # (n,)
    R: float = R_GAS
    F: float = F_CONST

    @classmethod
    def from_names(cls, names, device="cpu", dtype=torch.float64) -> GasMixture:
        unknown = [n for n in names if n not in SPECIES]
        if unknown:
            raise KeyError(f"no gas data for species {unknown}; add them to pyopenfuelcell.gas.SPECIES")
        rows = [SPECIES[n] for n in names]
        t = lambda x: torch.tensor(x, dtype=dtype, device=device)
        return cls(list(names), t([r[0] * 1e-3 for r in rows]), t([r[1] for r in rows]),
                   t([r[2] for r in rows]), t([r[3] for r in rows]), t([r[4] for r in rows]),
                   t([r[5] for r in rows]))

    def index(self, name: str) -> int:
        return self.names.index(name)

    # ---------------------------------------------------------------- 組成
    def mole_fractions(self, Y: torch.Tensor) -> torch.Tensor:
        """質量分率 (C, n) → モル分率 (C, n)。"""
        n = Y / self.W
        return n / n.sum(-1, keepdim=True)

    def mass_fractions(self, X: torch.Tensor) -> torch.Tensor:
        """モル分率 (..., n) → 質量分率 (..., n)。化学種の順は names。"""
        mass = X * self.W
        return mass / mass.sum(-1, keepdim=True)

    def mean_W(self, Y: torch.Tensor) -> torch.Tensor:
        """混合物の分子量 [kg/mol] (C,)：1 / Σ Y_i/W_i。"""
        return 1.0 / (Y / self.W).sum(-1)

    def density(self, p: torch.Tensor, T: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """完全気体の密度 [kg/m3]。"""
        return p * self.mean_W(Y) / (self.R * T)

    def viscosity(self, T: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Sutherland の粘度 [Pa s]（As・Ts を質量分率で平均）。"""
        As = (Y * self.As).sum(-1) / Y.sum(-1)
        Ts = (Y * self.Ts).sum(-1) / Y.sum(-1)
        return As * torch.sqrt(T) / (1.0 + Ts / T)

    # ---------------------------------------------------------------- 熱力学（化学種ごと、(C, n)）
    def _coeffs(self, T):
        high = (T[:, None] >= self.t_common[None, :])[..., None]
        return torch.where(high, self.a_high[None], self.a_low[None])

    def h_over_RT(self, T: torch.Tensor) -> torch.Tensor:
        a = self._coeffs(T)
        t = T[:, None]
        return (a[..., 0] + t * (a[..., 1] / 2 + t * (a[..., 2] / 3 + t * (a[..., 3] / 4 + t * a[..., 4] / 5)))
                + a[..., 5] / t)

    def s_over_R(self, T: torch.Tensor) -> torch.Tensor:
        """標準圧力での s°/R。"""
        a = self._coeffs(T)
        t = T[:, None]
        return a[..., 0] * torch.log(t) + t * (a[..., 1] + t * (a[..., 2] / 2 + t * (a[..., 3] / 3 + t * a[..., 4] / 4))) \
            + a[..., 6]

    def cp_over_R(self, T: torch.Tensor) -> torch.Tensor:
        """定圧比熱 c_p/R（化学種ごと、(C, n)）。"""
        a = self._coeffs(T)
        t = T[:, None]
        return a[..., 0] + t * (a[..., 1] + t * (a[..., 2] + t * (a[..., 3] + t * a[..., 4])))

    def cp_mass(self, T: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """混合気の質量あたりの定圧比熱 [J/(kg K)] = Σ Y_i c_p,i（OpenFOAM の JANAF の混合と同じ）。"""
        return (Y * self.cp_over_R(T) * (self.R / self.W)[None]).sum(-1)

    def conductivity(self, T: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """熱伝導率 [W/(m K)]：OpenFOAM の sutherland の修正 Eucken 式 κ = μ c_v (1.32 + 1.77 R/c_v)
        （c_v = c_p − R、R = R_u / W_mix は質量あたり）。"""
        cp = self.cp_mass(T, Y)
        R = self.R / self.mean_W(Y)
        cv = cp - R
        return self.viscosity(T, Y) * cv * (1.32 + 1.77 * R / cv)

    def entropy(self, p: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """純物質のモルエントロピー S_i(p, T) = S°_i(T) − R ln(p / P_STD) [J/(mol K)]（(C, n)）。"""
        return self.R * (self.s_over_R(T) - torch.log(p / P_STD)[:, None])

    def gibbs(self, p: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """純物質のモル Gibbs エネルギー G_i(p, T) = H_i(T) − T S_i(p, T) [J/mol]（(C, n)）。

        S_i(p, T) = S°_i(T) − R ln(p / P_STD)（OpenFOAM の perfectGas と同じく、圧力の効果はエントロピーに入る）。
        エンタルピーは JANAF の絶対値（生成エンタルピーを含む）。
        """
        return self.R * T[:, None] * (self.h_over_RT(T) - self.s_over_R(T) + torch.log(p / P_STD)[:, None])
