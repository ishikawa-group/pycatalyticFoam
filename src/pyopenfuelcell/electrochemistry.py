"""電極反応の速度（体積型 Butler–Volmer）と平衡電位（Nernst）。

openFuelCell2 の ``activationOverpotentialModels/ButlerVolmer`` と ``nernstModels/standard`` と同じ式：

- 平衡電位 E [V]：E = (Σ ν_i G_i(p, T) + R T ln Q) / (n F)。ν は化学種の量論係数（生成が正）、n は電子の量論係数
  （符号付き。燃料極の酸化 H2 + O²⁻ → H2O + 2e⁻ で +2、空気極の還元 0.5 O2 + 2e⁻ → O²⁻ で −2）。
  Q = Π max(X_i, X_min)^ν_i（モル分率だけ。圧力の効果は G_i(p, T) に入る）。
- 過電圧 η [V]：η = φ_e − φ_i − E（電子の電位 − イオンの電位 − 平衡電位）。上流と同じく緩和係数 r で
  η ← (1 − r) η_old + r η_new とし、|η| を ``max_eta`` で抑える。
- 体積あたりの反応電流 j [A/m3]：j = j0 Π (c_k / c_ref,k)^ξ_k s^γ [exp(n α F η / R T) − exp(−n (1 − α) F η / R T)]。
  c_k = X_k ρ / W [mol/m3]。s は気相の体積分率（単相では 1）。指数の引数は ``max_exp_arg`` で抑える。
  燃料極（n > 0）では η > 0 で j > 0（酸化）、空気極（n < 0）では η < 0 で j > 0（還元）。
- 電位の方程式への寄与（Newton 線形化、上流の ``jPrime``・``jSource``）：
  電子の側 S_e = −sign(n) j、イオンの側 S_i = −S_e（電流の湧き出し ∇·i = S [A/m3]）。
  j' = |n| F / (R T) × j0 (...) × [α exp(+) + (1 − α) exp(−)] ≥ 0。
  電子の電位の式 −∇·(σ∇φ_e) + j' φ_e = S_e + j' (φ_i + E + η)、イオンも同様に S_i + j' (φ_e − E − η)。
  展開点は緩和した後の η（上流と同じ）。
- 化学種の生成速度 [mol/(m3 s)]：ν_i j / (|n| F)。

全部の触媒セルをまとめたテンソル演算で評価する（セルごとの Python の繰り返しは無い）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .gas import F_CONST, R_GAS, GasMixture

__all__ = ["F_CONST", "R_GAS", "ElectrodeReaction", "nernst_potential", "water_gas_shift"]


def nernst_potential(gas: GasMixture, stoich: dict[str, float], n_e: float, p, T, X,
                     x_min: float = 1.0e-6) -> torch.Tensor:
    """平衡電位 E [V] (C,)。stoich は気相の化学種の量論係数（電子 ``e`` を含めない）。"""
    G = gas.gibbs(p, T)  # (C, n) [J/mol]
    dG = torch.zeros_like(T)
    lnQ = torch.zeros_like(T)
    for name, nu in stoich.items():
        k = gas.index(name)
        dG = dG + nu * G[:, k]
        lnQ = lnQ + nu * torch.log(torch.clamp(X[:, k], min=x_min))
    return (dG + gas.R * T * lnQ) / (n_e * gas.F)


@dataclass
class ElectrodeReaction:
    """1 つの電極の反応（触媒層のゾーン 1 つ）。

    - ``stoich``：気相の化学種の量論係数（生成が正）。``n_e``：電子の量論係数（符号付き）。
    - ``reactants``：濃度依存に使う化学種 → (ξ, c_ref [mol/m3])。
    - ``j0``：交換電流密度 [A/m3]（体積あたり）。``alpha``：移動係数。``gamma``：気相の体積分率の指数。
    - ``relax``：過電圧の緩和係数。
    """

    name: str
    fluid: str
    electron: str
    ion: str
    zone: str
    stoich: dict[str, float]
    n_e: float
    reactants: dict[str, tuple[float, float]]
    j0: float
    alpha: float = 0.5
    gamma: float = 1.5
    relax: float = 0.9
    max_eta: float = 5.0  # [V]（上流 ButlerVolmer の既定 maxEta）
    max_exp_arg: float = 50.0  # 上流の既定 maxExpArg
    x_min: float = 1.0e-6
    # 実行時の状態（触媒セルごと）
    eta: torch.Tensor | None = field(default=None, repr=False)
    j: torch.Tensor | None = field(default=None, repr=False)
    E: torch.Tensor | None = field(default=None, repr=False)

    def equilibrium(self, gas, p, T, X):
        return nernst_potential(gas, self.stoich, self.n_e, p, T, X, self.x_min)

    def evaluate(self, gas: GasMixture, phi_e, phi_i, p, T, Y, rho, s=None):
        """触媒セルの値（すべて (Cc,)、Y は (Cc, n)）から反応電流と電位の式への寄与を求める。

        返り値：辞書 ``S_e, S_i, jprime, jsource_e, jsource_i`` (Cc,) [A/m3, A/(m3 V)]。
        ``self.eta``・``self.j``・``self.E`` を更新する。
        """
        X = gas.mole_fractions(Y)
        E = self.equilibrium(gas, p, T, X)
        eta_new = phi_e - phi_i - E
        if self.eta is None or self.eta.shape != eta_new.shape:
            self.eta = torch.zeros_like(eta_new)  # 上流の初期値（η = 0）
        eta = (1.0 - self.relax) * self.eta + self.relax * eta_new
        eta = torch.clamp(eta, -self.max_eta, self.max_eta)
        W = gas.mean_W(Y)
        coeff = torch.ones_like(T)
        for name, (ksi, c_ref) in self.reactants.items():
            c = X[:, gas.index(name)] * rho / W
            coeff = coeff * torch.pow(c / c_ref, ksi)
        if s is not None:
            coeff = coeff * torch.pow(s, self.gamma)
        prefactor = self.j0 * coeff
        f = gas.F / (gas.R * T)
        n = self.n_e
        arg_f = torch.clamp(n * self.alpha * f * eta, -self.max_exp_arg, self.max_exp_arg)
        arg_r = torch.clamp(-n * (1.0 - self.alpha) * f * eta, -self.max_exp_arg, self.max_exp_arg)
        e_f, e_r = torch.exp(arg_f), torch.exp(arg_r)
        j = prefactor * (e_f - e_r)
        jprime = abs(n) * f * prefactor * (self.alpha * e_f + (1.0 - self.alpha) * e_r)
        sign = 1.0 if n > 0 else -1.0
        S_e = -sign * j
        S_i = -S_e
        self.eta, self.j, self.E = eta, j, E
        return {
            "S_e": S_e,
            "S_i": S_i,
            "jprime": jprime,
            "jsource_e": S_e + jprime * (phi_i + E + eta),
            "jsource_i": S_i + jprime * (phi_e - E - eta),
        }

    def heat(self, gas: GasMixture, p: torch.Tensor, T: torch.Tensor, Y: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, torch.Tensor]:
        """反応熱 [W/m3] とその温度微分 [W/(m3 K)]（上流 ``activationOverpotentialModel::Qdot``・``dQdotdT``）：

            q = j (sign(n) η − T ΔS / (|n| F)),  ∂q/∂T = −j ΔS / (|n| F)

        ΔS = Σ ν_i S_i（反応の式の化学種、電子を除く）。最後に評価した j・η を使う。

        - ``Y`` を渡す（既定の使い方）：S_i を部分モルエントロピー S_i(p, T) − R ln x_i とする（x_i の下限は
          Nernst の式と同じ ``x_min``）。Nernst の式の活量の項 RT ln Π x_i^ν と整合し、両極の発熱と Joule 熱の和が
          I (−ΔH / (2F) − V) に等しくなる（エネルギーが保存する）。
        - ``Y=None``：上流と同じく純物質のエントロピー S_i(p, T)（混合のエントロピーを含めない）。上流は Nernst の式に
          活量の項を含めるので、両極の和が I RT/(2F) ln Π x_i^(−ν) だけずれる（水素が多い燃料では発熱が過大）。
        """
        S = gas.entropy(p, T)
        if Y is not None:
            X = torch.clamp(gas.mole_fractions(Y), min=self.x_min)
            S = S - gas.R * torch.log(X)
        dS = torch.zeros_like(T)
        for name, nu in self.stoich.items():
            dS = dS + nu * S[:, gas.index(name)]
        sign = 1.0 if self.n_e > 0 else -1.0
        tds = dS / (abs(self.n_e) * gas.F)
        return self.j * (sign * self.eta - T * tds), -self.j * tds

    def species_rates(self, gas: GasMixture) -> torch.Tensor:
        """化学種の生成速度 [mol/(m3 s)] (Cc, n)：ν_i j / (|n| F)。"""
        rates = torch.zeros(self.j.shape[0], len(gas.names), dtype=self.j.dtype, device=self.j.device)
        for name, nu in self.stoich.items():
            rates[:, gas.index(name)] = nu * self.j / (abs(self.n_e) * gas.F)
        return rates


def water_gas_shift(gas: GasMixture, T: torch.Tensor, Y: torch.Tensor,
                    rho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CO + H2O ⇌ CO2 + H2 の生成速度 [kg/(m³ s)] と発熱 [W/m³]（反応領域のセル）。

    run/SOFC_CO_H2 の reversibleArrheniusReaction。濃度は kmol/m³、A は 0.001 m³/(kmol s)、
    Ta は 100 K。気体のモル数が変わらないので Kc = Kp。上流の laminar の瞬時速度を使い、
    Qdot は OpenFOAM の化学反応と同じく 298.15 K の生成エンタルピーで評価する。
    """
    nu = T.new_zeros(len(gas.names))
    h2, steam, co, co2 = (gas.index(sp) for sp in ("H2", "H2O", "CO", "CO2"))
    nu[h2] = nu[co2] = 1.0
    nu[steam] = nu[co] = -1.0
    inv_kc = torch.exp(((gas.h_over_RT(T) - gas.s_over_R(T)) * nu).sum(-1))
    c = rho[:, None] * Y / (1000.0 * gas.W)
    rate = 0.001 * torch.exp(-100.0 / T) * (c[:, co] * c[:, steam] - inv_kc * c[:, co2] * c[:, h2])
    molar = 1000.0 * rate[:, None] * nu
    hf = gas.R * 298.15 * gas.h_over_RT(T.new_full((1,), 298.15))
    return molar * gas.W, -(molar * hf).sum(-1)
