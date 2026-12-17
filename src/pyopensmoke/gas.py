"""気相：熱力学（NASA 7 係数）・輸送物性（OpenSMOKE++ の当てはめ式）・気相反応速度。

移植元（catalyticFoam 同梱 OpenSMOKE++, `source/maps/`）：
- `ThermodynamicsMap_CHEMKIN`（cp/R, h/RT, s/R、混合物の cp・h）
- `TransportPropertiesMap_CHEMKIN`（粘度・熱伝導率・混合平均拡散係数・熱拡散比）
- `KineticsMap_CHEMKIN`（Arrhenius、第三体、fall-off（Lindemann/Troe/SRI）、可逆反応）

すべての関数はバッチ先頭（`T: (B,)`, `X: (B, n)`）で、入力を書き換えない。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import MAX_MW_THERMAL_DIFFUSION_RATIOS, P_ATM, R_J_KMOL, static_any
from .stoichiometry import (
    ConcentrationProducts,
    Stoichiometry,
    directional_progress_rates,
    net_progress_rate,
    parse_stoichiometry,
)
from .xmlio import TokenStream, XmlNode


def _tensor_fields_to(obj, device=None, dtype=None):
    """dataclass のテンソル属性（浮動小数は dtype も）を移したコピーを返す。"""
    new = copy.copy(obj)
    for name, value in vars(obj).items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                setattr(new, name, value.to(device=device, dtype=dtype))
            else:
                setattr(new, name, value.to(device=device))
        elif isinstance(value, ConcentrationProducts) or hasattr(value, "_is_pyopensmoke_component"):
            setattr(new, name, value.to(device=device, dtype=dtype))
    return new


# ----------------------------------------------------------------------------
# 熱力学
# ----------------------------------------------------------------------------


@dataclass
class NasaThermo:
    """NASA 7 係数。`T > t_mid` で高温側、それ以外で低温側（上流と同じ判定、範囲外でも外挿）。"""

    a_high: torch.Tensor  # (n, 7)
    a_low: torch.Tensor  # (n, 7)
    t_low: torch.Tensor  # (n,)
    t_mid: torch.Tensor  # (n,)
    t_high: torch.Tensor  # (n,)
    _is_pyopensmoke_component = True

    @classmethod
    def from_opensmoke_coefficients(cls, coeffs: np.ndarray) -> NasaThermo:
        """XML の 1 行 18 個 [高温 7, 低温 7, T_low, T_high, T_mid, MW] から作る。"""
        coeffs = np.asarray(coeffs, dtype=float)
        return cls(
            a_high=torch.as_tensor(coeffs[:, 0:7]),
            a_low=torch.as_tensor(coeffs[:, 7:14]),
            t_low=torch.as_tensor(coeffs[:, 14]),
            t_high=torch.as_tensor(coeffs[:, 15]),
            t_mid=torch.as_tensor(coeffs[:, 16]),
        )

    def to(self, device=None, dtype=None):
        return _tensor_fields_to(self, device, dtype)

    def _select(self, T: torch.Tensor) -> torch.Tensor:
        high = (T[:, None] > self.t_mid[None, :])[..., None]
        return torch.where(high, self.a_high[None], self.a_low[None])  # (B, n, 7)

    def cp_over_R(self, T: torch.Tensor) -> torch.Tensor:
        a = self._select(T)
        t = T[:, None]
        return a[..., 0] + t * (a[..., 1] + t * (a[..., 2] + t * (a[..., 3] + t * a[..., 4])))

    def h_over_RT(self, T: torch.Tensor) -> torch.Tensor:
        a = self._select(T)
        t = T[:, None]
        return (
            a[..., 0]
            + t * (a[..., 1] / 2.0 + t * (a[..., 2] / 3.0 + t * (a[..., 3] / 4.0 + t * a[..., 4] / 5.0)))
            + a[..., 5] / t
        )

    def s_over_R(self, T: torch.Tensor) -> torch.Tensor:
        a = self._select(T)
        t = T[:, None]
        return (
            a[..., 0] * torch.log(t)
            + t * (a[..., 1] + t * (a[..., 2] / 2.0 + t * (a[..., 3] / 3.0 + t * a[..., 4] / 4.0)))
            + a[..., 6]
        )


# ----------------------------------------------------------------------------
# 輸送物性
# ----------------------------------------------------------------------------


@dataclass
class TransportFits:
    """OpenSMOKE++ 前処理器が作る当てはめ係数（`TransportPropertiesMap_CHEMKIN`）。

    - 粘度 η_k [Pa s]・熱伝導率 λ_k [W/(m K)]：ln(物性) = a0 + a1 lnT + a2 lnT² + a3 lnT³
    - 二成分拡散係数：ln(P[bar] D_kj [m²/s]) = d0 + d1 lnT + d2 lnT² + d3 lnT³
    - 熱拡散比（分子量 ≤ 20 の化学種のみ）：θ_kj = t0 + t1 T + t2 T² + t3 T³
    """

    mw: torch.Tensor  # (n,) 当てはめに使った分子量 [kg/kmol]
    eta: torch.Tensor  # (n, 4)
    lam: torch.Tensor  # (n, 4)
    gamma: torch.Tensor  # (n, n, 4) 対称、対角は未使用
    teta: torch.Tensor  # (n_td, n, 4)
    teta_species: torch.Tensor  # (n_td,) 熱拡散比を持つ化学種の番号（0 始まり）
    viscosity_model: str = "Wilke"
    lennard_jones: np.ndarray | None = None  # (n, 3) [質量 kg, σ m, ε/k K]（参考情報）
    _is_pyopensmoke_component = True

    def to(self, device=None, dtype=None):
        return _tensor_fields_to(self, device, dtype)

    @staticmethod
    def _log_poly(coef: torch.Tensor, logT: torch.Tensor) -> torch.Tensor:
        """coef (..., 4), logT (B,) → (B, ...)。"""
        shape = (logT.shape[0],) + (1,) * (coef.dim() - 1)
        lt = logT.reshape(shape)
        return coef[..., 0] + lt * (coef[..., 1] + lt * (coef[..., 2] + lt * coef[..., 3]))

    def species_viscosity(self, T):
        return torch.exp(self._log_poly(self.eta, torch.log(T)))

    def species_conductivity(self, T):
        return torch.exp(self._log_poly(self.lam, torch.log(T)))

    def viscosity(self, T, X):
        """混合物粘度 [Pa s]（`etaMix`、既定は Wilke 則）。"""
        eta = self.species_viscosity(T)  # (B, n)
        M = self.mw
        if self.viscosity_model == "Wilke":
            ratio = torch.sqrt(eta[:, :, None] / eta[:, None, :]) * (M[None, :] / M[:, None]) ** 0.25
            phi = (1.0 + ratio) ** 2 / torch.sqrt(8.0 * (1.0 + M[:, None] / M[None, :]))  # Φ_kj
            denom = torch.einsum("bj,bkj->bk", X, phi)
            return (X * eta / denom).sum(dim=1)
        if self.viscosity_model == "Herning":
            sq = torch.sqrt(M)
            return (X * eta * sq).sum(dim=1) / (X * sq).sum(dim=1)
        if self.viscosity_model == "MathurSaxena":
            return 0.5 * ((X * eta).sum(dim=1) + 1.0 / (X / eta).sum(dim=1))
        raise NotImplementedError(f"粘度の混合則 {self.viscosity_model}")

    def conductivity(self, T, X):
        """混合物熱伝導率 [W/(m K)]（`lambdaMix`：0.5(Σxλ + 1/Σ(x/λ))）。"""
        lam = self.species_conductivity(T)
        return 0.5 * ((X * lam).sum(dim=1) + 1.0 / (X / lam).sum(dim=1))

    def binary_diffusion(self, T, p):
        """二成分拡散係数 D_kj [m²/s]（(B, n, n)、対角は 0）。"""
        logT = torch.log(T)
        p_bar = p / 1.0e5
        inv = p_bar[:, None, None] / torch.exp(self._log_poly(self.gamma, logT))
        n = self.mw.shape[0]
        eye = torch.eye(n, dtype=inv.dtype, device=inv.device, )
        return torch.where(eye.bool()[None], torch.zeros_like(inv), 1.0 / inv)

    def mixture_diffusion(self, T, p, X):
        """混合平均拡散係数 [m²/s]（`gammaMix`）。D_k = (1 − Y_k)/Σ_{j≠k} x_j/D_kj。

        上流と同じく x に 1e-14 を足して正規化し、純物質でも 0 割りしないようにする。
        """
        return self._mixture_from_inverse(X, self._inverse_binary_diffusion(T, p))

    def _inverse_binary_diffusion(self, T, p):
        """組成によらない 1/D_ij。対角の寄与は除く。"""
        n = self.mw.shape[0]
        logT = torch.log(T)
        p_bar = p / 1.0e5
        inv_d = p_bar[:, None, None] / torch.exp(self._log_poly(self.gamma, logT))  # 1/D_kj
        eye = torch.eye(n, dtype=inv_d.dtype, device=inv_d.device).bool()
        inv_d = torch.where(eye[None], torch.zeros_like(inv_d), inv_d)
        return inv_d

    def _mixture_from_inverse(self, X, inv_d):
        n = self.mw.shape[0]
        threshold = 1.0e-14
        xc = (X + threshold) / (1.0 + threshold * n)
        mw_mix = (xc * self.mw).sum(dim=1, keepdim=True)
        s = torch.einsum("bkj,bj->bk", inv_d, xc)
        return (mw_mix - xc * self.mw) / (mw_mix * s)

    def thermal_diffusion_ratios(self, T, X):
        """熱拡散比 θ_k（`tetaMix`）。分子量 ≤ 20 の化学種以外は 0。"""
        out = torch.zeros_like(X)
        if self.teta_species.numel() == 0:
            return out
        t = T[:, None, None]
        c = self.teta
        teta = c[None, ..., 0] + t * (c[None, ..., 1] + t * (c[None, ..., 2] + t * c[None, ..., 3]))  # (B,n_td,n)
        xi = X[:, self.teta_species]  # (B, n_td)
        vals = xi * torch.einsum("bkj,bj->bk", teta, X)
        return out.index_add(1, self.teta_species, vals)

    @classmethod
    def from_opensmoke_text(cls, text: str, n: int, lennard_jones_text: str | None = None,
                            viscosity_model: str = "Wilke") -> TransportFits:
        """`<Transport type="CHEMKIN">` の本文（`ImportCoefficientsFromASCIIFile`）。"""
        ts = TokenStream(text)
        ts.int()  # 熱拡散比を持つ化学種の数（後で分子量から決め直す）
        mw = np.zeros(n)
        lam = np.zeros((n, 4))
        eta = np.zeros((n, 4))
        gamma = np.zeros((n, n, 4))
        teta_rows, teta_species = [], []
        for j in range(n):
            mw[j] = ts.float()
            lam[j] = [ts.float() for _ in range(4)]
            eta[j] = [ts.float() for _ in range(4)]
            for k in range(j + 1, n):
                g = [ts.float() for _ in range(4)]
                gamma[j, k] = g
                gamma[k, j] = g
            if mw[j] <= MAX_MW_THERMAL_DIFFUSION_RATIOS:
                teta_species.append(j)
                teta_rows.append(np.array([ts.float() for _ in range(4 * n)]).reshape(n, 4))
        tag = ts.next()
        if tag != "E":
            raise ValueError("輸送物性ブロックの末尾に E がない")
        lj = None
        if lennard_jones_text is not None and lennard_jones_text.strip():
            lj = np.array(lennard_jones_text.split(), dtype=float).reshape(n, 3)
        return cls(
            mw=torch.as_tensor(mw),
            eta=torch.as_tensor(eta),
            lam=torch.as_tensor(lam),
            gamma=torch.as_tensor(gamma),
            teta=torch.as_tensor(np.array(teta_rows).reshape(len(teta_rows), n, 4)),
            teta_species=torch.as_tensor(np.array(teta_species, dtype=np.int64)),
            viscosity_model=viscosity_model,
            lennard_jones=lj,
        )


# ----------------------------------------------------------------------------
# 気相反応速度
# ----------------------------------------------------------------------------


@dataclass
class FallOffData:
    """fall-off 反応（`KineticsMap_CHEMKIN::FallOffReactions`）。主の Arrhenius が低圧極限 k0。"""

    reaction: torch.Tensor  # (n_fo,) 反応番号（0 始まり）
    lnA_inf: torch.Tensor  # (n_fo,) 高圧極限
    beta_inf: torch.Tensor
    e_over_r_inf: torch.Tensor
    kind: list  # "lindemann" | "troe" | "sri"
    a: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor
    e: torch.Tensor
    eff_minus_one: torch.Tensor  # (n_fo, n_species) 第三体効率 − 1（単一化学種指定のときは 0）
    single_species: torch.Tensor  # (n_fo,) 単一化学種が第三体のとき、その番号、なければ −1
    _is_pyopensmoke_component = True

    def to(self, device=None, dtype=None):
        return _tensor_fields_to(self, device, dtype)


@dataclass
class GasKinetics:
    """気相素反応。速度定数の単位は [kmol, m³, s]。"""

    stoich: Stoichiometry
    lnA: torch.Tensor  # (n_r,) ln|A|
    sign_A: torch.Tensor  # (n_r,) A の符号（負の頻度因子）
    beta: torch.Tensor
    e_over_r: torch.Tensor  # 活性化温度 [K]
    reversible: torch.Tensor  # (n_r,) bool
    thermo_reversible: torch.Tensor  # (n_r,) bool（平衡定数から逆反応）
    explicit_reversible: torch.Tensor  # (n_r,) bool（逆反応の Arrhenius を陽に与える）
    lnA_rev: torch.Tensor  # (n_r,) 陽な逆反応のみ有効
    beta_rev: torch.Tensor
    e_over_r_rev: torch.Tensor
    thirdbody_reaction: torch.Tensor  # (n_tb,) 第三体反応の番号
    thirdbody_eff_minus_one: torch.Tensor  # (n_tb, n_species)
    falloff: FallOffData | None
    nu_net: torch.Tensor = field(init=False)  # (n_species, n_r)
    change_of_moles: torch.Tensor = field(init=False)
    products_forward: ConcentrationProducts = field(init=False)
    products_reverse: ConcentrationProducts = field(init=False)
    _is_pyopensmoke_component = True

    def __post_init__(self):
        self.nu_net = torch.as_tensor(self.stoich.nu_net)
        self.change_of_moles = torch.as_tensor(self.stoich.change_of_moles)
        self.products_forward = ConcentrationProducts(self.stoich.order_forward)
        self.products_reverse = ConcentrationProducts(self.stoich.order_reverse)

    def to(self, device=None, dtype=None):
        new = _tensor_fields_to(self, device, dtype)
        if self.falloff is not None:
            new.falloff = self.falloff.to(device, dtype)
        return new

    @property
    def n_reactions(self) -> int:
        return self.lnA.shape[0]

    def rate_constants(self, T: torch.Tensor) -> torch.Tensor:
        """k_j(T) = sign·exp(lnA + β lnT − E/(RT))（`KineticConstants`）→ (B, n_r)。"""
        logT = torch.log(T)[:, None]
        return self.sign_A * torch.exp(self.lnA + self.beta * logT - self.e_over_r / T[:, None])

    def reaction_rates(self, T, p, c, h_over_RT, s_over_R):
        """正味の反応速度 [kmol/(m³ s)]（`KineticsMap_CHEMKIN::ReactionRates`）→ (B, n_r)。"""
        return net_progress_rate(*self._rate_terms(T, c, h_over_RT, s_over_R))

    def _rate_terms(self, T, c, h_over_RT, s_over_R):
        k = self.rate_constants(T)
        k_mod = self._apply_modifiers(k, *self._modifiers(T, c, k))
        forward = self.products_forward(c)
        reverse = None
        if static_any(self.reversible):
            reverse = self.products_reverse(c)
            factor = self._reverse_factor(T, k, h_over_RT, s_over_R)
            reverse = torch.where(self.reversible, reverse * factor, torch.zeros_like(forward))
        return k_mod, forward, reverse

    def _modifiers(self, T, c, k):
        """第三体・fall-off の対象反応についてだけ、速度定数に掛ける係数を返す。"""
        c_tot = c.sum(dim=1)
        third = falloff = None
        if self.thirdbody_reaction.numel() > 0:
            third = c_tot[:, None] + c @ self.thirdbody_eff_minus_one.T  # (B, n_tb)
        if self.falloff is not None:
            falloff = self._falloff_values(T, c, c_tot, k)
        return third, falloff

    def _apply_modifiers(self, k, third, falloff):
        k_mod = k
        if third is not None:
            k_mod = k_mod * torch.ones_like(k).index_copy(1, self.thirdbody_reaction, third)
        if falloff is not None:
            k_mod = k_mod * torch.ones_like(k).index_copy(1, self.falloff.reaction, falloff)
        return k_mod

    def _reverse_factor(self, T, k, h_over_RT, s_over_R):
        dh = h_over_RT @ self.nu_net  # (B, n_r) ΔH/RT
        ds = s_over_R @ self.nu_net  # ΔS/R
        log_patm_over_rt = torch.log(P_ATM / (R_J_KMOL * T))[:, None]
        u_keq = torch.exp(-ds + dh - log_patm_over_rt * self.change_of_moles)  # 1/Kc
        k_rev_ratio = torch.exp(
            self.lnA_rev + self.beta_rev * torch.log(T)[:, None] - self.e_over_r_rev / T[:, None]
        ) / k
        factor = torch.where(self.thermo_reversible, u_keq,
                             torch.where(self.explicit_reversible, k_rev_ratio, torch.zeros_like(k)))
        return factor

    def _falloff_values(self, T, c, c_tot, k0):
        fo = self.falloff
        k0_fo = k0[:, fo.reaction]
        k_inf = torch.exp(fo.lnA_inf + fo.beta_inf * torch.log(T)[:, None] - fo.e_over_r_inf / T[:, None])
        m_all = c_tot[:, None] + c @ fo.eff_minus_one.T
        single = fo.single_species >= 0
        m_single = c[:, fo.single_species.clamp_min(0)] + 1.0e-16
        M = torch.where(single, m_single, m_all)
        pr = k0_fo * M / k_inf
        t = T[:, None]
        wF = torch.ones_like(pr)
        is_troe = torch.tensor([kd == "troe" for kd in fo.kind], device=pr.device)
        is_sri = torch.tensor([kd == "sri" for kd in fo.kind], device=pr.device)
        if any(kd == "troe" for kd in fo.kind):
            b = torch.where(is_troe, fo.b, torch.ones_like(fo.b))
            cc = torch.where(is_troe, fo.c, torch.ones_like(fo.c))
            d_safe = torch.where(fo.d != 0.0, fo.d, torch.ones_like(fo.d))
            fcent = (1.0 - fo.a) * torch.exp(-t / b) + fo.a * torch.exp(-t / cc)
            fcent = fcent + torch.where(fo.d != 0.0, torch.exp(-d_safe / t), torch.zeros_like(fcent))
            log_fcent = torch.where(fcent < 1e-300, torch.full_like(fcent, -300.0),
                                    torch.log10(fcent.clamp_min(1e-300)))
            n_troe = 0.75 - 1.27 * log_fcent
            c_troe = -0.4 - 0.67 * log_fcent
            s_troe = torch.log10(pr.clamp_min(1e-300)) + c_troe
            w_large = torch.pow(10.0, log_fcent / (1.0 + (s_troe / (n_troe - 0.14 * s_troe)) ** 2))
            w_small = torch.pow(10.0, log_fcent / (1.0 + (1.0 / 0.14) ** 2))
            w_troe = torch.where(pr > 1e-32, w_large, w_small)
            wF = torch.where(is_troe, w_troe, wF)
        if any(kd == "sri" for kd in fo.kind):
            cc = torch.where(is_sri, fo.c, torch.ones_like(fo.c))
            fcent_sri = fo.a * torch.exp(-fo.b / t) + torch.exp(-t / cc)
            x_sri = 1.0 / (1.0 + torch.log10(pr.clamp_min(1e-300)) ** 2)
            w_sri = torch.pow(fcent_sri, x_sri) * fo.d * torch.where(fo.e != 0.0, torch.pow(t, fo.e),
                                                                     torch.ones_like(fcent_sri))
            wF = torch.where(is_sri, w_sri, wF)
        correction_fo = k_inf * (pr / (1.0 + pr)) * wF / k0_fo
        return correction_fo


_UNSUPPORTED_GAS_SECTIONS = [
    "CABR", "Chebyshev", "PressureLog", "ExtendedPressureLog", "ExtendedFallOff", "FIT1", "JanevLanger",
    "LandauTeller",
]


def _count(node: XmlNode | None) -> list:
    if node is None:
        return []
    ts = TokenStream(node.text)
    if ts.remaining() == 0:
        return []
    return ts.vector_int()


def parse_gas_kinetics(root: XmlNode, n_species: int) -> GasKinetics:
    """kinetics.xml の `<Kinetics>`（`KineticsMap_CHEMKIN::ImportCoefficientsFromXMLFile`）。"""
    kin = root.child("Kinetics")
    if kin.attrs.get("type") != "OpenSMOKE" or kin.attrs.get("version") not in ("04-22-2013", "01-02-2014"):
        raise NotImplementedError(f"未対応の Kinetics 形式: {kin.attrs}")
    n_r = int(kin.child("NumberOfReactions").text.split()[0])
    for name in _UNSUPPORTED_GAS_SECTIONS:
        node = kin.find(name)
        if node is not None and len(_count(node)) > 0:
            raise NotImplementedError(f"気相反応の型 {name} は未対応（{len(_count(node))} 反応）")
    rev = np.zeros(n_r, bool)
    rev[[i - 1 for i in _count(kin.find("Reversible"))]] = True
    th_rev = np.zeros(n_r, bool)
    th_rev[[i - 1 for i in _count(kin.find("Reversible-Thermodynamics"))]] = True
    ex_rev_idx = [i - 1 for i in _count(kin.find("Reversible-Explicit"))]
    ex_rev = np.zeros(n_r, bool)
    ex_rev[ex_rev_idx] = True
    tb_idx = [i - 1 for i in _count(kin.find("ThreeBody"))]
    fo_node = kin.find("FallOff")
    fo_idx = [i - 1 for i in _count(fo_node)]

    params = kin.child("KineticParameters")
    direct = params.child("Direct")
    lnA = np.array(TokenStream(direct.child("lnA").text).vector_float())
    if len(lnA) != n_r:
        raise ValueError("lnA の数が反応数と一致しない")
    sign = np.ones(n_r)
    neg = direct.find("negative-lnA")
    if neg is not None and TokenStream(neg.text).remaining() > 0:
        # 上流は negative-lnA を読み損ねている（Beta に読み込んで上書き）が、意図どおり符号を反映する
        for i in TokenStream(neg.text).vector_int():
            sign[i - 1] = -1.0
    beta = np.array(TokenStream(direct.child("Beta").text).vector_float())
    e_over_r = np.array(TokenStream(direct.child("E_over_R").text).vector_float())

    lnA_rev = np.zeros(n_r)
    beta_rev = np.zeros(n_r)
    e_rev = np.zeros(n_r)
    if ex_rev_idx:
        reverse = params.child("Reverse")
        lnA_rev[ex_rev_idx] = TokenStream(reverse.child("lnA").text).vector_float()
        beta_rev[ex_rev_idx] = TokenStream(reverse.child("Beta").text).vector_float()
        e_rev[ex_rev_idx] = TokenStream(reverse.child("E_over_R").text).vector_float()

    tb_eff = np.zeros((len(tb_idx), n_species))
    if tb_idx:
        reactions = params.child("ThreeBody").children_named("reaction")
        for s, node in enumerate(reactions):
            ts = TokenStream(node.text)
            species = ts.vector_int()
            eff = ts.vector_float()
            for sp, e in zip(species, eff):
                tb_eff[s, sp - 1] = e - 1.0

    falloff = None
    if fo_idx:
        fo_par = params.child("FallOff")
        kinds, a, b, c, d, e = [], [], [], [], [], []
        eff = np.zeros((len(fo_idx), n_species))
        single = -np.ones(len(fo_idx), dtype=np.int64)
        for i, node in enumerate(fo_par.child("Parameters").children_named("reaction")):
            ts = TokenStream(node.text)
            kind = ts.next()
            coeffs = [0.0] * 5
            if kind == "troe":
                v = ts.vector_float()
                coeffs[: len(v)] = v
            elif kind == "sri":
                v = ts.vector_float()
                coeffs[:3] = v[:3]
                coeffs[3], coeffs[4] = (v[3], v[4]) if len(v) == 5 else (1.0, 0.0)
            elif kind != "lindemann":
                raise NotImplementedError(f"fall-off の型 {kind}")
            kinds.append(kind)
            for lst, val in zip((a, b, c, d, e), coeffs):
                lst.append(val)
            word = ts.next()
            if word == "species":
                single[i] = ts.int() - 1
            else:
                species = ts.vector_int()
                effs = ts.vector_float()
                for sp, ev in zip(species, effs):
                    eff[i, sp - 1] = ev - 1.0
        falloff = FallOffData(
            reaction=torch.as_tensor(np.array(fo_idx, dtype=np.int64)),
            lnA_inf=torch.as_tensor(TokenStream(fo_par.child("lnA").text).vector_float(), dtype=torch.float64),
            beta_inf=torch.as_tensor(TokenStream(fo_par.child("Beta").text).vector_float(), dtype=torch.float64),
            e_over_r_inf=torch.as_tensor(TokenStream(fo_par.child("E_over_R").text).vector_float(),
                                         dtype=torch.float64),
            kind=kinds,
            a=torch.as_tensor(a, dtype=torch.float64), b=torch.as_tensor(b, dtype=torch.float64),
            c=torch.as_tensor(c, dtype=torch.float64), d=torch.as_tensor(d, dtype=torch.float64),
            e=torch.as_tensor(e, dtype=torch.float64),
            eff_minus_one=torch.as_tensor(eff),
            single_species=torch.as_tensor(single),
        )

    stoich_node = kin.find("Stoichiometry") or root.child("Stoichiometry")
    stoich = parse_stoichiometry(stoich_node.text, n_species, n_r)
    return GasKinetics(
        stoich=stoich,
        lnA=torch.as_tensor(lnA),
        sign_A=torch.as_tensor(sign),
        beta=torch.as_tensor(beta),
        e_over_r=torch.as_tensor(e_over_r),
        reversible=torch.as_tensor(rev),
        thermo_reversible=torch.as_tensor(th_rev),
        explicit_reversible=torch.as_tensor(ex_rev),
        lnA_rev=torch.as_tensor(lnA_rev),
        beta_rev=torch.as_tensor(beta_rev),
        e_over_r_rev=torch.as_tensor(e_rev),
        thirdbody_reaction=torch.as_tensor(np.array(tb_idx, dtype=np.int64)),
        thirdbody_eff_minus_one=torch.as_tensor(tb_eff),
        falloff=falloff,
    )


# ----------------------------------------------------------------------------
# 気相全体
# ----------------------------------------------------------------------------


@dataclass
class GasMechanism:
    """気相の化学種・熱力学・輸送・反応。設計メモ（mlip-cfd の docs/pycatalyticfoam/design.md §3）の API。"""

    species_names: list
    element_names: list
    composition: np.ndarray  # (n, n_elements) 原子数
    mw: torch.Tensor  # (n,) [kg/kmol]
    thermo: NasaThermo
    transport: TransportFits | None = None
    kinetics: GasKinetics | None = None
    reaction_equations: list | None = None  # 表示用（YAML や要約）
    _is_pyopensmoke_component = True

    def to(self, device=None, dtype=None) -> GasMechanism:
        return _tensor_fields_to(self, device, dtype)

    @property
    def n_species(self) -> int:
        return len(self.species_names)

    def index(self, name: str) -> int:
        return self.species_names.index(name)

    # --- 組成の変換 ---------------------------------------------------------
    def mole_fractions_from_mass(self, Y):
        """Y → (X, MW_mix)（`MoleFractions_From_MassFractions`）。"""
        mw_mix = 1.0 / (Y / self.mw).sum(dim=1)
        X = Y * mw_mix[:, None] / self.mw
        return X, mw_mix

    def mass_fractions_from_mole(self, X):
        mw_mix = (X * self.mw).sum(dim=1)
        return X * self.mw / mw_mix[:, None], mw_mix

    # --- 熱力学 -------------------------------------------------------------
    def cp_molar_species(self, T):
        return self.thermo.cp_over_R(T) * R_J_KMOL  # J/(kmol K)

    def h_molar_species(self, T):
        return self.thermo.h_over_RT(T) * R_J_KMOL * T[:, None]  # J/kmol

    def s_molar_species(self, T):
        return self.thermo.s_over_R(T) * R_J_KMOL  # J/(kmol K)（1 atm 基準）

    def h_species_mass(self, T):
        return self.h_molar_species(T) / self.mw  # J/kg

    def cp_mass(self, T, X):
        """混合物 cp [J/(kg K)] = Σ x_k cp_k / MW_mix。"""
        mw_mix = (X * self.mw).sum(dim=1)
        return (X * self.cp_molar_species(T)).sum(dim=1) / mw_mix

    def h_mass(self, T, X):
        mw_mix = (X * self.mw).sum(dim=1)
        return (X * self.h_molar_species(T)).sum(dim=1) / mw_mix

    # --- 輸送物性 -----------------------------------------------------------
    def _require_transport(self):
        if self.transport is None:
            raise ValueError("この機構には輸送物性データがない")
        return self.transport

    def viscosity(self, T, X):
        return self._require_transport().viscosity(T, X)

    def conductivity(self, T, X):
        return self._require_transport().conductivity(T, X)

    def mixture_diffusion(self, T, p, X):
        return self._require_transport().mixture_diffusion(T, p, X)

    def thermal_diffusion_ratios(self, T, X):
        return self._require_transport().thermal_diffusion_ratios(T, X)

    # --- 反応 ---------------------------------------------------------------
    def reaction_rates(self, T, p, c):
        if self.kinetics is None or self.kinetics.n_reactions == 0:
            return torch.zeros(c.shape[0], 0, dtype=c.dtype, device=c.device)
        return self.kinetics.reaction_rates(T, p, c, self.thermo.h_over_RT(T), self.thermo.s_over_R(T))

    def directional_reaction_rates(self, T, p, c):
        """(正、逆、正味) の速度 [kmol/(m³ s)]。各テンソルの形は (B, n_reactions)。"""
        if self.kinetics is None or self.kinetics.n_reactions == 0:
            empty = c.new_empty((c.shape[0], 0))
            return empty, empty, empty
        terms = self.kinetics._rate_terms(T, c, self.thermo.h_over_RT(T), self.thermo.s_over_R(T))
        return directional_progress_rates(*terms)

    def production_rates(self, T, p, c):
        """化学種の正味生成速度 [kmol/(m³ s)]（`FormationRates`）。c は kmol/m³。"""
        if self.kinetics is None or self.kinetics.n_reactions == 0:
            return torch.zeros_like(c)
        r = self.reaction_rates(T, p, c)
        return r @ self.kinetics.nu_net.T

    def heat_release(self, T, p, c):
        """反応熱 [W/m³] = −Σ R_k h_k（`HeatRelease`）。"""
        R = self.production_rates(T, p, c)
        return -(R * self.h_molar_species(T)).sum(dim=1)
