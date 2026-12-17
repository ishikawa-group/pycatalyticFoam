"""表面相：サイト種・サイト密度・表面反応速度（通常の CHEMKIN 形式と UBI-QEP）。

移植元（catalyticFoam 同梱 OpenSMOKE++, `source/maps/`）：
- `ThermodynamicsMap_Surface_CHEMKIN`（サイト相・占有数・サイト密度）
- `KineticsMap_Surface_CHEMKIN`（`KineticConstants`, `ReactionRates`, `FormationRates`, `HeatRelease`）
- `UBIQEP_SubMechanism`（`ReadFromXMLFile`, `CalculateChemisorptionHeats`, `CalculateDissociationEnergies`,
  `CalculateSurfaceEnthalpies`, `CalculateActivationEnergies`, `ForwardKineticConstants`）

濃度の単位：気相 kmol/m³、サイト種 kmol/m²（c_k = z_k Γ / σ_k）。反応速度は kmol/(m² s)。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import LN_10, P_ATM, PI, R_J_KMOL, R_KCAL_MOL, static_any
from .gas import NasaThermo, _tensor_fields_to
from .stoichiometry import (
    ConcentrationProducts,
    Stoichiometry,
    directional_progress_rates,
    net_progress_rate,
    parse_stoichiometry,
)
from .xmlio import TokenStream, XmlNode

UBIQEP_ADSORPTION, UBIQEP_DESORPTION, UBIQEP_SURFACE, UBIQEP_DUMMY = 0, 1, 2, 3


# ----------------------------------------------------------------------------
# UBI-QEP
# ----------------------------------------------------------------------------


@dataclass
class UbiQep:
    """UBI-QEP の副機構。反応は (正, 逆) の対で並び、反応 2k が正、2k+1 が逆。

    吸着熱 Q*（kcal/mol）：Q*_i = Q0_i − c_i R (T − T_ref) + Σ_j a_ij z_j
    """

    reference_temperature: float  # T_ref [K]
    q0: torch.Tensor  # (n_q,) [kcal/mol]（サイト種 NS 個 + 吸着熱を持つ気相種）
    q_temperature_coefficient: torch.Tensor  # (n_q,) c_i（R T を何倍差し引くか）
    q_coverage: torch.Tensor  # (n_q, NS) a_ij [kcal/mol]
    q_gas_species: list  # 吸着熱を持つ気相種の番号（0 始まり、全化学種での番号）
    ubi_class: torch.Tensor  # (n_pairs,) long 0..8
    lnA_direct: torch.Tensor
    beta_direct: torch.Tensor
    sigma_direct: torch.Tensor
    type_direct: torch.Tensor  # long
    lnA_reverse: torch.Tensor
    beta_reverse: torch.Tensor
    sigma_reverse: torch.Tensor
    type_reverse: torch.Tensor
    lam: torch.Tensor  # (n_pairs,) サイト数の指数 λ（class 1 → 1, それ以外 → 2）
    adsorption_coefficient: torch.Tensor  # (n_pairs,) sqrt(R/(2π MW)) [m/s/sqrt(K)]
    dissociation_matrix: torch.Tensor  # (n_pairs, n_all) D = |Σ coef·h/RT|
    enthalpy_matrix: torch.Tensor  # (n_pairs, n_q) 表面エンタルピー差の Q* 係数
    index_a_star: torch.Tensor  # (n_pairs,) long（Q* の番号）
    index_b_star: torch.Tensor
    index_a2_chem: torch.Tensor
    index_ab_chem: torch.Tensor
    raw: dict = field(default_factory=dict)  # 読み込んだ番号（YAML 書き出し用、1 始まり）
    _is_pyopensmoke_component = True

    def to(self, device=None, dtype=None):
        return _tensor_fields_to(self, device, dtype)

    @property
    def n_pairs(self) -> int:
        return self.ubi_class.shape[0]

    def chemisorption_heats(self, T, z):
        """Q*（B, n_q）[kcal/mol]（`CalculateChemisorptionHeats`）。"""
        dT_R = (T - self.reference_temperature)[:, None] * R_KCAL_MOL
        return self.q0 - self.q_temperature_coefficient * dT_R + z @ self.q_coverage.T

    def activation_energies(self, T, z, h_over_RT_all):
        """(E_f, E_b, ΔH) [kcal/mol]（`CalculateDissociationEnergies`〜`CalculateActivationEnergies`）。"""
        q = self.chemisorption_heats(T, z)
        rt = (R_KCAL_MOL * T)[:, None]
        diss = torch.abs(h_over_RT_all @ self.dissociation_matrix.T)  # (B, n_pairs) 無次元
        dH = q @ self.enthalpy_matrix.T + diss * rt  # 表面エンタルピー差 [kcal/mol]
        qa = q[:, self.index_a_star]
        qb = q[:, self.index_b_star]
        qa2 = q[:, self.index_a2_chem]
        qab = q[:, self.index_ab_chem]
        s = qa + qb
        nonzero = s != 0.0
        harmonic = torch.where(nonzero, qa * qb / torch.where(nonzero, s, torch.ones_like(s)), torch.zeros_like(s))
        cls = self.ubi_class
        term = torch.zeros_like(dH)
        term = torch.where(cls == 3, 0.5 * qa - qa2, term)
        term = torch.where(cls == 4, harmonic - qab, term)
        term = torch.where((cls >= 5) & (cls <= 7), harmonic, term)
        term = torch.where(cls == 8, 0.5 * qa, term)
        has_barrier = cls >= 3
        ef_raw = torch.where(has_barrier, self.sigma_direct * (dH + term), torch.zeros_like(dH))
        # class 0 は上流で ΔH も E も更新されない（= 0）
        dH = torch.where(cls == 0, torch.zeros_like(dH), dH)
        eb_raw = ef_raw - dH
        # 同じ遷移状態を両端の高い方まで持ち上げる。両方負でも E_f − E_b = ΔH。
        clipped = (ef_raw < 0.0) | (eb_raw < 0.0)
        ef = torch.where(clipped, dH.clamp_min(0.0), ef_raw)
        eb = torch.where(clipped, (-dH).clamp_min(0.0), eb_raw)
        return ef, eb, dH

    def rate_constants(self, T, z, gamma_total, h_over_RT_all):
        """全反応（2·n_pairs）の速度定数（`ForwardKineticConstants`）→ (B, n_r)。"""
        ef, eb, _ = self.activation_energies(T, z, h_over_RT_all)
        rt = (R_KCAL_MOL * T)[:, None]
        ln_t_ratio = torch.log(T / self.reference_temperature)[:, None]
        ln_density = torch.log(gamma_total)[:, None]
        sqrt_t = torch.sqrt(T)[:, None]

        def k(lnA, beta, is_ads, e):
            density_term = torch.where(is_ads, -self.lam * ln_density, (1.0 - self.lam) * ln_density)
            value = torch.exp(lnA + density_term + beta * ln_t_ratio - e / rt)
            return torch.where(is_ads, value * self.adsorption_coefficient * sqrt_t, value)

        k_d = k(self.lnA_direct, self.beta_direct, self.type_direct == UBIQEP_ADSORPTION, ef)
        k_r = k(self.lnA_reverse, self.beta_reverse, self.type_reverse == UBIQEP_ADSORPTION, eb)
        return torch.stack([k_d, k_r], dim=2).reshape(T.shape[0], -1)


def _lnA_from_ubi(value: float) -> float:
    """上流 `lnA = value > 0 ? log(value) : value`。"""
    if value > 0.0:
        return math.log(value)
    warnings.warn("UBI-QEP A <= 0 is interpreted as ln(A) (zero means A=1)", RuntimeWarning)
    return value


UBI_ROLES = {
    0: [], 1: ["A", "Star", "AStar"], 2: ["A2", "Star", "AStar", "A"], 3: ["A2", "Star", "AStar", "A"],
    4: ["AB", "Star", "AStar", "BStar", "A", "B"], 5: ["ABStar", "Star", "AStar", "BStar", "A", "B", "AB"],
    6: ["CStar", "DStar", "AStar", "BStar", "A", "B", "C", "D"],
    7: ["CStar", "AStar", "BStar", "A", "B", "C"], 8: ["CStar", "DStar", "AStar", "A", "C", "D"],
}
"""UBI-QEP の反応クラスごとの役割（XML に並ぶ順）。*Star はサイト種、それ以外は気相種。"""

UBI_TYPES = {"adsorption": UBIQEP_ADSORPTION, "desorption": UBIQEP_DESORPTION, "surface": UBIQEP_SURFACE,
             "dummy": UBIQEP_DUMMY}


def parse_ubiqep(node: XmlNode, mw_all: np.ndarray, n_gas: int, n_site: int) -> UbiQep:
    """`<HeatsOfChemisorption>` と `<UBIParameters>` を読む（`UBIQEP_SubMechanism::ReadFromXMLFile`）。

    番号はすべて 0 始まりに直して `build_ubiqep` に渡す（サイト種の役割はサイト種の番号、気相種の役割は全化学種の番号）。
    """
    ts = TokenStream(node.child("HeatsOfChemisorption").text)
    n_gas_file = ts.int()
    n_site_file = ts.int()
    n_gas_chem = ts.int()
    t_ref = ts.float()
    if n_gas_file != n_gas or n_site_file != n_site:
        raise ValueError("HeatsOfChemisorption の化学種数が機構と一致しない")
    heats = []
    for j in range(n_site + n_gas_chem):
        gas_index = ts.int() - 1 if j >= n_site else None
        temperature_coefficient = ts.float()
        q0 = ts.float()
        coverage = []
        for _ in range(ts.int()):
            idx = ts.int() - 1
            coverage.append((idx, ts.float()))
        heats.append({"gas_index": gas_index, "temperature_coefficient": temperature_coefficient, "q0": q0,
                      "coverage": coverage})

    ubi = node.child("UBIParameters")
    td = TokenStream(ubi.child("UBIDirect").text)
    n_pairs = td.int()
    pairs = []
    for _ in range(n_pairs):
        record = {"A": td.float(), "beta": td.float(), "sigma": td.float(), "class": td.int(), "type": td.int(),
                  "adsorbing_gas": None}
        if record["type"] == UBIQEP_ADSORPTION:
            record["adsorbing_gas"] = td.int() - 1
        record["indices"] = {role: td.int() - 1 for role in UBI_ROLES[record["class"]]}
        pairs.append(record)
    tr = TokenStream(ubi.child("UBIReverse").text)
    if tr.int() != n_pairs:
        raise ValueError("UBIReverse の反応対の数が UBIDirect と一致しない")
    for record in pairs:
        a, beta, sigma = tr.float(), tr.float(), tr.float()
        if tr.int() != record["class"]:
            raise ValueError("UBIReverse class does not match UBIDirect")
        record["reverse"] = {"A": a, "beta": beta, "sigma": sigma, "type": tr.int()}
    return build_ubiqep(t_ref, heats, pairs, mw_all, n_site)


def build_ubiqep(t_ref: float, heats: list, pairs: list, mw_all: np.ndarray, n_site: int) -> UbiQep:
    """読み込んだ UBI-QEP パラメータから計算用の配列を作る（XML と YAML の共通部分）。

    heats：Q* の行（先頭 NS 行がサイト種の順、続いて吸着熱を持つ気相種）。各行は
    {gas_index (気相種の全化学種番号, サイト種は None), temperature_coefficient, q0 [kcal/mol], coverage [(サイト番号, a)]}。
    pairs：反応対 {A, beta, sigma, class, type, adsorbing_gas, indices{役割: 番号}, reverse{A, beta, sigma, type}}。
    """
    n_all = len(mw_all)
    n_q = len(heats)
    q0 = np.array([h["q0"] for h in heats], dtype=float)
    qt = np.array([h["temperature_coefficient"] for h in heats], dtype=float)
    qcov = np.zeros((n_q, n_site))
    for j, h in enumerate(heats):
        for idx, a in h["coverage"]:
            qcov[j, idx] += a
    gas_chem = [h["gas_index"] for h in heats[n_site:]]

    n_pairs = len(pairs)
    lnA_d, beta_d, sigma_d, lam, ads = (np.zeros(n_pairs) for _ in range(5))
    lnA_r, beta_r, sigma_r = (np.zeros(n_pairs) for _ in range(3))
    cls = np.zeros(n_pairs, dtype=np.int64)
    typ_d = np.zeros(n_pairs, dtype=np.int64)
    typ_r = np.zeros(n_pairs, dtype=np.int64)
    roles = ("A", "B", "C", "D", "Star", "A2", "AB", "ABStar", "AStar", "BStar", "CStar", "DStar")
    idx = {k: np.zeros(n_pairs, dtype=np.int64) for k in roles + ("A2chem", "ABchem")}
    diss = np.zeros((n_pairs, n_all))
    enth = np.zeros((n_pairs, n_q))
    for k, rec in enumerate(pairs):
        lnA_d[k] = _lnA_from_ubi(rec["A"])
        beta_d[k] = rec["beta"]
        sigma_d[k] = rec["sigma"]
        c = int(rec["class"])
        cls[k] = c
        typ_d[k] = rec["type"]
        if rec["type"] == UBIQEP_ADSORPTION:
            ads[k] = math.sqrt(R_J_KMOL / 2.0 / PI / mw_all[rec["adsorbing_gas"]])
        if set(rec["indices"]) != set(UBI_ROLES[c]):
            raise ValueError(f"UBI-QEP 反応対 {k + 1}: class {c} の役割 {UBI_ROLES[c]} がそろっていない")
        for role, v in rec["indices"].items():
            idx[role][k] = v
        lam[k] = 1.0 if c == 1 else (2.0 if c >= 2 else 0.0)
        # class 3/4 の分子吸着熱を別のサイト種（添字 0）の熱で代用しない。
        if c in (3, 4) and idx["A2" if c == 3 else "AB"][k] not in gas_chem:
            raise ValueError(f"UBI-QEP pair {k + 1}: missing molecular chemisorption heat")
        if c in (2, 3) and idx["A2"][k] in gas_chem:
            idx["A2chem"][k] = n_site + gas_chem.index(idx["A2"][k])
        if c == 4 and idx["AB"][k] in gas_chem:
            idx["ABchem"][k] = n_site + gas_chem.index(idx["AB"][k])
        # 解離エネルギー（気相 h/RT の線形結合、`CalculateDissociationEnergies`）
        diss_terms = {2: [("A", 2.0), ("A2", -1.0)], 3: [("A", 2.0), ("A2", -1.0)],
                      4: [("A", 1.0), ("B", 1.0), ("AB", -1.0)], 5: [("A", 1.0), ("B", 1.0), ("AB", -1.0)],
                      6: [("A", 1.0), ("B", 1.0), ("C", -1.0), ("D", -1.0)],
                      7: [("A", 1.0), ("B", 1.0), ("C", -2.0)], 8: [("A", 2.0), ("C", -1.0), ("D", -1.0)]}
        for role, coef in diss_terms.get(c, []):
            diss[k, idx[role][k]] += coef
        # 表面エンタルピー差（Q* の線形結合、`CalculateSurfaceEnthalpies`）
        enth_terms = {1: [("Star", 1.0), ("AStar", -1.0)], 2: [("Star", 2.0), ("AStar", -2.0)],
                      3: [("Star", 2.0), ("AStar", -2.0)], 4: [("Star", 2.0), ("AStar", -1.0), ("BStar", -1.0)],
                      5: [("ABStar", 1.0), ("Star", 1.0), ("AStar", -1.0), ("BStar", -1.0)],
                      6: [("CStar", 1.0), ("DStar", 1.0), ("AStar", -1.0), ("BStar", -1.0)],
                      7: [("CStar", 2.0), ("AStar", -1.0), ("BStar", -1.0)],
                      8: [("CStar", 1.0), ("DStar", 1.0), ("AStar", -2.0)]}
        for role, coef in enth_terms.get(c, []):
            enth[k, idx[role][k]] += coef
        rev = rec["reverse"]
        lnA_r[k] = _lnA_from_ubi(rev["A"])
        beta_r[k] = rev["beta"]
        sigma_r[k] = rev["sigma"]
        typ_r[k] = rev["type"]
        if sigma_r[k] != sigma_d[k]:
            raise ValueError(f"UBI-QEP pair {k + 1}: forward and reverse sigma must agree")
        if typ_r[k] == UBIQEP_ADSORPTION:
            raise NotImplementedError("UBI-QEP adsorption must be the forward step")

    t = torch.as_tensor
    return UbiQep(
        reference_temperature=float(t_ref),
        q0=t(q0), q_temperature_coefficient=t(qt), q_coverage=t(qcov), q_gas_species=gas_chem,
        ubi_class=t(cls), lnA_direct=t(lnA_d), beta_direct=t(beta_d), sigma_direct=t(sigma_d), type_direct=t(typ_d),
        lnA_reverse=t(lnA_r), beta_reverse=t(beta_r), sigma_reverse=t(sigma_r), type_reverse=t(typ_r),
        lam=t(lam), adsorption_coefficient=t(ads), dissociation_matrix=t(diss), enthalpy_matrix=t(enth),
        index_a_star=t(idx["AStar"]), index_b_star=t(idx["BStar"]), index_a2_chem=t(idx["A2chem"]),
        index_ab_chem=t(idx["ABchem"]),
        raw={"reference_temperature": float(t_ref), "heats": heats, "pairs": pairs},
    )


# ----------------------------------------------------------------------------
# 表面反応（通常の CHEMKIN 形式 + UBI-QEP）
# ----------------------------------------------------------------------------


@dataclass
class SurfaceKinetics:
    stoich: Stoichiometry
    kind: str  # "conventional" | "ubiqep"
    lnA: torch.Tensor  # (n_r,)
    beta: torch.Tensor
    e_over_r: torch.Tensor
    forward_order: torch.Tensor  # (n_r,) 単位換算用の正反応次数
    needs_conversion: torch.Tensor  # (n_r,) bool：k ← k (RT)^order
    reversible: torch.Tensor
    thermo_reversible: torch.Tensor
    explicit_reversible: torch.Tensor
    lnA_rev: torch.Tensor
    beta_rev: torch.Tensor
    e_over_r_rev: torch.Tensor
    # 熱力学的可逆反応の補正 Σν_k ln(Γ0/σ_k) と Δν_gas（反応ごと、可逆でない反応は 0）
    delta_sigma_log_gamma0: torch.Tensor
    delta_nu_gas: torch.Tensor
    # sticking
    stick: torch.Tensor  # (n_r,) bool
    stick_motz_wise: torch.Tensor  # (n_r,) bool
    stick_power: torch.Tensor  # (n_r,)
    stick_coefficient: torch.Tensor  # (n_r,) Π σ^ν · sqrt(R/(2π MW))
    stick_gas_species: torch.Tensor  # (n_r,) long 吸着する気相種の番号（sticking 以外は −1）
    # 被覆率依存：k ← k exp(Σ ln10 η θ + μ ln(θ+1e-20) − ε θ/(RT))
    coverage_dependent: torch.Tensor  # (n_r,) bool
    coverage_eta: torch.Tensor  # (n_r, NS)
    coverage_mu: torch.Tensor
    coverage_epsilon: torch.Tensor  # [J/kmol]
    # Langmuir-Hinshelwood
    langmuir: torch.Tensor  # (n_r,) bool
    langmuir_lnA: torch.Tensor  # (n_r, NG)
    langmuir_beta: torch.Tensor
    langmuir_h_over_r: torch.Tensor
    langmuir_order: torch.Tensor
    langmuir_active: torch.Tensor  # (n_r, NG) bool
    langmuir_numerator: torch.Tensor  # (n_r, NG) bool
    langmuir_denominator_order: torch.Tensor  # (n_r,)
    langmuir_pressure_units: torch.Tensor  # (n_r,) bool（濃度でなく分圧 c RT を使う）
    # サイト数が保存されない反応 → サイト相の全サイト密度の生成速度
    site_change: torch.Tensor  # (n_phases, n_r) Δσ
    ubiqep: UbiQep | None = None
    raw: dict = field(default_factory=dict)
    nu_net: torch.Tensor = field(init=False)
    products_forward: ConcentrationProducts = field(init=False)
    products_reverse: ConcentrationProducts = field(init=False)
    _is_pyopensmoke_component = True

    def __post_init__(self):
        self.nu_net = torch.as_tensor(self.stoich.nu_net)
        self.products_forward = ConcentrationProducts(self.stoich.order_forward)
        self.products_reverse = ConcentrationProducts(self.stoich.order_reverse)

    def to(self, device=None, dtype=None):
        new = _tensor_fields_to(self, device, dtype)
        if self.ubiqep is not None:
            new.ubiqep = self.ubiqep.to(device, dtype)
        return new

    @property
    def n_reactions(self) -> int:
        return self.lnA.shape[0]


@dataclass
class SurfaceMechanism:
    """表面相（1 材料）。設計メモ §3 の `surf`。"""

    gas_species_names: list
    site_species_names: list
    bulk_species_names: list
    element_names: list
    composition: np.ndarray  # (n_all, n_elements)
    mw_all: torch.Tensor  # (n_all,)
    thermo: NasaThermo  # 全化学種（気相 + サイト + バルク）
    material_name: str
    phase_names: list  # サイト相の名前
    site_density: torch.Tensor  # (n_phases,) 初期（基準）全サイト密度 Γ0 [kmol/m²]
    site_phase: torch.Tensor  # (NS,) long サイト種の属する相
    occupancies: torch.Tensor  # (NS,) σ_k
    kinetics: SurfaceKinetics
    reaction_equations: list | None = None
    _is_pyopensmoke_component = True

    def to(self, device=None, dtype=None) -> SurfaceMechanism:
        return _tensor_fields_to(self, device, dtype)

    @property
    def n_gas(self) -> int:
        return len(self.gas_species_names)

    @property
    def n_site(self) -> int:
        return len(self.site_species_names)

    @property
    def n_phases(self) -> int:
        return len(self.phase_names)

    def site_index(self, name: str) -> int:
        return self.site_species_names.index(name)

    def site_concentrations(self, z, Gamma):
        """c_k = z_k Γ_phase(k) / σ_k [kmol/m²]。"""
        return z * Gamma[:, self.site_phase] / self.occupancies

    def _rate_masks(self):
        kin = self.kinetics
        return static_any(kin.stick), static_any(kin.coverage_dependent), static_any(kin.langmuir)

    def rate_constants(self, T, p, c_gas, z, Gamma):
        """修正後の正反応速度定数（`kArrheniusModified__`）→ (B, n_r)。"""
        kin = self.kinetics
        gamma_total = Gamma[:, 0]  # sticking・UBI-QEP は単一相に限定
        if kin.kind == "ubiqep":
            h_all = self.thermo.h_over_RT(T)
            return kin.ubiqep.rate_constants(T, z, gamma_total, h_all)
        logT = torch.log(T)[:, None]
        k = torch.exp(kin.lnA + kin.beta * logT - kin.e_over_r / T[:, None])
        rt = (R_J_KMOL * T)[:, None]
        k = torch.where(kin.needs_conversion, k * torch.pow(rt, kin.forward_order), k)
        k_mod = k
        # CUDA Graph 用の区間内の複製だけ、固定マスクについての判定結果を持つ。
        masks = getattr(self, "_fixed_rate_masks", None)
        stick, coverage, langmuir = self._rate_masks() if masks is None else masks
        if coverage:
            # 積分の試行値は負になり得る。指数が全反応で 0 の列には log を取らない。
            # log(負数) × 0 の NaN が関係のない速度定数まで汚染するのを防ぐ。
            z_mu = torch.where((kin.coverage_mu != 0).any(dim=0), z, 1.0)
            corr = (LN_10 * z) @ kin.coverage_eta.T + torch.log(z_mu + 1.0e-20) @ kin.coverage_mu.T \
                - (z @ kin.coverage_epsilon.T) / rt
            k_mod = torch.where(kin.coverage_dependent, k * torch.exp(corr), k_mod)
        if stick:
            # 衝突確率には被覆率依存も含む。確率を制限した後に Motz-Wise を適用。
            g = torch.clamp(k_mod, max=1.0)
            g = torch.where(kin.stick_motz_wise, g / (1.0 - g / 2.0), g)
            k_stick = g * kin.stick_coefficient * torch.sqrt(T)[:, None] / torch.pow(gamma_total[:, None],
                                                                                     kin.stick_power)
            k_mod = torch.where(kin.stick, k_stick, k_mod)
        if langmuir:
            K = torch.exp(kin.langmuir_lnA[None] + kin.langmuir_beta[None] * logT[..., None]
                          - kin.langmuir_h_over_r[None] / T[:, None, None])  # (B, n_r, NG)
            value = c_gas[:, None, :]
            value = torch.where(kin.langmuir_pressure_units[None, :, None], value * rt[..., None], value)
            term = torch.where(kin.langmuir_active[None], K * torch.pow(value.clamp_min(0.0), kin.langmuir_order[None]),
                               torch.zeros_like(K))
            denom = 1.0 + term.sum(dim=2)
            num = torch.where(kin.langmuir_numerator[None] & kin.langmuir_active[None], K, torch.ones_like(K)).prod(dim=2)
            k_mod = torch.where(kin.langmuir, k_mod * num / torch.pow(denom, kin.langmuir_denominator_order), k_mod)
        return k_mod

    def reaction_rates(self, T, p, c_gas, z, Gamma):
        """正味の反応速度 [kmol/(m² s)]（`KineticsMap_Surface_CHEMKIN::ReactionRates`）→ (B, n_r)。"""
        return net_progress_rate(*self._rate_terms(T, p, c_gas, z, Gamma))

    def directional_reaction_rates(self, T, p, c_gas, z, Gamma):
        """(正、逆、正味) の速度 [kmol/(m² s)]。UBI-QEP の各行は一方向の反応。"""
        return directional_progress_rates(*self._rate_terms(T, p, c_gas, z, Gamma))

    def _rate_terms(self, T, p, c_gas, z, Gamma):
        k_mod = self.rate_constants(T, p, c_gas, z, Gamma)
        kin = self.kinetics
        return self._products(c_gas, z, Gamma, k_mod, self._reverse_factor(T),
                              kin.products_forward, kin.products_reverse)

    def _products(self, c_gas, z, Gamma, k_mod, factor, products_forward, products_reverse):
        kin = self.kinetics
        c_all = torch.cat([c_gas, self.site_concentrations(z, Gamma)], dim=1)
        forward = products_forward(c_all)
        reverse = None
        if factor is not None:
            reverse = products_reverse(c_all)
            reverse = torch.where(kin.reversible, reverse * factor, torch.zeros_like(forward))
        return k_mod, forward, reverse

    def _reverse_factor(self, T):
        kin = self.kinetics
        if kin.kind != "ubiqep" and static_any(kin.reversible):
            logT = torch.log(T)[:, None]
            k = torch.exp(kin.lnA + kin.beta * logT - kin.e_over_r / T[:, None])
            rt = (R_J_KMOL * T)[:, None]
            k = torch.where(kin.needs_conversion, k * torch.pow(rt, kin.forward_order), k)
            h = self.thermo.h_over_RT(T) @ kin.nu_net
            s = self.thermo.s_over_R(T) @ kin.nu_net
            log_patm_over_rt = torch.log(P_ATM / (R_J_KMOL * T))[:, None]
            u_keq = torch.exp(-s + h - log_patm_over_rt * kin.delta_nu_gas - kin.delta_sigma_log_gamma0)
            k_rev = torch.exp(kin.lnA_rev + kin.beta_rev * logT - kin.e_over_r_rev / T[:, None])
            return torch.where(kin.thermo_reversible, u_keq,
                               torch.where(kin.explicit_reversible, k_rev / k, torch.zeros_like(k)))
        return None

    def fixed_gas_rates(self, T, p, c_gas, Gamma):
        """被覆率だけを積分する区間の生成速度関数。区間外へ速度定数を持ち越さない。"""
        kin = self.kinetics
        variable = kin.kind == "ubiqep" or static_any(kin.coverage_dependent)
        fixed_k = None if variable else self.rate_constants(T, p, c_gas, None, Gamma)
        factor = self._reverse_factor(T)
        forward = kin.products_forward.prepared()
        reverse = kin.products_reverse.prepared() if factor is not None else None

        def rates(z):
            k = self.rate_constants(T, p, c_gas, z, Gamma) if variable else fixed_k
            r = net_progress_rate(*self._products(c_gas, z, Gamma, k, factor, forward, reverse))
            return self._formation_rates(r)

        return rates

    def production_rates(self, T, p, c_gas, z, Gamma):
        """(R_gas (B,NG), R_site (B,NS), R_phase (B,n_phases)) [kmol/(m² s)]（`FormationRates`）。"""
        r = self.reaction_rates(T, p, c_gas, z, Gamma)
        return self._formation_rates(r)

    def _formation_rates(self, r):
        R = r @ self.kinetics.nu_net.T
        ng, ns = self.n_gas, self.n_site
        R_phase = r @ self.kinetics.site_change.T
        return R[:, :ng], R[:, ng: ng + ns], R_phase

    def heat_release(self, T, p, c_gas, z, Gamma):
        """表面反応熱 [W/m²] = −Σ R_k h_k（気相 + サイト種、`HeatRelease`）。"""
        R_gas, R_site, _ = self.production_rates(T, p, c_gas, z, Gamma)
        h = self.thermo.h_over_RT(T) * (R_J_KMOL * T)[:, None]
        ng, ns = self.n_gas, self.n_site
        return -(R_gas * h[:, :ng]).sum(dim=1) - (R_site * h[:, ng: ng + ns]).sum(dim=1)


def _site_terms(stoich, n_gas, densities, phase, occ, thermo_rev):
    """理想表面の標準濃度とサイト生成量。化学種の係数差と占有サイト数の差を区別する。"""
    if (np.any(~np.isfinite(occ)) or np.any(occ <= 0)
            or not all(math.isfinite(d) and d > 0 for d in densities)):
        raise ValueError("site densities and occupancies must be finite and positive")
    nu = stoich.nu_net
    if (not np.array_equal(stoich.order_forward[:, thermo_rev], stoich.nu_reactants[:, thermo_rev])
            or not np.array_equal(stoich.order_reverse[:, thermo_rev], stoich.nu_products[:, thermo_rev])):
        raise NotImplementedError("thermodynamically reversible surface reactions require mass-action orders")
    surface = nu[n_gas:]
    changes = []
    standard = np.zeros(nu.shape[1])
    for i, density in enumerate(densities):
        rows = phase == i
        standard += surface[rows].sum(axis=0) * math.log(density)
        changes.append((occ[rows, None] * surface[rows]).sum(axis=0))
    standard -= (np.log(occ)[:, None] * surface).sum(axis=0)
    change = np.asarray(changes)
    return (np.where(thermo_rev, standard, 0.), np.where(thermo_rev, nu[:n_gas].sum(axis=0), 0.),
            np.where(np.abs(change) > 1e-12, change, 0.))


def _sticking_terms(stoich, j, gas, n_gas, occ, mw):
    """c_g Π θ_k^ν に直す係数。Γ の指数は表面反応次数の和。"""
    orders = stoich.order_forward[:, j]
    if (not 0 <= gas < n_gas or orders[gas] != 1 or np.count_nonzero(orders[:n_gas]) != 1
            or stoich.nu_reactants[gas, j] != 1):
        raise NotImplementedError("sticking requires one incident gas species of order one")
    power = orders[n_gas:]
    return power.sum(), float(np.prod(occ ** power)) * math.sqrt(R_J_KMOL / 2.0 / PI / mw[gas])


def _int_list(node: XmlNode | None) -> list:
    if node is None:
        return []
    ts = TokenStream(node.text)
    return ts.vector_int() if ts.remaining() else []


def parse_surface(root: XmlNode) -> SurfaceMechanism:
    """kinetics.surface.xml を読む（`ThermodynamicsMap_Surface_CHEMKIN` と `KineticsMap_Surface_CHEMKIN`）。"""
    elements = root.child("NamesOfElements").text.split()
    n_all = int(root.child("NumberOfSpecies").text.split()[0])
    names_all = root.child("NamesOfSpecies").text.split()
    comp = np.array(root.child("AtomicComposition").text.split(), dtype=float).reshape(n_all, len(elements))
    nasa = np.array(root.get("Thermodynamics.NASA-coefficients").text.split(), dtype=float).reshape(n_all, 18)
    thermo = NasaThermo.from_opensmoke_coefficients(nasa)
    mw_all = nasa[:, 17]
    n_materials = int(root.child("NumberOfMaterials").text.split()[0])
    if n_materials != 1:
        raise NotImplementedError("複数材料の表面機構は未対応（上流も材料 1 のみ使用）")
    n_site = int(root.child("NumberOfSiteSpecies").text.split()[0])
    n_bulk = int(root.child("NumberOfBulkSpecies").text.split()[0])
    if n_bulk != 0:
        raise NotImplementedError("バルク種を含む表面機構は未対応")
    site_names = root.child("SiteSpecies").text.split()
    n_gas = n_all - n_site - n_bulk
    gas_names = names_all[:n_gas]

    mat = root.child("MaterialDescription")
    phase_names, densities = [], []
    site_phase = np.zeros(n_site, dtype=np.int64)
    occ = np.ones(n_site)
    for p_i, site in enumerate(mat.children_named("Site")):
        ts = TokenStream(site.text)
        phase_names.append(site.attrs.get("name", f"site{p_i + 1}"))
        densities.append(ts.float())  # kmol/m²
        n = ts.int()
        for _ in range(n):
            name = ts.next()
            sigma = ts.float()
            ts.int()
            k = site_names.index(name)
            site_phase[k] = p_i
            occ[k] = sigma
    if len(mat.children_named("Bulk")) > 0:
        raise NotImplementedError("バルク相は未対応")

    kin_root = root.child("Kinetics")
    if kin_root.attrs.get("type") != "OpenSMOKE" or kin_root.attrs.get("version") != "01-02-2014":
        raise NotImplementedError(f"未対応の表面 Kinetics 形式: {kin_root.attrs}")
    materials = [m for m in kin_root.children_named("MaterialKinetics") if m.attrs.get("index") == "1"]
    mk = materials[0]
    n_sp = int(mk.child("NumberOfSpecies").text.split()[0])
    n_r = int(mk.child("NumberOfReactions").text.split()[0])
    if n_sp != n_all:
        raise ValueError("MaterialKinetics の化学種数が一致しない")
    if len(_int_list(mk.find("Lumped"))) > 0:
        raise NotImplementedError("Lumped（ユーザー定義）表面反応は未対応")

    def mask(indices):
        m = np.zeros(n_r, bool)
        m[[i - 1 for i in indices]] = True
        return m

    rev = mask(_int_list(mk.find("Reversible")))
    th_rev_idx = _int_list(mk.find("Reversible-Thermodynamics"))
    th_rev = mask(th_rev_idx)
    ex_rev_idx = [i - 1 for i in _int_list(mk.find("Reversible-Explicit"))]
    ex_rev = mask([i + 1 for i in ex_rev_idx])
    stick_idx = [i - 1 for i in _int_list(mk.find("Stick"))]
    cov_idx = [i - 1 for i in _int_list(mk.find("CoverageDependent"))]
    lang_idx = [i - 1 for i in _int_list(mk.find("Langmuir"))]
    kind_text = mk.child("TypeOfKinetics").text.split()[0]
    if kind_text not in ("chemkin_conventional", "UBIQEP"):
        raise NotImplementedError(f"表面反応の型 {kind_text}")
    kind = "ubiqep" if kind_text == "UBIQEP" else "conventional"

    if len(densities) != 1 and (stick_idx or kind == "ubiqep"):
        raise NotImplementedError("multi-phase sticking and UBI-QEP are not supported")
    stoich = parse_stoichiometry(mk.child("Stoichiometry").text, n_all, n_r)
    params = mk.child("KineticParameters")
    direct = params.child("Direct")
    lnA = np.array(TokenStream(direct.child("lnA").text).vector_float())
    beta = np.array(TokenStream(direct.child("Beta").text).vector_float())
    e_over_r = np.array(TokenStream(direct.child("E_over_R").text).vector_float())
    fwd_order = np.array(TokenStream(direct.child("ForwardKineticOrder").text).vector_float())
    lnA_rev = np.zeros(n_r)
    beta_rev = np.zeros(n_r)
    e_rev = np.zeros(n_r)
    if ex_rev_idx:
        reverse = params.child("Reverse")
        lnA_rev[ex_rev_idx] = TokenStream(reverse.child("lnA").text).vector_float()
        beta_rev[ex_rev_idx] = TokenStream(reverse.child("Beta").text).vector_float()
        e_rev[ex_rev_idx] = TokenStream(reverse.child("E_over_R").text).vector_float()

    stick = np.zeros(n_r, bool)
    motz = np.zeros(n_r, bool)
    stick_power = np.zeros(n_r)
    stick_coef = np.zeros(n_r)
    stick_gas = np.full(n_r, -1, dtype=np.int64)
    if stick_idx:
        ts = TokenStream(params.child("StickParameters").text)
        for j in stick_idx:
            stick[j] = True
            motz[j] = ts.bool()
            ts.float()  # 集計済み指数。実際の反応次数から再計算する。
            gas = ts.int()
            stick_gas[j] = gas - 1
            n = ts.int()
            for _ in range(n):
                ts.int()
                ts.float()
            stick_power[j], stick_coef[j] = _sticking_terms(stoich, j, gas - 1, n_gas, occ, mw_all)

    cov = np.zeros(n_r, bool)
    cov_eta = np.zeros((n_r, n_site))
    cov_mu = np.zeros((n_r, n_site))
    cov_eps = np.zeros((n_r, n_site))
    if cov_idx:
        ts = TokenStream(params.child("CoverageDependentParameters").text)
        for j in cov_idx:
            cov[j] = True
            n = ts.int()
            for _ in range(n):
                is_site = ts.bool()
                index = ts.int()
                eta, mu, eps = ts.float(), ts.float(), ts.float()
                if not is_site:
                    raise NotImplementedError("バルク種の被覆率依存は未対応")
                cov_eta[j, index - 1] += eta
                cov_mu[j, index - 1] += mu
                cov_eps[j, index - 1] += eps

    lang = np.zeros(n_r, bool)
    l_lnA = np.zeros((n_r, n_gas))
    l_beta = np.zeros((n_r, n_gas))
    l_h = np.zeros((n_r, n_gas))
    l_order = np.zeros((n_r, n_gas))
    l_active = np.zeros((n_r, n_gas), bool)
    l_num = np.zeros((n_r, n_gas), bool)
    l_den = np.zeros(n_r)
    l_units = np.zeros(n_r, bool)
    if lang_idx:
        ts = TokenStream(params.child("LangmuirParameters").text)
        for j in lang_idx:
            lang[j] = True
            n = ts.int()
            l_den[j] = ts.float()
            l_units[j] = ts.int() != 0  # 0 = UNITS_STD（濃度）
            for _ in range(n):
                s = ts.int() - 1
                l_active[j, s] = True
                l_num[j, s] = ts.bool()
                v = ts.float()
                if v <= 0:
                    warnings.warn("XML LANG K0 <= 0 is interpreted as ln(K0)", RuntimeWarning)
                l_lnA[j, s] = math.log(v) if v > 0.0 else v
                l_beta[j, s] = ts.float()
                l_h[j, s] = ts.float()
                l_order[j, s] = ts.float()

    conv = np.zeros(n_r, bool)
    ts = TokenStream(mk.child("ReactionsNeedingConversion").text)
    for _ in range(ts.int()):
        conv[ts.int() - 1] = True

    # XML の集計済み Δσ だけでは多座種の標準濃度を復元できない。
    dsl, dng, site_change = _site_terms(stoich, n_gas, densities, site_phase, occ, th_rev)
    declared = np.zeros_like(site_change)
    ts = TokenStream(mk.child("ConservationOfSites").text)
    for _ in range(ts.int()):
        j, ph = ts.int() - 1, ts.int() - 1
        declared[ph, j] += ts.float()
    if not np.allclose(declared, site_change, rtol=0., atol=1e-12):
        warnings.warn("XML ConservationOfSites disagrees with stoichiometry; using occupancy-weighted changes",
                      RuntimeWarning)

    ubiqep = None
    if kind == "ubiqep":
        ubiqep = parse_ubiqep(mk, mw_all, n_gas, n_site)
        if 2 * ubiqep.n_pairs != n_r:
            raise ValueError("UBI-QEP の反応対の数 × 2 が反応数と一致しない")
        if rev.any():
            raise NotImplementedError("UBI-QEP 機構に可逆反応が含まれている（上流は正逆を別反応で与える）")

    t = torch.as_tensor
    kinetics = SurfaceKinetics(
        stoich=stoich, kind=kind, lnA=t(lnA), beta=t(beta), e_over_r=t(e_over_r), forward_order=t(fwd_order),
        needs_conversion=t(conv), reversible=t(rev), thermo_reversible=t(th_rev), explicit_reversible=t(ex_rev),
        lnA_rev=t(lnA_rev), beta_rev=t(beta_rev), e_over_r_rev=t(e_rev),
        delta_sigma_log_gamma0=t(dsl), delta_nu_gas=t(dng),
        stick=t(stick), stick_motz_wise=t(motz), stick_power=t(stick_power), stick_coefficient=t(stick_coef),
        stick_gas_species=t(stick_gas),
        coverage_dependent=t(cov), coverage_eta=t(cov_eta), coverage_mu=t(cov_mu), coverage_epsilon=t(cov_eps),
        langmuir=t(lang), langmuir_lnA=t(l_lnA), langmuir_beta=t(l_beta), langmuir_h_over_r=t(l_h),
        langmuir_order=t(l_order), langmuir_active=t(l_active), langmuir_numerator=t(l_num),
        langmuir_denominator_order=t(l_den), langmuir_pressure_units=t(l_units),
        site_change=t(site_change), ubiqep=ubiqep, raw={"declared_site_change": declared},
    )
    return SurfaceMechanism(
        gas_species_names=gas_names, site_species_names=site_names, bulk_species_names=[],
        element_names=elements, composition=comp, mw_all=t(mw_all), thermo=thermo,
        material_name=mat.attrs.get("name", "MAT-1"), phase_names=phase_names, site_density=t(np.array(densities)),
        site_phase=t(site_phase), occupancies=t(occ), kinetics=kinetics,
    )
