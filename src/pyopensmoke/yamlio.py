"""Cantera 互換 YAML の読み書き（`Mechanism.from_yaml` / `Mechanism.to_yaml`）。

書き出し（`mechanism_to_yaml`）：
- Cantera が読める範囲（ideal-gas / ideal-surface、NASA7、素反応・三体・fall-off（Lindemann/Troe/SRI）、
  反応次数、sticking・Motz-Wise・被覆率依存）は Cantera の書式そのもので書く。
  単位は `{length: m, quantity: kmol, activation-energy: K}`（活性化エネルギーは E/R [K] で書くので気体定数の差が入らない）。
- 分子量を OpenSMOKE++ と完全に一致させるため、原子量を `opensmoke-elements` 節で与える
  （各化学種の分子量から最小二乗で求めた原子量。Cantera もこの原子量を使う）。
- Cantera で表せないものは `opensmoke-` で始まる別の節に書く。Cantera はこれらの節を読まないので、
  黙って違う速度になることはなく「その反応がない」状態になる：
  - `opensmoke-ubiqep`：UBI-QEP の表面反応すべて（スキーマは mlip-cfd の docs/pycatalyticfoam/pyopensmoke.md）
  - `opensmoke-surface-reactions`：Langmuir-Hinshelwood 型の表面反応
  - `opensmoke-transport`：前処理器が作った輸送物性の当てはめ係数（Cantera は Lennard-Jones パラメータから
    自前で計算するため、この節は pyopensmoke だけが使う）
- 陽な逆反応（CHEMKIN の REV）は Cantera にないので、正逆 2 つの不可逆反応に分けて書く（反応数が 1 増える）。

読み込み（`mechanism_from_yaml`）：
- 同じファイル内の Cantera 書式（`units` 節による単位換算、`elements` 指定、`species`・反応の節参照）と、
  上記の `opensmoke-*` 拡張節を読む。活性化エネルギーの換算には Cantera の定数（1 cal = 4.184 J、
  R = 8314.46261815324 J/(kmol K)）を使う。
- 他ファイルの参照（`gri30.yaml/species` など）、PLOG・Chebyshev・Blowers-Masel など未対応の反応型、
  単位付き文字列の頻度因子は分かりやすいエラーにする。
- `opensmoke-transport` がなければ、化学種の `transport`（Lennard-Jones パラメータ）から前処理器と同じ式で
  当てはめる（`pyopensmoke.chemkin.fit_transport`）。
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from .constants import P_ATM, R_J_KMOL
from .gas import FallOffData, GasKinetics, GasMechanism, NasaThermo, TransportFits
from .stoichiometry import Stoichiometry
from .surface import (
    UBI_TYPES,
    UBIQEP_ADSORPTION,
    SurfaceKinetics,
    SurfaceMechanism,
    _site_terms,
    _sticking_terms,
    build_ubiqep,
)

R_CANTERA = 8314.46261815324  # J/(kmol K)
N_AVOGADRO_CANTERA = 6.02214076e26  # 1/kmol
ELECTRON_CHARGE = 1.602176634e-19  # C

# Cantera 3 の標準原子量（よく使う元素のみ）
STANDARD_ATOMIC_WEIGHTS = {
    "H": 1.008, "D": 2.014102, "He": 4.002602, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998403163,
    "Ne": 20.1797, "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815384, "Si": 28.085, "P": 30.973761998,
    "S": 32.06, "Cl": 35.45, "Ar": 39.95, "K": 39.0983, "Ca": 40.078, "Ti": 47.867, "V": 50.9415,
    "Cr": 51.9961, "Mn": 54.938043, "Fe": 55.845, "Co": 58.933194, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Zr": 91.224, "Mo": 95.95, "Ru": 101.07, "Rh": 102.90549, "Pd": 106.42, "Ag": 107.8682,
    "In": 114.818, "Sn": 118.71, "La": 138.90547, "Ce": 140.116, "W": 183.84, "Ir": 192.217, "Pt": 195.084,
    "Au": 196.96657, "E": 0.0005485799088728283,
}

QUANTITY_UNITS = {"kmol": 1.0, "mol": 1e-3, "molec": 1.0 / N_AVOGADRO_CANTERA,
                  "molecule": 1.0 / N_AVOGADRO_CANTERA}
LENGTH_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "angstrom": 1e-10, "Å": 1e-10}
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "min": 60.0, "hr": 3600.0}
ENERGY_UNITS = {"J": 1.0, "kJ": 1e3, "cal": 4.184, "kcal": 4184.0, "erg": 1e-7, "eV": ELECTRON_CHARGE}

SUPPORTED_GAS_TYPES = {"elementary", "reaction", "three-body", "falloff"}
SURFACE_THERMO = {"ideal-surface"}


# ----------------------------------------------------------------------------
# 単位と数値
# ----------------------------------------------------------------------------


def _number(value, what: str) -> float:
    """YAML の数値（PyYAML は '1e15' を文字列として読むので変換する）。"""
    if isinstance(value, bool):
        raise ValueError(f"{what}: 数値でなく真偽値 {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            raise NotImplementedError(f"{what}: 単位付きの値 {value!r} は未対応（units 節で単位を指定すること）")
    raise ValueError(f"{what}: 数値でない値 {value!r}")


class Units:
    """`units` 節。濃度・速度の換算係数と、活性化エネルギーから E/R [K] への換算。"""

    def __init__(self, spec: dict | None):
        spec = dict(spec or {})
        self.quantity = self._lookup(QUANTITY_UNITS, spec.get("quantity", "kmol"), "quantity")
        self.length = self._lookup(LENGTH_UNITS, spec.get("length", "m"), "length")
        self.time = self._lookup(TIME_UNITS, spec.get("time", "s"), "time")
        energy = spec.get("energy", "J")
        self.activation = spec.get("activation-energy", f"{energy}/{spec.get('quantity', 'kmol')}")

    @staticmethod
    def _lookup(table, name, what):
        if name not in table:
            raise NotImplementedError(f"units.{what} = {name!r} は未対応（対応: {sorted(table)}）")
        return table[name]

    def gas_concentration(self) -> float:
        return self.quantity / self.length ** 3

    def surface_concentration(self) -> float:
        return self.quantity / self.length ** 2

    def e_over_r(self, value, what="Ea") -> float:
        """活性化エネルギー → E/R [K]。値に単位が付いていればそれを使う。"""
        unit = self.activation
        if isinstance(value, str):
            parts = value.split()
            if len(parts) == 2:
                value, unit = parts
        v = _number(value, what)
        return v * energy_to_kelvin(unit)


def energy_to_kelvin(unit: str) -> float:
    """活性化エネルギーの単位 → E/R [K] にする係数（Cantera の定義）。"""
    if unit == "K":
        return 1.0
    if unit == "eV":
        return ELECTRON_CHARGE * N_AVOGADRO_CANTERA / R_CANTERA
    if "/" not in unit:
        raise NotImplementedError(f"活性化エネルギーの単位 {unit!r} は未対応")
    energy, quantity = unit.split("/", 1)
    if energy not in ENERGY_UNITS or quantity not in QUANTITY_UNITS:
        raise NotImplementedError(f"活性化エネルギーの単位 {unit!r} は未対応")
    return ENERGY_UNITS[energy] / QUANTITY_UNITS[quantity] / R_CANTERA


def _arrhenius(spec: dict, units: Units, what: str) -> tuple:
    """{A, b, Ea} → (A [ファイルの単位], b, E/R [K])。"""
    if isinstance(spec, (list, tuple)):
        spec = dict(zip(("A", "b", "Ea"), spec))
    return (_number(spec["A"], f"{what}.A"), _number(spec.get("b", 0.0), f"{what}.b"),
            units.e_over_r(spec.get("Ea", 0.0), f"{what}.Ea"))


# ----------------------------------------------------------------------------
# 反応式
# ----------------------------------------------------------------------------

_COLLIDER = re.compile(r"\(\+\s*([^)\s]+)\s*\)")


def parse_equation(equation: str) -> tuple:
    """Cantera の反応式 → (反応物 {名前: 係数}, 生成物, 可逆か, 衝突相手)。

    衝突相手：None（なし）、"M"（+ M、三体）、"(+M)"（fall-off）、"(+X)"（特定の化学種 X の fall-off）。
    """
    for arrow, reversible in (("<=>", True), ("=>", False), ("=", True)):
        if arrow in equation:
            lhs, rhs = equation.split(arrow, 1)
            break
    else:
        raise ValueError(f"反応式に矢印がない: {equation!r}")
    collider = None
    sides = []
    for side in (lhs, rhs):
        found = _COLLIDER.findall(side)
        if found:
            collider = f"(+{found[0]})"
            side = _COLLIDER.sub(" ", side)
        terms = {}
        for term in re.split(r"\s+\+\s+", f" {side.strip()} ".strip()):
            term = term.strip()
            if not term:
                continue
            if term == "M":
                collider = collider or "M"
                continue
            tokens = term.split()
            if len(tokens) == 2:
                coef, name = _number(tokens[0], f"係数 in {equation!r}"), tokens[1]
            elif len(tokens) == 1:
                coef, name = 1.0, tokens[0]
            else:
                raise ValueError(f"反応式の項を解釈できない: {term!r} in {equation!r}")
            terms[name] = terms.get(name, 0.0) + coef
        sides.append(terms)
    return sides[0], sides[1], reversible, collider


def _format_coefficient(v: float) -> str:
    if abs(v - 1.0) < 1e-12:
        return ""
    if abs(v - round(v)) < 1e-12:
        return f"{int(round(v))} "
    return f"{v!r} "


def format_equation(reactants: dict, products: dict, reversible: bool, collider: str | None = None) -> str:
    def side(terms):
        text = " + ".join(f"{_format_coefficient(c)}{n}" for n, c in terms.items())
        if collider == "M":
            text += " + M"
        elif collider is not None:
            text += f" {collider}"
        return text

    return f"{side(reactants)} {'<=>' if reversible else '=>'} {side(products)}"


def _terms(names, column) -> dict:
    return {names[i]: float(column[i]) for i in np.nonzero(column)[0]}


# ----------------------------------------------------------------------------
# 書き出し
# ----------------------------------------------------------------------------


class _Dumper(yaml.SafeDumper):
    pass


def _represent_list(dumper, data):
    flow = all(not isinstance(v, (list, dict)) for v in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


def _represent_dict(dumper, data):
    flow = len(data) <= 6 and all(not isinstance(v, (list, dict)) for v in data.values())
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=flow)


_Dumper.add_representer(list, _represent_list)
_Dumper.add_representer(dict, _represent_dict)


def _atomic_weights(element_names: list, composition: np.ndarray, mw: np.ndarray) -> list:
    """分子量 = 組成 @ 原子量 を最小二乗で解く（OpenSMOKE++ の原子量を復元する）。"""
    used = composition.any(axis=0)
    weights = np.zeros(len(element_names))
    sol, *_ = np.linalg.lstsq(composition[:, used], mw, rcond=None)
    weights[used] = sol
    residual = np.abs(composition @ weights - mw).max() / mw.max()
    if residual > 1e-9:
        raise ValueError(f"化学種の分子量を原子量の和で表せない（相対残差 {residual:.2e}）")
    for i, e in enumerate(element_names):
        if not used[i]:
            weights[i] = STANDARD_ATOMIC_WEIGHTS.get(e.capitalize(), 1.0)
    return [float(w) for w in weights]


def _nasa_entry(thermo: NasaThermo, i: int) -> dict:
    return {
        "model": "NASA7",
        "temperature-ranges": [float(thermo.t_low[i]), float(thermo.t_mid[i]), float(thermo.t_high[i])],
        "data": [[float(v) for v in thermo.a_low[i]], [float(v) for v in thermo.a_high[i]]],
    }


def _orders_entry(names, order, nu) -> dict:
    out = {}
    for i in np.nonzero(np.abs(order - nu) > 0.0)[0]:
        out[names[i]] = float(order[i])
    return out


def _mark_duplicates(entries: list, keys: list) -> None:
    """同じ反応物・生成物（可逆なら逆向きも）・衝突相手の反応に `duplicate: true` を付ける。"""
    seen = {}
    for j, ks in enumerate(keys):
        for k in ks:
            seen.setdefault(k, set()).add(j)
    for ids in seen.values():
        if len(ids) > 1:
            for j in ids:
                entries[j]["duplicate"] = True


def _gas_reactions_to_yaml(gas: GasMechanism) -> list:
    kin = gas.kinetics
    names = gas.species_names
    st = kin.stoich
    tb = {int(r): s for s, r in enumerate(kin.thirdbody_reaction.tolist())}
    fo = {}
    if kin.falloff is not None:
        fo = {int(r): s for s, r in enumerate(kin.falloff.reaction.tolist())}
    entries, keys = [], []
    for j in range(kin.n_reactions):
        reac = _terms(names, st.nu_reactants[:, j])
        prod = _terms(names, st.nu_products[:, j])
        reversible = bool(kin.reversible[j])
        explicit = bool(kin.explicit_reversible[j])
        A = float(kin.sign_A[j]) * math.exp(float(kin.lnA[j]))
        rate = {"A": A, "b": float(kin.beta[j]), "Ea": float(kin.e_over_r[j])}
        entry = {}
        collider = None
        if j in fo:
            s = fo[j]
            f = kin.falloff
            single = int(f.single_species[s])
            collider = f"(+{names[single]})" if single >= 0 else "(+M)"
            entry["type"] = "falloff"
            entry["low-P-rate-constant"] = rate
            entry["high-P-rate-constant"] = {"A": math.exp(float(f.lnA_inf[s])), "b": float(f.beta_inf[s]),
                                             "Ea": float(f.e_over_r_inf[s])}
            kind = f.kind[s]
            if kind == "troe":
                troe = {"A": float(f.a[s]), "T3": float(f.b[s]), "T1": float(f.c[s])}
                if float(f.d[s]) != 0.0:
                    troe["T2"] = float(f.d[s])
                entry["Troe"] = troe
            elif kind == "sri":
                entry["SRI"] = {"A": float(f.a[s]), "B": float(f.b[s]), "C": float(f.c[s]), "D": float(f.d[s]),
                                "E": float(f.e[s])}
            if single < 0:
                eff = {names[i]: float(v) + 1.0 for i, v in enumerate(f.eff_minus_one[s].tolist()) if v != 0.0}
                if eff:
                    entry["efficiencies"] = eff
            if explicit:
                raise NotImplementedError(f"気相反応 {j + 1}: 陽な逆反応を持つ fall-off 反応は Cantera 形式で表せない")
        elif j in tb:
            collider = "M"
            entry["type"] = "three-body"
            entry["rate-constant"] = rate
            eff = {names[i]: float(v) + 1.0 for i, v in enumerate(kin.thirdbody_eff_minus_one[tb[j]].tolist())
                   if v != 0.0}
            if eff:
                entry["efficiencies"] = eff
        else:
            entry["rate-constant"] = rate
        if A < 0:
            entry["negative-A"] = True
        orders = _orders_entry(names, st.order_forward[:, j], st.nu_reactants[:, j])
        if orders:
            entry["orders"] = orders
            if any(st.nu_reactants[names.index(n), j] == 0 for n in orders):
                entry["nonreactant-orders"] = True
        if reversible and np.any(np.abs(st.order_reverse[:, j] - st.nu_products[:, j]) > 0):
            raise NotImplementedError(f"気相反応 {j + 1}: 逆反応の次数指定は Cantera 形式で表せない")
        ctype = collider if collider in (None, "M") else "falloff"
        if explicit:
            entries.append({"equation": format_equation(reac, prod, False, collider), **entry})
            keys.append([(tuple(reac.items()), tuple(prod.items()), ctype)])
            rev_entry = {k: v for k, v in entry.items() if k not in ("orders", "nonreactant-orders", "negative-A")}
            rev_entry["rate-constant"] = {"A": math.exp(float(kin.lnA_rev[j])), "b": float(kin.beta_rev[j]),
                                          "Ea": float(kin.e_over_r_rev[j])}
            entries.append({"equation": format_equation(prod, reac, False, collider), **rev_entry})
            keys.append([(tuple(prod.items()), tuple(reac.items()), ctype)])
            continue
        entries.append({"equation": format_equation(reac, prod, reversible, collider), **entry})
        k = [(tuple(reac.items()), tuple(prod.items()), ctype)]
        if reversible:
            k.append((tuple(prod.items()), tuple(reac.items()), ctype))
        keys.append(k)
    _mark_duplicates(entries, keys)
    return entries


def _surface_reactions_to_yaml(surf: SurfaceMechanism) -> tuple:
    """(Cantera 形式の反応, Langmuir-Hinshelwood 反応) を返す。"""
    kin = surf.kinetics
    names = surf.gas_species_names + surf.site_species_names
    st = kin.stoich
    cantera_entries, cantera_keys, lh_entries = [], [], []
    for j in range(kin.n_reactions):
        reac = _terms(names, st.nu_reactants[:, j])
        prod = _terms(names, st.nu_products[:, j])
        reversible = bool(kin.reversible[j])
        if bool(kin.explicit_reversible[j]):
            raise NotImplementedError(f"表面反応 {j + 1}: 陽な逆反応は未対応")
        entry = {"equation": format_equation(reac, prod, reversible)}
        lnA, beta = float(kin.lnA[j]), float(kin.beta[j])
        if bool(kin.needs_conversion[j]):
            # k (RT)^n = A R^n T^(b+n) exp(-E/RT)
            n = float(kin.forward_order[j])
            lnA += n * math.log(R_J_KMOL)
            beta += n
        rate = {"A": math.exp(lnA), "b": beta, "Ea": float(kin.e_over_r[j])}
        if bool(kin.stick[j]):
            entry["sticking-coefficient"] = rate
            entry["sticking-species"] = names[int(kin.stick_gas_species[j])]
            if bool(kin.stick_motz_wise[j]):
                entry["Motz-Wise"] = True
        else:
            entry["rate-constant"] = rate
        if bool(kin.coverage_dependent[j]):
            cov = {}
            for k in range(surf.n_site):
                eta, mu, eps = (float(kin.coverage_eta[j, k]), float(kin.coverage_mu[j, k]),
                                float(kin.coverage_epsilon[j, k]))
                if eta != 0.0 or mu != 0.0 or eps != 0.0:
                    cov[surf.site_species_names[k]] = {"a": eta, "m": mu, "E": eps / R_J_KMOL}
            entry["coverage-dependencies"] = cov
        orders = _orders_entry(names, st.order_forward[:, j], st.nu_reactants[:, j])
        if orders:
            entry["orders"] = orders
            if any(st.nu_reactants[names.index(n), j] == 0 for n in orders):
                entry["nonreactant-orders"] = True
        if reversible and np.any(np.abs(st.order_reverse[:, j] - st.nu_products[:, j]) > 0):
            raise NotImplementedError(f"表面反応 {j + 1}: 逆反応の次数指定は Cantera 形式で表せない")
        if bool(kin.langmuir[j]):
            lh = {}
            for g in np.nonzero(kin.langmuir_active[j].cpu().numpy())[0]:
                lh[names[g]] = {"lnA": float(kin.langmuir_lnA[j, g]), "b": float(kin.langmuir_beta[j, g]),
                                "H": float(kin.langmuir_h_over_r[j, g]), "order": float(kin.langmuir_order[j, g]),
                                "numerator": bool(kin.langmuir_numerator[j, g])}
            entry["opensmoke-langmuir"] = {"denominator-order": float(kin.langmuir_denominator_order[j]),
                                           "pressure-units": bool(kin.langmuir_pressure_units[j]), "species": lh}
            lh_entries.append(entry)
            continue
        cantera_entries.append(entry)
        k = [(tuple(reac.items()), tuple(prod.items()), None)]
        if reversible:
            k.append((tuple(prod.items()), tuple(reac.items()), None))
        cantera_keys.append(k)
    _mark_duplicates(cantera_entries, cantera_keys)
    return cantera_entries, lh_entries


def _ubiqep_to_yaml(surf: SurfaceMechanism, phase_name: str) -> dict:
    ubi = surf.kinetics.ubiqep
    raw = ubi.raw
    names = surf.gas_species_names + surf.site_species_names
    sites = surf.site_species_names
    st = surf.kinetics.stoich
    heats = []
    for j, h in enumerate(raw["heats"]):
        species = sites[j] if h["gas_index"] is None else names[h["gas_index"]]
        heats.append({"species": species, "Q0": float(h["q0"]),
                      "temperature-coefficient": float(h["temperature_coefficient"]),
                      "coverage": {sites[i]: float(a) for i, a in h["coverage"]}})
    type_names = {v: k for k, v in UBI_TYPES.items()}
    reactions = []
    for k, rec in enumerate(raw["pairs"]):
        sides = []
        for j, params in ((2 * k, rec), (2 * k + 1, rec["reverse"])):
            reac = _terms(names, st.nu_reactants[:, j])
            prod = _terms(names, st.nu_products[:, j])
            side = {"equation": format_equation(reac, prod, False), "A": float(params["A"]),
                    "b": float(params["beta"]), "sigma": float(params["sigma"]), "type": type_names[params["type"]]}
            orders = _orders_entry(names, st.order_forward[:, j], st.nu_reactants[:, j])
            if orders:
                side["orders"] = orders
            sides.append(side)
        if rec["adsorbing_gas"] is not None:
            sides[0]["adsorbing-species"] = names[rec["adsorbing_gas"]]
        roles = {role: (sites[v] if role.endswith("Star") else names[v]) for role, v in rec["indices"].items()}
        reactions.append({"class": int(rec["class"]), "roles": roles, "forward": sides[0], "reverse": sides[1]})
    return {"phase": phase_name, "reference-temperature": float(raw["reference_temperature"]),
            "chemisorption-heats": heats, "reactions": reactions}


def _transport_to_yaml(gas: GasMechanism) -> dict:
    tr = gas.transport
    names = gas.species_names
    n = len(names)
    out = {"phase": "gas", "viscosity-model": tr.viscosity_model,
           "fit-molecular-weights": [float(v) for v in tr.mw],
           "viscosity": {names[i]: [float(v) for v in tr.eta[i]] for i in range(n)},
           "conductivity": {names[i]: [float(v) for v in tr.lam[i]] for i in range(n)},
           "binary-diffusion": {f"{names[i]} {names[k]}": [float(v) for v in tr.gamma[i, k]]
                                for i in range(n) for k in range(i + 1, n)},
           "thermal-diffusion": {names[int(i)]: {names[k]: [float(v) for v in tr.teta[r, k]] for k in range(n)}
                                 for r, i in enumerate(tr.teta_species.tolist())}}
    if tr.lennard_jones is not None:
        out["lennard-jones"] = {names[i]: [float(v) for v in tr.lennard_jones[i]] for i in range(n)}
    return out


def mechanism_to_yaml(mech, path) -> None:
    gas, surf = mech.gas.to(dtype=torch.float64, device="cpu"), None
    if mech.surface is not None:
        surf = mech.surface.to(dtype=torch.float64, device="cpu")
    elements = list(gas.element_names)
    comp_rows = [gas.composition]
    mw_rows = [gas.mw.numpy()]
    if surf is not None:
        for e in surf.element_names:
            if e not in elements:
                elements.append(e)
        surf_comp = np.zeros((len(surf.gas_species_names) + surf.n_site, len(elements)))
        for i, e in enumerate(surf.element_names):
            surf_comp[:, elements.index(e)] = surf.composition[:, i]
        comp_rows.append(surf_comp[surf.n_gas:])
        mw_rows.append(surf.mw_all.numpy()[surf.n_gas:])
    gas_comp = np.zeros((gas.n_species, len(elements)))
    for i, e in enumerate(gas.element_names):
        gas_comp[:, elements.index(e)] = gas.composition[:, i]
    comp_rows[0] = gas_comp
    weights = _atomic_weights(elements, np.vstack(comp_rows), np.concatenate(mw_rows))

    doc = {
        "description": "Exported by pyopensmoke (OpenSMOKE++ compatible kinetics in Cantera YAML format)",
        "generator": "pyopensmoke",
        "units": {"length": "m", "quantity": "kmol", "activation-energy": "K"},
        "opensmoke-elements": [{"symbol": e, "atomic-weight": w} for e, w in zip(elements, weights)],
    }
    gas_phase = {"name": "gas", "thermo": "ideal-gas",
                 "elements": [{"opensmoke-elements": [e for e in gas.element_names]}],
                 "species": list(gas.species_names)}
    has_gas_reactions = gas.kinetics is not None and gas.kinetics.n_reactions > 0
    gas_phase["kinetics"] = "gas"
    gas_phase["reactions"] = ["gas-reactions"] if has_gas_reactions else "none"
    gas_phase["state"] = {"T": 300.0, "P": P_ATM}
    phases = [gas_phase]
    species = [{"name": n, "composition": {e: float(gas.composition[i, k]) for k, e in enumerate(gas.element_names)
                                           if gas.composition[i, k] != 0.0},
                "thermo": _nasa_entry(gas.thermo, i)} for i, n in enumerate(gas.species_names)]
    if has_gas_reactions:
        doc_gas_reactions = _gas_reactions_to_yaml(gas)
    if surf is not None:
        if surf.n_phases != 1:
            raise NotImplementedError("サイト相が複数の表面機構は YAML に書き出せない")
        site_elements = [e for k, e in enumerate(surf.element_names) if surf.composition[surf.n_gas:, k].any()]
        surf_phase = {"name": surf.material_name, "thermo": "ideal-surface", "adjacent-phases": ["gas"],
                      "elements": [{"opensmoke-elements": site_elements}],
                      "species": list(surf.site_species_names), "kinetics": "surface",
                      "site-density": float(surf.site_density[0])}
        for k, n in enumerate(surf.site_species_names):
            i = surf.n_gas + k
            entry = {"name": n, "composition": {e: float(surf.composition[i, m])
                                                for m, e in enumerate(surf.element_names)
                                                if surf.composition[i, m] != 0.0},
                     "thermo": _nasa_entry(surf.thermo, i)}
            if float(surf.occupancies[k]) != 1.0:
                entry["sites"] = float(surf.occupancies[k])
            species.append(entry)
        lh = []
        if surf.kinetics.kind == "ubiqep":
            surf_phase["reactions"] = "none"
        else:
            cantera_reactions, lh = _surface_reactions_to_yaml(surf)
            surf_phase["reactions"] = ["surface-reactions"] if cantera_reactions else "none"
        phases.append(surf_phase)
    doc["phases"] = phases
    doc["species"] = species
    if has_gas_reactions:
        doc["gas-reactions"] = doc_gas_reactions
    if surf is not None:
        if surf.kinetics.kind == "ubiqep":
            doc["opensmoke-ubiqep"] = _ubiqep_to_yaml(surf, surf.material_name)
        else:
            if cantera_reactions:
                doc["surface-reactions"] = cantera_reactions
            if lh:
                doc["opensmoke-surface-reactions"] = {"phase": surf.material_name, "reactions": lh}
    if gas.transport is not None:
        doc["opensmoke-transport"] = _transport_to_yaml(gas)
    Path(path).write_text(yaml.dump(doc, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120))


# ----------------------------------------------------------------------------
# 読み込み
# ----------------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    """YAML 1.2 寄りのローダ（Cantera と同じく NO・ON などを真偽値にしない。NO は一酸化窒素）。"""


_Loader.yaml_implicit_resolvers = {
    key: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
                              list("tTfF"))


def _resolve_list(doc: dict, value, default_section: str, what: str) -> list:
    """phase.species / phase.reactions の指定を、同じファイル内の要素のリストに展開する。"""
    if value is None:
        value = "all"
    if value == "none":
        return []
    if value == "declared-species":
        raise NotImplementedError(f"{what}: declared-species filtering is not supported")
    if value == "all":
        return list(doc.get(default_section, []))
    if isinstance(value, str):
        value = [value]
    out = []
    for item in value:
        if isinstance(item, str):
            if item in doc and isinstance(doc[item], list):
                out += doc[item]  # 節の名前
            elif "/" in item:
                raise NotImplementedError(f"{what}: 他ファイルの参照 {item!r} は未対応")
            else:
                if default_section == "reactions":
                    raise ValueError(f"{what}: missing reaction section {item!r}")
                out.append(item)  # 化学種名
        elif isinstance(item, dict):
            for section, names in item.items():
                if "/" in section or section.endswith(".yaml"):
                    raise NotImplementedError(f"{what}: 他ファイルの参照 {section!r} は未対応")
                if section not in doc:
                    raise ValueError(f"{what}: 節 {section!r} がない")
                entries = doc[section]
                if names == "declared-species":
                    raise NotImplementedError(f"{what}: declared-species filtering is not supported")
                if names == "all":
                    out += entries
                else:
                    by_name = {e["name"]: e for e in entries} if entries and isinstance(entries[0], dict) else {}
                    out += [by_name.get(n, n) for n in names]
        else:
            raise ValueError(f"{what}: 解釈できない指定 {item!r}")
    return out


def _phase_species(doc: dict, phase: dict) -> list:
    items = _resolve_list(doc, phase.get("species"), "species", f"phase {phase['name']} species")
    by_name = {e["name"]: e for e in doc.get("species", [])}
    out = []
    for it in items:
        if isinstance(it, str):
            if it not in by_name:
                raise ValueError(f"化学種 {it!r} の定義がない")
            it = by_name[it]
        out.append(it)
    return out


def _element_weights(doc: dict, phase: dict) -> dict:
    weights = {}
    spec = phase.get("elements")
    if spec is None:
        return weights
    for item in spec if isinstance(spec, list) else [spec]:
        if isinstance(item, str):
            weights[item] = STANDARD_ATOMIC_WEIGHTS.get(item)
        else:
            for section, symbols in item.items():
                defs = {} if section == "default" else {e["symbol"]: e for e in doc.get(section, [])}
                for s in symbols:
                    if s in defs:
                        weights[s] = _number(defs[s]["atomic-weight"], f"element {s}")
                    else:
                        weights[s] = STANDARD_ATOMIC_WEIGHTS.get(s)
    return weights


def _nasa(entries: list) -> NasaThermo:
    a_low, a_high, t_low, t_mid, t_high = [], [], [], [], []
    for e in entries:
        th = e.get("thermo")
        if th is None or th.get("model") != "NASA7":
            raise NotImplementedError(f"化学種 {e['name']}: 熱力学モデル {None if th is None else th.get('model')} は未対応")
        if "reference-pressure" in th and th["reference-pressure"] not in (P_ATM, "1 atm", "101325 Pa"):
            raise NotImplementedError("NASA7 equilibrium constants require a reference pressure of 1 atm")
        ranges = [_number(v, "temperature-ranges") for v in th["temperature-ranges"]]
        data = [[_number(v, "NASA7") for v in row] for row in th["data"]]
        if len(ranges) == 3 and len(data) == 2:
            lo, hi = data
            t_low.append(ranges[0]), t_mid.append(ranges[1]), t_high.append(ranges[2])
        elif len(ranges) == 2 and len(data) == 1:
            lo = hi = data[0]
            t_low.append(ranges[0]), t_mid.append(ranges[1]), t_high.append(ranges[1])
        else:
            raise NotImplementedError(f"化学種 {e['name']}: NASA7 の温度区間 {len(ranges) - 1} 個は未対応")
        a_low.append(lo)
        a_high.append(hi)
    t = torch.as_tensor
    return NasaThermo(a_high=t(np.array(a_high, dtype=float)), a_low=t(np.array(a_low, dtype=float)),
                      t_low=t(np.array(t_low)), t_mid=t(np.array(t_mid)), t_high=t(np.array(t_high)))


def _composition(entries: list, elements: list) -> np.ndarray:
    comp = np.zeros((len(entries), len(elements)))
    for i, e in enumerate(entries):
        for el, n in e.get("composition", {}).items():
            if el not in elements:
                raise ValueError(f"化学種 {e['name']} の元素 {el} が相の元素に含まれていない")
            comp[i, elements.index(el)] = _number(n, f"composition of {e['name']}")
    return comp


def _molecular_weights(comp: np.ndarray, elements: list, weights: dict) -> np.ndarray:
    aw = []
    for e in elements:
        w = weights.get(e)
        if w is None:
            w = STANDARD_ATOMIC_WEIGHTS.get(e) or STANDARD_ATOMIC_WEIGHTS.get(e.capitalize())
        if w is None:
            raise ValueError(f"元素 {e} の原子量が分からない（elements 節で atomic-weight を与えること）")
        aw.append(w)
    return comp @ np.array(aw)


def _check_entries(entries: list, what: str) -> None:
    """反応の節に Cantera の節ごとの units 指定などがあれば、黙って無視せずにエラーにする。"""
    for e in entries:
        if not isinstance(e, dict) or "equation" not in e:
            if isinstance(e, dict) and "units" in e:
                raise NotImplementedError(f"{what}: 反応の節の中の units 指定は未対応（ファイル先頭の units を使うこと）")
            raise ValueError(f"{what}: equation のない項目 {e!r}")
        if "units" in e:
            raise NotImplementedError(f"{what} {e['equation']!r}: 反応ごとの units 指定は未対応")


def _stoich_from_entries(entries, names, gas_mask=None) -> tuple:
    n, n_r = len(names), len(entries)
    index = {s: i for i, s in enumerate(names)}
    nu_r = np.zeros((n, n_r))
    nu_p = np.zeros((n, n_r))
    order_f = np.zeros((n, n_r))
    order_r = np.zeros((n, n_r))
    reversible = np.zeros(n_r, bool)
    colliders = []
    for j, e in enumerate(entries):
        reac, prod, rev, collider = parse_equation(e["equation"])
        for side, mat in ((reac, nu_r), (prod, nu_p)):
            for s, c in side.items():
                if s not in index:
                    raise ValueError(f"反応 {e['equation']!r}: 化学種 {s!r} が相にない")
                mat[index[s], j] += c
        order_f[:, j] = nu_r[:, j]
        for s, o in (e.get("orders") or {}).items():
            order_f[index[s], j] = _number(o, f"order of {s}")
        reversible[j] = rev
        if rev:
            order_r[:, j] = nu_p[:, j]
        colliders.append(collider)
    gas_mask = np.ones(n, bool) if gas_mask is None else gas_mask
    change = (nu_p - nu_r)[gas_mask].sum(axis=0)
    return Stoichiometry(nu_r, nu_p, order_f, order_r, change), reversible, colliders


def _rate_factor(order_by_species: np.ndarray, conc_factor: np.ndarray, rate_factor: float) -> float:
    """k_SI = A_file · (速度の換算) / Π (濃度の換算)^次数。"""
    return rate_factor / float(np.prod(conc_factor ** order_by_species))


def _gas_kinetics_from_yaml(entries: list, names: list, units: Units) -> GasKinetics:
    n = len(names)
    _check_entries(entries, "気相反応")
    for e in entries:
        typ = e.get("type", "elementary")
        if typ not in SUPPORTED_GAS_TYPES:
            raise NotImplementedError(f"気相反応 {e['equation']!r}: 型 {typ!r} は未対応")
    stoich, reversible, colliders = _stoich_from_entries(entries, names)
    for e, collider in zip(entries, colliders):
        typ = e.get("type")
        if typ == "three-body" and collider != "M":
            # Cantera 3 の「衝突相手を化学種で書く三体反応」（例 H + O2 + O2 => HO2 + O2）は未対応
            raise NotImplementedError(f"気相反応 {e['equation']!r}: + M のない three-body 反応は未対応")
        if typ == "falloff" and (collider is None or collider == "M"):
            raise NotImplementedError(f"気相反応 {e['equation']!r}: fall-off 反応は (+M) または (+化学種) で書くこと")
    n_r = len(entries)
    c_gas = units.gas_concentration()
    conc = np.full(n, c_gas)
    lnA, sign, beta, e_over_r = (np.zeros(n_r) for _ in range(4))
    explicit = np.zeros(n_r, bool)
    lnA_rev, beta_rev, e_over_r_rev = (np.zeros(n_r) for _ in range(3))
    tb_idx, tb_eff = [], []
    fo_idx, fo_rows = [], []
    for j, e in enumerate(entries):
        typ = e.get("type")
        collider = colliders[j]
        is_falloff = typ == "falloff" or (collider is not None and collider != "M")
        is_three_body = typ == "three-body" or (collider == "M" and not is_falloff)
        rate_unit = c_gas / units.time
        order = stoich.order_forward[:, j]
        eff = np.zeros(n)
        if not is_falloff and any(k in e for k in ("Troe", "SRI", "low-P-rate-constant", "high-P-rate-constant")):
            raise ValueError(f"{e['equation']}: falloff data without a falloff reaction")
        if "Troe" in e and "SRI" in e:
            raise ValueError(f"{e['equation']}: specify either Troe or SRI")
        if collider not in ("M", "(+M)") and ("efficiencies" in e or "default-efficiency" in e):
            raise NotImplementedError(f"{e['equation']}: efficiencies require a generic third body")
        if is_falloff or is_three_body:
            default = _number(e.get("default-efficiency", 1.0), "default-efficiency")
            eff[:] = default - 1.0
            for s, v in (e.get("efficiencies") or {}).items():
                if s not in names:
                    raise ValueError(f"{e['equation']}: unknown third body {s!r}")
                eff[names.index(s)] = _number(v, f"efficiency of {s}") - 1.0
        if is_falloff:
            A, b, E = _arrhenius(e["low-P-rate-constant"], units, f"{e['equation']} low-P")
            A_inf, b_inf, E_inf = _arrhenius(e["high-P-rate-constant"], units, f"{e['equation']} high-P")
            k0_factor = _rate_factor(order, conc, rate_unit) / c_gas
            kinf_factor = _rate_factor(order, conc, rate_unit)
            A *= k0_factor
            A_inf *= kinf_factor
            single = -1
            if collider not in (None, "M", "(+M)"):
                single = names.index(collider[2:-1])
                eff[:] = 0.0
            if "Troe" in e:
                t = e["Troe"]
                kind, coeffs = "troe", [_number(t["A"], "Troe.A"), _number(t["T3"], "Troe.T3"),
                                        _number(t["T1"], "Troe.T1"), _number(t.get("T2", 0.0), "Troe.T2"), 0.0]
            elif "SRI" in e:
                t = e["SRI"]
                kind, coeffs = "sri", [_number(t["A"], "SRI.A"), _number(t["B"], "SRI.B"), _number(t["C"], "SRI.C"),
                                       _number(t.get("D", 1.0), "SRI.D"), _number(t.get("E", 0.0), "SRI.E")]
            else:
                kind, coeffs = "lindemann", [0.0] * 5
            if e.get("opensmoke-reverse-rate-constant") is not None:
                raise NotImplementedError(f"気相反応 {e['equation']!r}: fall-off 反応の陽な逆反応は未対応")
            fo_idx.append(j)
            fo_rows.append((math.log(A_inf), b_inf, E_inf, kind, coeffs, eff, single))
        else:
            A, b, E = _arrhenius(e["rate-constant"], units, e["equation"])
            factor = _rate_factor(order, conc, rate_unit)
            if is_three_body:
                factor /= c_gas
                tb_idx.append(j)
                tb_eff.append(eff)
            A *= factor
            rev = e.get("opensmoke-reverse-rate-constant")
            if rev is not None:
                # 陽な逆反応（CHEMKIN の REV）。逆向きの次数は生成物の係数
                if not reversible[j]:
                    raise ValueError(f"気相反応 {e['equation']!r}: 陽な逆反応は可逆反応にだけ書ける")
                Ar, br, Er = _arrhenius(rev, units, f"{e['equation']} reverse")
                rfactor = _rate_factor(stoich.order_reverse[:, j], conc, rate_unit)
                if is_three_body:
                    rfactor /= c_gas
                Ar *= rfactor
                if Ar <= 0:
                    raise ValueError(f"気相反応 {e['equation']!r}: 逆反応の頻度因子は正であること")
                explicit[j] = True
                lnA_rev[j], beta_rev[j], e_over_r_rev[j] = math.log(Ar), br, Er
        if A < 0 and not e.get("negative-A", False):
            raise ValueError(f"気相反応 {e['equation']!r}: 負の頻度因子には negative-A: true が必要")
        sign[j] = -1.0 if A < 0 else 1.0
        lnA[j] = math.log(abs(A))
        beta[j] = b
        e_over_r[j] = E
    falloff = None
    if fo_idx:
        t = torch.as_tensor
        falloff = FallOffData(
            reaction=t(np.array(fo_idx, dtype=np.int64)),
            lnA_inf=t(np.array([r[0] for r in fo_rows])), beta_inf=t(np.array([r[1] for r in fo_rows])),
            e_over_r_inf=t(np.array([r[2] for r in fo_rows])), kind=[r[3] for r in fo_rows],
            a=t(np.array([r[4][0] for r in fo_rows])), b=t(np.array([r[4][1] for r in fo_rows])),
            c=t(np.array([r[4][2] for r in fo_rows])), d=t(np.array([r[4][3] for r in fo_rows])),
            e=t(np.array([r[4][4] for r in fo_rows])),
            eff_minus_one=t(np.array([r[5] for r in fo_rows])),
            single_species=t(np.array([r[6] for r in fo_rows], dtype=np.int64)),
        )
    t = torch.as_tensor
    return GasKinetics(
        stoich=stoich, lnA=t(lnA), sign_A=t(sign), beta=t(beta), e_over_r=t(e_over_r),
        reversible=t(reversible), thermo_reversible=t(reversible & ~explicit), explicit_reversible=t(explicit),
        lnA_rev=t(lnA_rev), beta_rev=t(beta_rev), e_over_r_rev=t(e_over_r_rev),
        thirdbody_reaction=t(np.array(tb_idx, dtype=np.int64)),
        thirdbody_eff_minus_one=t(np.array(tb_eff).reshape(len(tb_idx), n)),
        falloff=falloff,
    )


def _transport_from_yaml(spec: dict, names: list) -> TransportFits:
    n = len(names)
    eta = np.array([[_number(v, "viscosity") for v in spec["viscosity"][s]] for s in names])
    lam = np.array([[_number(v, "conductivity") for v in spec["conductivity"][s]] for s in names])
    gamma = np.zeros((n, n, 4))
    for i in range(n):
        for k in range(i + 1, n):
            key = f"{names[i]} {names[k]}"
            alt = f"{names[k]} {names[i]}"
            g = spec["binary-diffusion"].get(key, spec["binary-diffusion"].get(alt))
            gamma[i, k] = gamma[k, i] = [_number(v, "binary-diffusion") for v in g]
    teta_species = [names.index(s) for s in spec.get("thermal-diffusion", {})]
    teta = np.zeros((len(teta_species), n, 4))
    for r, s in enumerate(spec.get("thermal-diffusion", {})):
        for k, other in enumerate(names):
            teta[r, k] = [_number(v, "thermal-diffusion") for v in spec["thermal-diffusion"][s][other]]
    lj = None
    if "lennard-jones" in spec:
        lj = np.array([[_number(v, "lennard-jones") for v in spec["lennard-jones"][s]] for s in names])
    t = torch.as_tensor
    return TransportFits(mw=t(np.array([_number(v, "fit-molecular-weights") for v in spec["fit-molecular-weights"]])),
                         eta=t(eta), lam=t(lam), gamma=t(gamma), teta=t(teta),
                         teta_species=t(np.array(teta_species, dtype=np.int64)),
                         viscosity_model=spec.get("viscosity-model", "Wilke"), lennard_jones=lj)


_GEOMETRY = {"atom": 0, "linear": 1, "nonlinear": 2}


def _transport_from_lennard_jones(entries: list, names: list, mw: np.ndarray, thermo: NasaThermo):
    """化学種の `transport`（Cantera の gas モデル）から、前処理器と同じ当てはめ係数を作る（pyopensmoke.chemkin）。"""
    from types import SimpleNamespace

    from .chemkin import fit_transport

    missing = [e["name"] for e in entries if "transport" not in e]
    if missing:
        warnings.warn(f"輸送パラメータのない化学種 {missing} があるので、輸送物性なしで読み込む", RuntimeWarning,
                      stacklevel=4)
        return None
    rows = []
    for e in entries:
        tr = e["transport"]
        if tr.get("model", "gas") != "gas" or tr.get("geometry") not in _GEOMETRY:
            raise NotImplementedError(f"化学種 {e['name']}: 輸送モデル {tr.get('model')!r}・形 {tr.get('geometry')!r}")
        rows.append((_GEOMETRY[tr["geometry"]], _number(tr["well-depth"], "well-depth"),
                     _number(tr["diameter"], "diameter"), _number(tr.get("dipole", 0.0), "dipole"),
                     _number(tr.get("polarizability", 0.0), "polarizability"),
                     _number(tr.get("rotational-relaxation", 0.0), "rotational-relaxation")))
    records = [SimpleNamespace(high=thermo.a_high[i].tolist(), low=thermo.a_low[i].tolist(),
                               t_mid=float(thermo.t_mid[i])) for i in range(len(names))]
    return fit_transport(names, np.asarray(mw, dtype=float), records, rows)


def _surface_from_yaml(doc, phase, gas: GasMechanism, units: Units) -> SurfaceMechanism:
    if phase.get("thermo") not in SURFACE_THERMO:
        raise NotImplementedError(f"表面相の熱力学モデル {phase.get('thermo')!r} は未対応（ideal-surface のみ）")
    if phase.get("kinetics") not in (None, "none", "surface", "interface"):
        raise NotImplementedError(f"surface kinetics {phase['kinetics']!r} is not supported")
    site_entries = _phase_species(doc, phase)
    site_names = [e["name"] for e in site_entries]
    weights = {**_element_weights(doc, phase)}
    elements = list(gas.element_names)
    for e in site_entries:
        for el in e.get("composition", {}):
            if el not in elements:
                elements.append(el)
    gas_comp = np.zeros((gas.n_species, len(elements)))
    gas_comp[:, :len(gas.element_names)] = gas.composition
    site_comp = _composition(site_entries, elements)
    try:
        gas_weights = dict(zip(gas.element_names, _atomic_weights_from(gas)))
    except ValueError:
        gas_weights = {}
    site_mw = _molecular_weights(site_comp, elements, {**gas_weights, **weights})
    n_gas, n_site = gas.n_species, len(site_names)
    names = gas.species_names + site_names
    mw_all = np.concatenate([gas.mw.cpu().numpy(), site_mw])
    gas_thermo = gas.thermo
    site_thermo = _nasa(site_entries)
    thermo = NasaThermo(*(torch.cat([getattr(gas_thermo, f), getattr(site_thermo, f)])
                          for f in ("a_high", "a_low", "t_low", "t_mid", "t_high")))
    occ = np.array([_number(e.get("sites", 1.0), "sites") for e in site_entries])
    density = _number(phase["site-density"], "site-density") * units.surface_concentration()

    ubi_spec = doc.get("opensmoke-ubiqep")
    if ubi_spec is not None and ubi_spec.get("phase", phase["name"]) != phase["name"]:
        ubi_spec = None
    lh_spec = doc.get("opensmoke-surface-reactions")
    lh_entries = []
    if lh_spec is not None and lh_spec.get("phase", phase["name"]) == phase["name"]:
        lh_entries = list(lh_spec["reactions"])
    gas_mask = np.zeros(len(names), bool)
    gas_mask[:n_gas] = True
    index = {s: i for i, s in enumerate(names)}

    if ubi_spec is not None:
        entries = []
        for r in ubi_spec["reactions"]:
            entries += [r["forward"], r["reverse"]]
        kind = "ubiqep"
    else:
        entries = _resolve_list(doc, phase.get("reactions"), "reactions", f"phase {phase['name']} reactions")
        entries = entries + lh_entries
        kind = "conventional"
    _check_entries(entries, "表面反応")
    stoich, reversible, colliders = _stoich_from_entries(entries, names, gas_mask)
    n_r = len(entries)
    if any(c is not None for c in colliders):
        raise NotImplementedError("第三体を含む表面反応は未対応")

    conc = np.concatenate([np.full(n_gas, units.gas_concentration()), np.full(n_site, units.surface_concentration())])
    rate_unit = units.surface_concentration() / units.time
    lnA, beta, e_over_r = (np.zeros(n_r) for _ in range(3))
    stick = np.zeros(n_r, bool)
    motz = np.zeros(n_r, bool)
    stick_power = np.zeros(n_r)
    stick_coef = np.zeros(n_r)
    stick_gas = np.full(n_r, -1, dtype=np.int64)
    cov = np.zeros(n_r, bool)
    cov_eta, cov_mu, cov_eps = (np.zeros((n_r, n_site)) for _ in range(3))
    lang = np.zeros(n_r, bool)
    l_lnA, l_beta, l_h, l_order = (np.zeros((n_r, n_gas)) for _ in range(4))
    l_active = np.zeros((n_r, n_gas), bool)
    l_num = np.zeros((n_r, n_gas), bool)
    l_den = np.zeros(n_r)
    l_units = np.zeros(n_r, bool)
    motz_default = bool(phase.get("Motz-Wise", False))
    if kind == "conventional":
        for j, e in enumerate(entries):
            if "type" in e and e["type"] not in ("interface", "sticking", "elementary",
                                                   "interface-Arrhenius", "sticking-Arrhenius"):
                raise NotImplementedError(f"表面反応 {e['equation']!r}: 型 {e['type']!r} は未対応")
            if ("sticking-coefficient" in e) == ("rate-constant" in e):
                raise ValueError(f"{e['equation']}: specify exactly one surface rate law")
            if "sticking-coefficient" not in e and (
                    "Motz-Wise" in e or "sticking-species" in e or e.get("type", "").startswith("sticking")):
                raise ValueError(f"{e['equation']}: missing sticking-coefficient")
            if "sticking-coefficient" in e:
                A, b, E = _arrhenius(e["sticking-coefficient"], units, e["equation"])
                stick[j] = True
                motz[j] = bool(e.get("Motz-Wise", motz_default))
                gas_reactants = [s for s in (parse_equation(e["equation"])[0]) if index[s] < n_gas]
                sp = e.get("sticking-species")
                if sp is None:
                    if len(gas_reactants) != 1:
                        raise ValueError(f"表面反応 {e['equation']!r}: sticking-species を指定すること")
                    sp = gas_reactants[0]
                g = index[sp]
                stick_gas[j] = g
                stick_power[j], stick_coef[j] = _sticking_terms(stoich, j, g, n_gas, occ, mw_all)
            else:
                A, b, E = _arrhenius(e["rate-constant"], units, e["equation"])
                A *= _rate_factor(stoich.order_forward[:, j], conc, rate_unit)
            if A <= 0:
                raise ValueError(f"表面反応 {e['equation']!r}: 頻度因子は正であること")
            lnA[j], beta[j], e_over_r[j] = math.log(A), b, E
            for s, c in (e.get("coverage-dependencies") or {}).items():
                if s not in site_names:
                    raise NotImplementedError(f"表面反応 {e['equation']!r}: サイト種以外 {s!r} の被覆率依存は未対応")
                if isinstance(c, (list, tuple)):
                    c = dict(zip(("a", "m", "E"), c))
                k = site_names.index(s)
                cov[j] = True
                cov_eta[j, k] = _number(c.get("a", 0.0), "coverage a")
                cov_mu[j, k] = _number(c.get("m", 0.0), "coverage m")
                cov_eps[j, k] = units.e_over_r(c.get("E", 0.0), "coverage E") * R_J_KMOL
            lh = e.get("opensmoke-langmuir")
            if lh is not None:
                lang[j] = True
                l_den[j] = _number(lh.get("denominator-order", 2.0), "denominator-order")
                l_units[j] = bool(lh.get("pressure-units", False))
                for s, p in lh["species"].items():
                    g = index[s]
                    l_active[j, g] = True
                    l_num[j, g] = bool(p.get("numerator", False))
                    l_lnA[j, g] = _number(p["lnA"], "lnA")
                    l_beta[j, g] = _number(p.get("b", 0.0), "b")
                    l_h[j, g] = _number(p.get("H", 0.0), "H")
                    l_order[j, g] = _number(p.get("order", 1.0), "order")

    dsl, dng, site_change = _site_terms(stoich, n_gas, [density], np.zeros(n_site, int), occ, reversible)

    ubiqep = None
    if kind == "ubiqep":
        if reversible.any() or lh_entries or _resolve_list(doc, phase.get("reactions"), "reactions", phase["name"]):
            raise NotImplementedError("UBI-QEP requires irreversible pairs without other surface reactions")
        if (not np.array_equal(stoich.nu_products[:, ::2], stoich.nu_reactants[:, 1::2])
                or not np.array_equal(stoich.nu_reactants[:, ::2], stoich.nu_products[:, 1::2])):
            raise ValueError("UBI-QEP reverse stoichiometry must invert the forward reaction")
        site_index = {s: k for k, s in enumerate(site_names)}
        heats_by = {h["species"]: h for h in ubi_spec["chemisorption-heats"]}

        def heat_row(h, gas_index):
            return {"gas_index": gas_index,
                    "temperature_coefficient": _number(h.get("temperature-coefficient", 0.0), "temperature-coefficient"),
                    "q0": _number(h.get("Q0", 0.0), "Q0"),
                    "coverage": [(site_index[s], _number(a, "coverage")) for s, a in (h.get("coverage") or {}).items()]}

        heats = [heat_row(heats_by.get(s, {}), None) for s in site_names]
        heats += [heat_row(h, index[h["species"]]) for h in ubi_spec["chemisorption-heats"]
                  if h["species"] not in site_index]
        pairs = []
        for r in ubi_spec["reactions"]:
            f, rv = r["forward"], r["reverse"]
            ads = f.get("adsorbing-species")
            if UBI_TYPES[f["type"]] == UBIQEP_ADSORPTION and ads is None:
                raise ValueError(f"UBI-QEP 反応 {f['equation']!r}: adsorbing-species が必要")
            pairs.append({
                "A": _number(f["A"], "A"), "beta": _number(f.get("b", 0.0), "b"), "sigma": _number(f["sigma"], "sigma"),
                "class": int(r["class"]), "type": UBI_TYPES[f["type"]],
                "adsorbing_gas": None if ads is None else index[ads],
                "indices": {role: (site_index[s] if role.endswith("Star") else index[s]) for role, s in r["roles"].items()},
                "reverse": {"A": _number(rv["A"], "A"), "beta": _number(rv.get("b", 0.0), "b"),
                            "sigma": _number(rv["sigma"], "sigma"), "type": UBI_TYPES[rv["type"]]},
            })
        ubiqep = build_ubiqep(_number(ubi_spec["reference-temperature"], "reference-temperature"), heats, pairs,
                              mw_all, n_site)
        if reversible.any():
            raise ValueError("UBI-QEP の反応は不可逆（=>）で書くこと")

    t = torch.as_tensor
    zeros_r = np.zeros(n_r)
    kinetics = SurfaceKinetics(
        stoich=stoich, kind=kind, lnA=t(lnA), beta=t(beta), e_over_r=t(e_over_r),
        forward_order=t(stoich.order_forward.sum(axis=0)), needs_conversion=t(np.zeros(n_r, bool)),
        reversible=t(reversible), thermo_reversible=t(reversible.copy()), explicit_reversible=t(np.zeros(n_r, bool)),
        lnA_rev=t(zeros_r), beta_rev=t(zeros_r.copy()), e_over_r_rev=t(zeros_r.copy()),
        delta_sigma_log_gamma0=t(dsl), delta_nu_gas=t(dng),
        stick=t(stick), stick_motz_wise=t(motz), stick_power=t(stick_power), stick_coefficient=t(stick_coef),
        stick_gas_species=t(stick_gas),
        coverage_dependent=t(cov), coverage_eta=t(cov_eta), coverage_mu=t(cov_mu), coverage_epsilon=t(cov_eps),
        langmuir=t(lang), langmuir_lnA=t(l_lnA), langmuir_beta=t(l_beta), langmuir_h_over_r=t(l_h),
        langmuir_order=t(l_order), langmuir_active=t(l_active), langmuir_numerator=t(l_num),
        langmuir_denominator_order=t(l_den), langmuir_pressure_units=t(l_units),
        site_change=t(site_change), ubiqep=ubiqep,
    )
    full_comp = np.vstack([gas_comp, site_comp])
    surf = SurfaceMechanism(
        gas_species_names=list(gas.species_names), site_species_names=site_names, bulk_species_names=[],
        element_names=elements, composition=full_comp, mw_all=t(mw_all), thermo=thermo,
        material_name=phase["name"], phase_names=[phase["name"]], site_density=t(np.array([density])),
        site_phase=t(np.zeros(n_site, dtype=np.int64)), occupancies=t(occ), kinetics=kinetics,
        reaction_equations=[e["equation"] for e in entries],
    )
    return surf


def _atomic_weights_from(gas: GasMechanism) -> list:
    return _atomic_weights(gas.element_names, gas.composition, gas.mw.cpu().numpy())


def mechanism_from_yaml(path, gas_phase: str | None = None, surface_phase: str | None = None):
    path = Path(path)
    doc = yaml.load(path.read_text(), Loader=_Loader)
    return mechanism_from_doc(doc, gas_phase=gas_phase, surface_phase=surface_phase, source=path.name)


def mechanism_from_doc(doc: dict, gas_phase: str | None = None, surface_phase: str | None = None,
                       source: str = ""):
    """読み込んだ YAML の辞書（Cantera 形式 + opensmoke- 拡張節）から Mechanism を作る。"""
    from .mechanism import Mechanism

    units = Units(doc.get("units"))
    phases = doc.get("phases") or []
    gas_candidates = [p for p in phases if p.get("thermo") == "ideal-gas" and (gas_phase in (None, p["name"]))]
    if not gas_candidates:
        raise ValueError("ideal-gas の相がない")
    if len(gas_candidates) > 1:
        raise ValueError("multiple ideal gases, select gas_phase explicitly")
    gphase = gas_candidates[0]
    if gphase.get("transport") not in (None, "none", "mixture-averaged", "Mix"):
        raise NotImplementedError(f"unsupported transport model {gphase['transport']!r}")
    if gphase.get("kinetics") not in (None, "none", "gas", "bulk"):
        raise NotImplementedError(f"gas kinetics {gphase['kinetics']!r} is not supported")
    entries = _phase_species(doc, gphase)
    names = [e["name"] for e in entries]
    weights = _element_weights(doc, gphase)
    elements = list(weights) if weights else sorted({el for e in entries for el in e.get("composition", {})})
    comp = _composition(entries, elements)
    mw = _molecular_weights(comp, elements, weights)
    thermo = _nasa(entries)
    transport = None
    tr = doc.get("opensmoke-transport")
    if tr is not None and tr.get("phase", gphase["name"]) == gphase["name"]:
        transport = _transport_from_yaml(tr, names)
    elif any("transport" in e for e in entries):
        transport = _transport_from_lennard_jones(entries, names, mw, thermo)
    kinetics = None
    if gphase.get("kinetics") not in (None, "none"):
        reaction_entries = _resolve_list(doc, gphase.get("reactions"), "reactions", f"phase {gphase['name']} reactions")
        if reaction_entries:
            kinetics = _gas_kinetics_from_yaml(reaction_entries, names, units)
    gas = GasMechanism(species_names=names, element_names=elements, composition=comp, mw=torch.as_tensor(mw),
                       thermo=thermo, transport=transport, kinetics=kinetics)
    if kinetics is not None:
        gas.reaction_equations = [e["equation"] for e in reaction_entries]

    surface = None
    surf_candidates = [p for p in phases if p.get("thermo") in SURFACE_THERMO
                       and (surface_phase in (None, p["name"]))]
    if surface_phase is None and any(p.get("thermo") not in ("ideal-gas", "ideal-surface") for p in phases):
        raise NotImplementedError("only ideal-gas and ideal-surface phases are supported")
    if surface_phase is not None and not surf_candidates:
        raise ValueError(f"表面相 {surface_phase!r} がない")
    if surf_candidates:
        if len(surf_candidates) > 1 and surface_phase is None:
            raise ValueError(f"表面相が複数ある（{[p['name'] for p in surf_candidates]}）。surface_phase で選ぶこと")
        adjacent = surf_candidates[0].get("adjacent-phases")
        if adjacent is not None and adjacent != [gphase["name"]]:
            raise NotImplementedError("surface must be adjacent only to the selected gas")
        surface = _surface_from_yaml(doc, surf_candidates[0], gas, units)
    return Mechanism(gas=gas, surface=surface, description=str(doc.get("description", "")).splitlines()[0]
                     if doc.get("description") else "", source=source)
