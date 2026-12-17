"""反応機構の簡単な整合性検査（`Mechanism.validate()` の中身）。

調べること：
- 気相反応・表面反応の元素収支（Σ ν_k a_k,e = 0）
- 表面反応のサイト収支（サイト相ごとの Σ σ_k ν_k が ConservationOfSites の Δσ と一致するか）
- 熱力学データの欠落（NASA 係数がすべて 0 の気相種）と温度範囲の並び（T_low < T_mid < T_high）
- 単位の目安（分子量 > 0、サイト密度が 1e-10〜1e-6 kmol/m² の範囲）
"""

from __future__ import annotations

import numpy as np

BALANCE_TOL = 1e-6


def _element_balance(names, composition, nu_net, label, element_names):
    issues = []
    balance = composition.T @ nu_net  # (n_elements, n_r)
    for j in np.nonzero(np.abs(balance).max(axis=0) > BALANCE_TOL)[0]:
        bad = {element_names[e]: round(float(balance[e, j]), 6) for e in np.nonzero(np.abs(balance[:, j]) > BALANCE_TOL)[0]}
        issues.append(f"{label} 反応 {j + 1}: 元素収支が合わない {bad}")
    return issues


def validate_mechanism(mech) -> list:
    issues = []
    gas = mech.gas
    mw = gas.mw.detach().cpu().numpy()
    if np.any(mw <= 0):
        issues.append("分子量が 0 以下の化学種がある")
    nasa = gas.thermo
    for i, name in enumerate(gas.species_names):
        coeffs = np.concatenate([nasa.a_high[i].cpu().numpy(), nasa.a_low[i].cpu().numpy()])
        if np.all(coeffs == 0.0):
            issues.append(f"気相種 {name}: 熱力学データ（NASA 係数）がない")
        t_low, t_mid, t_high = (float(nasa.t_low[i]), float(nasa.t_mid[i]), float(nasa.t_high[i]))
        if not (t_low < t_mid <= t_high):
            issues.append(f"気相種 {name}: NASA の温度範囲が不正 ({t_low}, {t_mid}, {t_high})")
    if gas.kinetics is not None and gas.kinetics.n_reactions > 0:
        issues += _element_balance(gas.species_names, gas.composition, gas.kinetics.stoich.nu_net, "気相",
                                   gas.element_names)

    surf = mech.surface
    if surf is not None:
        names = surf.gas_species_names + surf.site_species_names
        st = surf.kinetics.stoich
        issues += _element_balance(names, surf.composition, st.nu_net, "表面", surf.element_names)
        if surf.kinetics.ubiqep is not None:
            # 気相の参照反応が不釣り合いなら、元素の基準エンタルピーに障壁が依存してしまう。
            diss = surf.kinetics.ubiqep.dissociation_matrix.cpu().numpy()
            issues += _element_balance(names, surf.composition, diss.T, "UBI-QEP 気相参照", surf.element_names)
        density = surf.site_density.cpu().numpy()
        for p, (name, d) in enumerate(zip(surf.phase_names, density)):
            if not (1e-10 <= d <= 1e-6):
                issues.append(f"サイト相 {name}: サイト密度 {d:.3e} kmol/m² が通常の範囲（1e-10〜1e-6）外")
        ng = surf.n_gas
        occ = surf.occupancies.cpu().numpy()
        phase = surf.site_phase.cpu().numpy()
        declared = surf.kinetics.raw.get("declared_site_change", surf.kinetics.site_change.cpu().numpy())
        for p in range(surf.n_phases):
            in_phase = phase == p
            change = (occ[in_phase, None] * st.nu_net[ng:ng + surf.n_site][in_phase]).sum(axis=0)
            for j in np.nonzero(np.abs(change - declared[p]) > BALANCE_TOL)[0]:
                issues.append(f"表面反応 {j + 1}: サイト相 {surf.phase_names[p]} のサイト数が保存されない"
                              f"（Δσ = {change[j]:g}、宣言 {declared[p, j]:g}）")
    return issues
