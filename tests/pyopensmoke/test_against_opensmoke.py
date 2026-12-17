"""上流 OpenSMOKE++（C++）の値との一致を確かめる。

参照値 `data/opensmoke_reference.json` は `reference_cpp/make_reference.py` で、catalyticFoam 同梱の
OpenSMOKE++ を直接呼ぶ小さな C++ ドライバから作った（熱力学・輸送・気相/表面反応速度・反応熱）。
features の COV + MW は独立な衝突流束に置き換える。他は同じ式を同じ倍精度で計算しているので、許容差は丸め誤差程度（相対 1e-12）にしている。
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.constants import R_J_KMOL

from ._surface_reference import reference_progress_rates

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = json.loads((Path(__file__).parent / "data" / "opensmoke_reference.json").read_text())
RTOL = 1e-12


def rel_error(actual, expected) -> float:
    a = np.asarray(actual, dtype=float).ravel()
    b = np.asarray(expected, dtype=float).ravel()
    scale = np.abs(b) + np.max(np.abs(b)) * 1e-12 + 1e-300
    return float(np.max(np.abs(a - b) / scale))


@pytest.fixture(scope="module")
def mechanisms():
    folders = {v["folder"] for v in REFERENCE.values()}
    return {f: Mechanism.from_opensmoke(ROOT / f) for f in folders}


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_gas_thermo_transport_kinetics(name, mechanisms):
    ref = REFERENCE[name]
    gas = mechanisms[ref["folder"]].gas
    T = torch.tensor([ref["T"]], dtype=torch.float64)
    p = torch.tensor([ref["P"]], dtype=torch.float64)
    X = torch.tensor([ref["x"]], dtype=torch.float64)
    assert rel_error(gas.cp_molar_species(T), ref["cp_molar_species"]) < RTOL
    assert rel_error(gas.h_molar_species(T), ref["h_molar_species"]) < RTOL
    assert rel_error(gas.s_molar_species(T), ref["s_molar_species"]) < RTOL
    mw_mix = (X * gas.mw).sum(dim=1)
    assert rel_error(gas.cp_mass(T, X) * mw_mix, ref["cp_molar_mix"]) < RTOL
    assert rel_error(gas.h_mass(T, X) * mw_mix, ref["h_molar_mix"]) < RTOL
    assert rel_error(gas.viscosity(T, X), ref["viscosity"]) < RTOL
    assert rel_error(gas.conductivity(T, X), ref["conductivity"]) < RTOL
    assert rel_error(gas.mixture_diffusion(T, p, X), ref["mixture_diffusion"]) < RTOL
    assert rel_error(gas.thermal_diffusion_ratios(T, X), ref["thermal_diffusion_ratios"]) < RTOL
    c = X * p / (R_J_KMOL * T)
    R = gas.production_rates(T, p, c)
    if np.max(np.abs(ref["gas_production_rates"])) > 0:
        assert rel_error(R, ref["gas_production_rates"]) < RTOL
        assert rel_error(gas.heat_release(T, p, c), ref["gas_heat_release"]) < RTOL
    else:
        assert float(R.abs().max()) == 0.0


@pytest.mark.parametrize("name", sorted(k for k, v in REFERENCE.items() if v["z"]))
def test_surface_rates(name, mechanisms):
    ref = REFERENCE[name]
    surf = mechanisms[ref["folder"]].surface
    T = torch.tensor([ref["T"]], dtype=torch.float64)
    p = torch.tensor([ref["P"]], dtype=torch.float64)
    X = torch.tensor([ref["x"]], dtype=torch.float64)
    z = torch.tensor([ref["z"]], dtype=torch.float64)
    c = X * p / (R_J_KMOL * T)
    Gamma = surf.site_density[None]
    rates = reference_progress_rates(ref, surf)
    gas = ref["surface_gas_production_rates"]
    site = ref["surface_site_production_rates"]
    heat = ref["surface_heat_release"]
    if name.startswith("features_"):
        production = surf.kinetics.stoich.nu_net @ rates
        gas, site = production[:surf.n_gas], production[surf.n_gas:]
        heat = -(surf.thermo.h_over_RT(T).numpy() @ production) * R_J_KMOL * float(T[0])
    assert rel_error(surf.reaction_rates(T, p, c, z, Gamma), rates) < RTOL
    R_gas, R_site, R_phase = surf.production_rates(T, p, c, z, Gamma)
    assert rel_error(R_gas, gas) < RTOL
    assert rel_error(R_site, site) < RTOL
    assert np.allclose(R_phase.numpy(), ref["surface_phase_production_rates"], atol=0.0)
    assert rel_error(surf.heat_release(T, p, c, z, Gamma), heat) < RTOL


def test_batch_of_states_equals_single_evaluations(mechanisms):
    """バッチで計算しても 1 状態ずつと同じ結果になる（バッチ次元の取り違えがない）。"""
    refs = [v for v in REFERENCE.values() if v["folder"] == "tutorials/case/kinetic/kinetics"]
    surf = mechanisms["tutorials/case/kinetic/kinetics"].surface
    T = torch.tensor([r["T"] for r in refs], dtype=torch.float64)
    p = torch.tensor([r["P"] for r in refs], dtype=torch.float64)
    X = torch.tensor([r["x"] for r in refs], dtype=torch.float64)
    z = torch.tensor([r["z"] for r in refs], dtype=torch.float64)
    c = X * (p / (R_J_KMOL * T))[:, None]
    Gamma = surf.site_density[None].expand(len(refs), -1)
    r = surf.reaction_rates(T, p, c, z, Gamma)
    for i, ref in enumerate(refs):
        assert rel_error(r[i], ref["surface_net_reaction_rates"]) < RTOL


def _thermo_table(path: Path) -> dict:
    """Thermodynamics_Tables.out の 298 K / 1000 K 表（cp [cal/mol/K], H [kcal/mol], S [cal/mol/K]）。"""
    table = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^(\S+)\s+([\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+"
                     r"(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", line)
        if m:
            v = [float(m.group(i)) for i in range(2, 11)]
            table[m.group(1)] = {"cp298": v[1], "H298": v[2], "S298": v[4], "cp1000": v[5], "H1000": v[6],
                                 "S1000": v[8]}
    return table


@pytest.mark.parametrize("folder", ["tutorials/case/kinetic/kinetics", "tutorials/sphere/WGS_UBI/kinetics"])
def test_thermodynamics_tables(folder, mechanisms):
    """前処理器の出力表（小数 4 桁で丸め）と一致する。cal は OpenSMOKE++ の換算 4.18443 J。"""
    mech = mechanisms.get(folder) or Mechanism.from_opensmoke(ROOT / folder)
    table = _thermo_table(ROOT / folder / "Thermodynamics_Tables.out")
    gas = mech.gas
    assert set(table) == set(gas.species_names)
    J_PER_CAL = 4.18443
    for T, key in ((298.0, "298"), (1000.0, "1000")):
        Tt = torch.tensor([T], dtype=torch.float64)
        cp = gas.cp_molar_species(Tt)[0] / 1000.0 / J_PER_CAL
        h = gas.h_molar_species(Tt)[0] / 1000.0 / 1000.0 / J_PER_CAL
        s = gas.s_molar_species(Tt)[0] / 1000.0 / J_PER_CAL
        for i, name in enumerate(gas.species_names):
            assert abs(float(cp[i]) - table[name]["cp" + key]) <= 6e-5
            assert abs(float(h[i]) - table[name]["H" + key]) <= 6e-5
            assert abs(float(s[i]) - table[name]["S" + key]) <= 6e-5


def test_kinetics_summary_parameters():
    """case_homohet の総括反応（Kinetics_Summary.out：A=1e15 [mol,cm3,s], E=20000 cal/mol）。"""
    mech = Mechanism.from_opensmoke(ROOT / "tutorials/case_homohet/kinetic/kinetics")
    kin = mech.gas.kinetics
    # 反応次数 H2 1 + O2 1 = 2 → [kmol, m3, s] へは 1e15 × 1e-3
    assert abs(float(torch.exp(kin.lnA[0])) / 1.0e12 - 1.0) < 1e-12
    assert abs(float(kin.e_over_r[0]) * (8.3144621 / 4.18443) / 20000.0 - 1.0) < 1e-6  # E/R × R[cal/mol/K]
    order = kin.stoich.order_forward[:, 0]
    assert order[mech.gas.index("H2")] == 1.0 and order[mech.gas.index("O2")] == 1.0
    assert kin.stoich.nu_reactants[mech.gas.index("O2"), 0] == 0.5
