"""境界の元素・エネルギーの収支と在庫（pycatalyticfoam.balance）。"""

import pytest
import torch

from ._cases import INLET_Y, plug_flow


def test_uniform_flow_balances_exactly_and_inventory_matches(tmp_path):
    """一様な栓流（反応前）は入口と出口の流量が等しく、在庫は Σ ρ V Y / MW と一致する。"""
    s = plug_flow(tmp_path, "uniform")
    r = s.result()
    eb = r.element_balance()
    for el in ("H", "O", "N"):
        assert eb[el]["in"] > 0
        assert abs(eb[el]["relative"]) < 1e-12
    assert eb["N"]["in"] == pytest.approx(-r.molar_flow("N2", ["inlet"]) * 2, rel=1e-12)
    inv = r.inventory()
    rho_v = float((s.rho.cells * s.mesh.V).sum())
    assert inv["mass"] == pytest.approx(rho_v, rel=1e-12)
    assert inv["N"] == pytest.approx(inv["mass"] * INLET_Y["N2"] * 2 / 28.0134, rel=1e-4)
    with pytest.raises(ValueError, match="energy equation is off"):
        r.energy_balance()


def test_steady_solution_closes_the_element_and_energy_balances(tmp_path):
    """気相反応＋表面反応＋エネルギー式の定常解（化学種の残差 2e-7）。

    元素は解法の許容誤差まで閉じる（実測 2e-7）。入口の拡散流束を除くと H で 0.8 % ずれる（入口のすぐ下流で
    H2 が減るので、入口から拡散でも入る）。エネルギーは温度で書いた式が保存形でないので離散化の誤差だけ残る
    （実測：反応熱の 0.15 %、出口温度で 0.24 K）。
    """
    s = plug_flow(tmp_path, "hom", upwind=True, homogeneous=True, energy=True)
    logs = s.solve_steady(pseudo_dt=10.0, max_iterations=120, tol=2e-7, surface_tol=1e-6,
                          limiter_strategy="freeze", gas_jacobian="mass_action")
    assert logs[-1].residual < 2e-7
    r = s.result()
    eb = r.element_balance()
    for el in ("H", "O", "N"):
        assert abs(eb[el]["relative"]) < 1e-5
    assert abs(r.element_balance(diffusion=False)["H"]["relative"]) > 1e-3
    en = r.energy_balance()
    dt_adiabatic = en["heat_release"] / en["inflow_heat_capacity"]  # 反応熱 / (ṁ c_p)
    assert 150.0 < dt_adiabatic < 175.0  # 入口 573 K、O2 を使い切って約 +162 K
    assert abs(en["relative"]) < 5e-3
    assert abs(en["imbalance_K"]) < 1.0
    walls = [n for n in en["patches"] if "Wall" in n]
    assert all(en["patches"][n] == 0.0 for n in walls)  # 触媒壁・不活性壁は勾配 0 で φ = 0
    assert torch.isfinite(torch.tensor(list(en["patches"].values()))).all()


def test_conservative_enthalpy_steady(tmp_path):
    """発熱を伴う H₂/Rh の栓流で独立に境界流束を積算する。"""
    s = plug_flow(tmp_path, "enthalpy", energy=True)
    s.consistent_diffusion = True
    s.solve_steady(conservative_enthalpy=True)
    assert s.result().converged
    assert abs(s.result().energy_balance()["relative"]) < 1e-5


def test_conservative_enthalpy_requires_consistent_fluxes(tmp_path):
    s = plug_flow(tmp_path, "unsupported", energy=True)
    with pytest.raises(ValueError, match="consistent_diffusion"):
        s.solve_steady(conservative_enthalpy=True)
    s.consistent_diffusion = True
    with pytest.raises(ValueError, match="balanced"):
        s.solve_steady(conservative_enthalpy=True, limiter_strategy="freeze")
    with pytest.raises(TypeError, match="bool"):
        s.solve_steady(conservative_enthalpy="no")
