# 指定された担当名をファイル名に使う。
# ruff: noqa: N999
"""上流 run/SOFC_CO_H2 の混合燃料、電極反応の重ね合わせと水性ガスシフト。"""

import pytest
import torch

from pyopenfuelcell import FuelCell, sofc_co_h2_properties
from pyopenfuelcell.electrochemistry import water_gas_shift
from pyopenfuelcell.gas import F_CONST, R_GAS, GasMixture
from pyopenfuelcell.thermal import reconstruct


def _cell():
    return FuelCell.planar(cell_type="SOFC_CO_H2", dimension=2, cells_length=12)


def test_defaults_and_closure():
    s = _cell().solver()
    f = s.fluids["fuel"]
    assert s.current_density == 8000 and s.max_phi_step == 0.2
    assert s.T0 == 973.15
    assert f.species == ["H2", "H2O", "CO", "CO2"]
    assert f.X[0].tolist() == pytest.approx([0.4, 0.3, 0.2, 0.1])
    assert f.inlet_species == "totalFlux" and s.fluids["air"].inlet_species == "totalFlux"
    assert f.fsg_active and not f.dgm_active
    assert f.relax_Y["H2O"] == 0.9999 and f.relax_Y["CO"] == 1
    assert s.reactions["hydrogenOxidation"].j0 == 8e8
    assert s.reactions["carbonMonoxideOxidation"].j0 == 2e8
    assert float(f.u_in.norm()) == pytest.approx(0.56)
    assert float(s.fluids["air"].u_in.norm()) == pytest.approx(6)
    assert sofc_co_h2_properties().thermal["inlet_temperature"]["fuel"] == 873.15
    s.run(2)
    torch.testing.assert_close(f.Y.sum(1), torch.ones_like(f.T))
    assert s.report()["Y_CO2_out"] == pytest.approx(float(f.outlet_mean_mass_fractions()[3]))


def test_last_potential_and_thermal_mapping():
    """連成 1 回でも電位更新後に過電圧を再評価し、その電流で発熱を求める。"""
    s = _cell().solver(thermal=True, n_coupling=1, solve_flow=False)
    rx = s.reactions["carbonMonoxideOxidation"]
    s.run(1)
    cells, e, i = s._links[rx.name]
    eta0 = rx.relax * (-1.5 - rx.E)
    delta = s.electric["phiEA"].phi.internal[e] - s.electric["phiI"].phi.internal[i]
    torch.testing.assert_close(rx.eta, (1 - rx.relax) * eta0 + rx.relax * (delta - rx.E))
    f = s.fluids["fuel"]
    torch.testing.assert_close(f.T[cells], s.thermal.T.internal[f.region.sub.cell_map[cells]])
    assert s.report()["T_max"] > s.T0


def test_shift_forward_reverse_and_equilibrium():
    """純反応物では正反応だけ、生成物だけなら逆反応、反応商が Kp に等しければ反応なし。"""
    gas = GasMixture.from_names(["CO", "H2O", "CO2", "H2"])
    T = torch.tensor([973.15, 1100.0, 1100.0], dtype=torch.float64)
    nu = T.new_tensor([-1., -1., 1., 1.])
    dg = gas.gibbs(torch.full_like(T, 1e5), T) @ nu
    kc = torch.exp(-dg / (R_GAS * T))
    c = T.new_tensor([[4., 5., 0., 0.], [0., 0., 3., 6.], [1., 1., 1., 1.]])  # mol/m³
    c[2, 3] = kc[2]
    rho = c @ gas.W
    src, q = water_gas_shift(gas, T, c * gas.W / rho[:, None], rho)
    rates = 1e-6 * torch.exp(-100 / T) * T.new_tensor([20., -18. / kc[1], 0.])
    torch.testing.assert_close(src / gas.W, rates[:, None] * nu, rtol=1e-12, atol=1e-18)
    # 分子量の丸め（CO2 + H2 と CO + H2O の差は 0.00004 g/mol）。
    assert torch.all(src.sum(-1).abs() <= 1e-6 * src.abs().sum(-1) + 1e-20)
    assert float(q[0] / rates[0]) == pytest.approx(41160., rel=1e-3)
    assert float(q[1]) < 0 and abs(float(q[2])) < 1e-14


def test_shift_zone_and_heat():
    """電極の反応を止めたとき、指定ゾーンにだけ体積の生成と発熱がある。"""
    cell = _cell()
    cell.properties.reactions.clear()
    s = cell.solver(thermal=True)
    s.update_reactions()
    s.thermal.map_to_cell()
    f = s.fluids["fuel"]
    src, mass = s.species_sources("fuel")
    cells = torch.cat([f.mesh.cell_zones[z] for z in ("anode", "acl")])
    expected = torch.zeros_like(f.T)
    expected[cells] = 0.19955189144128727
    assert not mass.any()
    assert torch.equal(src[:, 0] > 0, expected > 0)
    torch.testing.assert_close(s.thermal.Q[f.region.sub.cell_map], expected)
    assert not s.thermal.dQdT.any()
    assert torch.count_nonzero(s.thermal.Q) == len(cells)


@pytest.fixture(scope="module")
def steady():
    # limitedLinear では振動が残る。保存則は化学種を風上にして収束させて調べる。
    s = _cell().solver(fluid_options={"Y_scheme": ("upwind",)})
    s.run(240)
    return s


def test_charge_and_species_balance(steady):
    s = steady
    r = s.report()
    h, co = r["I_hydrogenOxidation"], r["I_carbonMonoxideOxidation"]
    assert h > co > 0
    assert h + co == pytest.approx(r["I_cathode"], rel=1e-7)
    assert h + co == pytest.approx(r["collector_current"], rel=1e-7)
    for name, f in s.fluids.items():
        src, mass = s.species_sources(name)
        net = f.patch_mass_flow(f.inlet_patch) + f.patch_mass_flow(f.outlet_patch)
        assert net == pytest.approx(float(mass @ f.mesh.V), rel=1e-6)
        for bal in f.species_balance(src).values():
            assert abs(bal["imbalance"]) < 1e-6 * abs(bal["source"])
    f = s.fluids["fuel"]
    src, _ = s.species_sources("fuel")
    wgs = (f.wgs_source[:, 0] / f.gas.W[0]) @ f.mesh.V[f.wgs_cells]
    nh, nc = h / (2 * F_CONST) - wgs, co / (2 * F_CONST) + wgs
    rates = (src / f.gas.W).T @ f.mesh.V
    torch.testing.assert_close(rates, torch.stack([-nh, nh, -nc, nc]), rtol=1e-12, atol=1e-18)


def test_fuel_enters_only_by_convective_supply(steady):
    """totalFlux の入口（D31）：入る H2 + CO は対流の供給 ṁ Y_in だけで、供給 − 出口 = 反応の消費 I/2F。

    水性ガスシフトは H2 + CO のモル数を変えない。上流の固定値の入口では、入口の面からの拡散で供給より多く入る。"""
    s = steady
    f = s.fluids["fuel"]
    W = f.gas.W
    supply = -f.patch_mass_flow(f.inlet_patch) * (f.y_in[0] / W[0] + f.y_in[2] / W[2])
    out = f.patch_species_flow(f.outlet_patch)
    leaving = out[0] / W[0] + out[2] / W[2]
    for k in (0, 2):
        assert f.patch_species_diffusion(f.outlet_patch, k) == pytest.approx(0.0, abs=1e-15)
    consumed = s.report()["collector_current"] / (2 * F_CONST)
    assert float(supply - leaving) == pytest.approx(consumed, rel=1e-6)
    assert 0.3 < consumed / float(supply) < 0.5  # 2 次元は集電面積が半分なので利用率 約 0.4



@pytest.mark.parametrize("region", ["phiEA", "phiI"])
def test_current_response(steady, region):
    er = steady.electric[region]
    before = er.phi.internal.clone()
    currents = steady.reaction_current_density(region)
    assert currents["hydrogenOxidation"].abs().max() > 0
    assert currents["carbonMonoxideOxidation"].abs().max() > 0
    torch.testing.assert_close(sum(currents.values()), reconstruct(er.mesh, er.last_flux))
    assert torch.equal(before, er.phi.internal)


def test_heat_balance():
    """等温・一様組成で 2 反応のエンタルピー消費から電力を引き、シフトの発熱を足す。"""
    s = _cell().solver(thermal=True, solve_flow=False)
    th, s.thermal = s.thermal, None
    s.run(60)
    th.map_to_cell()
    r = s.report()
    gas = GasMixture.from_names(["H2", "H2O", "CO", "CO2", "O2"])
    h = gas.h_over_RT(torch.tensor([s.T0], dtype=torch.float64))[0] * R_GAS * s.T0
    q = -r["voltage"] * r["collector_current"]
    for i, key in ((0, "I_hydrogenOxidation"), (2, "I_carbonMonoxideOxidation")):
        q -= r[key] * float(h[i + 1] - h[i] - 0.5 * h[4]) / (2 * F_CONST)
    f = s.fluids["fuel"]
    q += float(f.wgs_heat @ f.mesh.V[f.wgs_cells])
    assert float(th.Q @ s.cell.mesh.V) == pytest.approx(q, rel=2e-3)
