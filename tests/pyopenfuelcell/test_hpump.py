"""水素ポンプの半反応、膜内の水輸送、保存則（小さい 2 次元格子）。"""

import math

import pytest
import torch

from pyopenfuelcell import FuelCell, hydrogen_pump_properties
from pyopenfuelcell.hpump import diffusivity, lambda_sigma


def _cell(**kw):
    return FuelCell.planar(cell_type="hydrogenPump", dimension=2, cells_length=6, **kw)


def test_pump_inputs():
    s = _cell().solver()
    assert s.current_density == -8000 and s.T0 == 343.15 and s.n_coupling == 12
    fuel, air = s.fluids["fuel"], s.fluids["air"]
    assert fuel.species == ["H2", "H2O"]
    assert air.species == ["H2", "H2O", "N2"]
    assert fuel.Y[0].tolist() == pytest.approx([0.1, 0.9])
    assert air.Y[0].tolist() == pytest.approx([0.2, 0.5, 0.3])
    assert float(fuel.u_in.norm()) == 0 and float(air.u_in.norm()) == pytest.approx(1)
    assert fuel.Ya[0].patch_field("fuelInlet").type_name == "zeroGradient"
    assert air.Ya[0].patch_field("airOutlet").type_name == "zeroGradient"
    assert air.inlet_species == "fixedValue"
    assert s.reactions["cathode"].alpha == 0.7
    assert s.reactions["anode"].n_e == -2 and s.reactions["cathode"].n_e == 2
    assert s.dissolved.nd == 0.12 and s.dissolved.rho_on_ew == 1964
    ion = s.electric["phiI"]
    membrane = ion.sigma[ion.mesh.cell_zones["electrolyte"]]
    sigma = (0.514 * 1.5 - 0.326) * math.exp(1268 * (1 / 303 - 1 / s.T0))
    torch.testing.assert_close(membrane, torch.full_like(membrane, sigma))
    for zone in ("acl", "ccl"):
        assert float(ion.sigma[ion.mesh.cell_zones[zone]].mean()) == pytest.approx(sigma * 0.21 ** 1.5)


def test_lambda_coefficients():
    """λ = 1 と 3 を含め、温度係数が 1 になる温度で各分岐を調べる。"""
    w = torch.tensor([0.5, 1, 3, 4], dtype=torch.float64)
    t = torch.full_like(w, 303)
    assert lambda_sigma(w, t).tolist() == pytest.approx([0.09395, 0.188, 1.216, 1.730])
    d = diffusivity(w, t) / math.exp(-2436 / 303)
    assert d[:3].tolist() == pytest.approx([3.1e-7 * x * math.expm1(0.28 * x) for x in (0.5, 1, 3)], abs=1e-18)
    assert float(d[3]) == pytest.approx(4.17e-8 * 4 * (161 * math.exp(-4) + 1), abs=1e-18)


@pytest.mark.parametrize("thermal", [False, True])
def test_drag_and_variable_conductivity(thermal):
    """直接法と PCG で非対角係数も更新する。流束の遅延評価と物性の再利用の有無も変える。"""
    s = _cell().solver(thermal=thermal, linear_solver="pcg")
    other = _cell().solver(thermal=thermal, linear_solver="direct", lazy_electric_flux=False,
                           reuse_fluid_properties=False)
    for solver in (s, other):
        solver.run(3)
        w = solver.dissolved.water.internal
        zones = solver.electric["phiI"].mesh.cell_zones
        assert w[zones["ccl"]].mean() < 1.5 < w[zones["acl"]].mean()
        assert solver.history[-1]["lambda_min"] > 0
        assert solver.history[-1]["Y_H2_fuel_out"] > 0.1
        assert solver.history[-1]["Y_H2_air_out"] < 0.2
    torch.testing.assert_close(s.dissolved.water.internal, other.dissolved.water.internal, rtol=2e-6, atol=1e-9)
    assert s.report()["voltage"] == pytest.approx(other.report()["voltage"], rel=2e-6)


@pytest.fixture(scope="module")
def steady():
    """電気浸透なしなら λ 一様が厳密解。閉じた側の定常組成は純水素。風上差分で収束させる。"""
    p = hydrogen_pump_properties()
    p.dissolved_water["nd"] = 0
    p.initial_fluid["fuel"]["mass_fractions"] = {"H2": 1.0}
    s = _cell(properties=p).solver(thermal=True, fluid_options={"Y_scheme": ("upwind",)})
    th = s.thermal
    s.thermal = None  # 等温で電気仕事と比較する
    s.run(150)
    th.map_to_cell()
    return s, th


def test_water_and_charge(steady):
    s, _ = steady
    assert torch.all(s.dissolved.water.internal == 1.5)
    r = s.report()
    assert r["collector_current"] == pytest.approx(-0.32, rel=1e-7)
    for side in ("anode", "cathode"):
        assert r[f"I_{side}"] == pytest.approx(0.32, rel=1e-7)


def test_transfer_and_mass_balance(steady):
    """air から fuel に I/(2F) mol/s 移動する。水と窒素の化学種源は 0。"""
    s, _ = steady
    for name, sign in (("air", -1), ("fuel", 1)):
        fl = s.fluids[name]
        source, mdot = s.species_sources(name)
        assert torch.all(source[:, 1:] == 0)
        flow = float(mdot @ fl.mesh.V)
        expected = sign * 0.32 * float(fl.gas.W[0]) / (2 * fl.gas.F)
        assert flow == pytest.approx(expected, rel=1e-7, abs=1e-16)
        net = fl.patch_mass_flow(fl.inlet_patch) + fl.patch_mass_flow(fl.outlet_patch)
        assert abs(net - flow) < 3e-6 * abs(flow)
        for b in fl.species_balance(source).values():
            assert abs(b["imbalance"]) < 3e-6 * abs(flow)


def test_pump_heat(steady):
    """等温の水素移動では反応エンタルピーが相殺し、電気入力がすべて熱になる。"""
    s, th = steady
    r = s.report()
    power = -r["collector_current"] * r["voltage"]
    assert float(th.Q @ s.cell.mesh.V) == pytest.approx(power, rel=1e-6)
    th.joule_heat = "upstream"
    th.map_to_cell()
    # セル内の平均電流の二乗では、触媒層で発熱を過小評価する。
    assert 0.77 < float(th.Q @ s.cell.mesh.V) / power < 0.79


def test_water_flux_and_reference_balance():
    """λ の式を全セルで足すと境界の電気浸透と全セルの参照項だけが残る。"""
    from pyopenfuelcell.thermal import reconstruct

    s = _cell().solver(n_coupling=1, solve_flow=False)
    dw = s.dissolved
    old = dw.water.internal.clone()
    s.coupling_step()
    ion = s.electric["phiI"]
    m = ion.mesh
    n = m.n_internal_faces
    i = reconstruct(m, ion.last_flux)
    drag = dw.nd / s.fluids["fuel"].gas.F
    # 初回は λ、温度、Dwm が一様。内部面の対角は拡散と風上側の移流の和。
    wt = m.weights[:n, None]
    face = wt * i[m.own_int] + (1 - wt) * i[m.neighbour]
    flux = drag * (face * m.Sf[:n]).sum(-1)
    diff = dw.rho_on_ew * dw.D[0] * m.magSf[:n] * m.nonorth_delta_coeffs[:n]
    change = dw.water.internal - old
    ref = (diff + flux.clamp_min(0)) @ change[m.own_int] + (diff - flux.clamp_max(0)) @ change[m.neighbour]
    ids = m.fv_boundary_faces
    cells = m.owner[ids]
    outward = drag * (i[cells] * m.Sf[ids]).sum(-1) @ dw.water.internal[cells]
    assert abs(float(outward)) > 1e-12
    assert float(ref + outward) == pytest.approx(0, abs=1e-15)
