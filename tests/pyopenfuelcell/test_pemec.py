"""低温 PEM 水電解。気相の消失と発生、物質・電荷・熱の収支を小さな断面で検証する。"""

import pytest
import torch

from pyopenfuelcell import Electrolyzer, pemec_properties
from pyopenfuelcell.dissolved_water import saturation_pressure
from pyopenfuelcell.pem import liquid_enthalpy
from pyopenfuelcell.two_phase import CP, K


def _solver(**kw):
    return Electrolyzer.planar(cell_type="PEMEC", dimension=2, cells_length=8).solver(**kw)


def _correct(s):
    for fl in s.fluids.values():
        fl.correct()
    s.update_reactions()


def test_defaults_and_initial_current():
    s = _solver()
    p = pemec_properties()
    a = s.fluids["air"]
    assert s.cell.spec.cells_electrolyte == 5 and s.cell.spec.electrolyte_thickness == 30e-6
    assert s.T0 == 313.15 and s.current_density == -8000 and s.n_coupling == 12
    assert p.inlets["air"]["velocity"] == 0.01 and s.fluids["fuel"].u_in.norm() == 0
    assert torch.all(a.alpha == 0) and torch.all(s.membrane.hydration == 20)
    assert s.membrane.feedback == 1e-4 and not s.membrane.anode_sorption
    assert a.species[a.inert] == "O2" and a.Y[0].tolist() == pytest.approx([0.04234, 0.95766])
    for u in (a.U, a.water_velocity):
        assert torch.all(u.patch_field("airInlet").value[:, 0] == 0.01)
    assert torch.all(a.gas_fraction.patch_field("airInlet").value == 0)
    _correct(s)
    # 72e4415 の初回、流れを解く前。断面の電極面積はリブ付き 3 次元の半分。
    assert float(s.reactions["cathode"].E.mean()) == pytest.approx(1.42499813511, abs=1e-10)
    assert float(s.reactions["anode"].E.mean()) == pytest.approx(0.212971431239, abs=1e-10)
    assert s.reaction_currents()["anode"] == pytest.approx(10.5235786179 / 2, rel=1e-9)
    assert s.reaction_currents()["cathode"] == pytest.approx(-1.97223977725e-5 / 2, rel=1e-9)


@pytest.mark.parametrize("both", [False, True])
def test_electrolysis_sources_and_water(both):
    s = _solver(anode_sorption=both)
    _correct(s)
    # 同じ正の反応電流を両極に与え、酸素・水素の発生と液水の消費を独立に数える。
    for rx in s.reactions.values():
        rx.j.fill_(4e8)
    s.membrane.update_liquid_source(s)
    currents = s.reaction_currents()
    assert currents["anode"] == pytest.approx(currents["cathode"])
    total = 0.
    for name, sp, n, electrode in (("air", "O2", 4, "cathode"), ("fuel", "H2", 2, "anode")):
        fl = s.fluids[name]
        gas = fl.gas
        S, mdot = s.species_sources(name)
        torch.testing.assert_close(mdot, S.sum(-1))
        k, w = gas.index(sp), gas.index("H2O")
        mol = S[:, k] @ fl.mesh.V / gas.W[k]
        assert float(mol) == pytest.approx(currents[electrode] / (n * gas.F), rel=1e-12)
        _, _, ids = s._links[electrode]
        sorbed = s.membrane.source[ids] @ s.membrane.mesh.V[ids]
        vapour = S[:, w] @ fl.mesh.V / gas.W[w]
        total += float(mdot @ fl.mesh.V + sorbed * gas.W[w])
        if name == "air":
            assert vapour == 0
            liquid = fl.liquid_source @ fl.mesh.V / gas.W[w]
            assert float(liquid + sorbed) == pytest.approx(-2 * float(mol), rel=1e-12)
            total += float(liquid * gas.W[w])
            consumption = float(2 * mol * gas.W[w])
        else:
            assert bool(sorbed != 0) == both
            assert float(vapour + sorbed) == pytest.approx(0., abs=1e-17)
    # 上流の分子量表は H2 + O2/2 と H2O に 0.00004 g/mol の丸め差がある。
    assert abs(total) < 3e-6 * consumption


@pytest.mark.parametrize("thermal", [False, True])
def test_water_feed_and_gas_nucleation(thermal):
    s = _solver(thermal=thermal)
    a = s.fluids["air"]
    y = a.Y.clone()
    s.run(2)
    assert torch.all(a.alpha == 0)
    torch.testing.assert_close(a.Y, y)
    assert s.species_sources("air")[1].max() > 0
    s.run(4)
    assert a.alpha.min() == 0 and 0 < float(a.alpha.max()) < 1
    assert torch.all(a.Y >= 0)
    torch.testing.assert_close(a.Y.sum(1), torch.ones_like(a.alpha))
    assert a.T.max() > a.T.min()
    wall = a.water_temperature.patch_field("air_to_electrolyte")
    torch.testing.assert_close(wall.value, a.T[wall.patch.face_cells])
    assert s.history[-1]["current_density"] == pytest.approx(-8000., rel=1e-8)
    assert s.history[-1]["Y_O2_out"] + s.history[-1]["Y_H2O_out"] == pytest.approx(1.)
    # 圧力補正時の体積収支には圧縮による変化も含める。液相だけを供給する。
    pin = a.mesh.patch("airInlet")
    assert a.phi[pin.slice].abs().sum() == 0
    assert float(a.liquid_mass_flux[pin.slice].sum()) == pytest.approx(-10 * float(a.mesh.magSf[pin.slice].sum()))
    net = a.mixture_flux[a.mesh.n_internal_faces:].sum()
    assert float(net) == pytest.approx(float((a.gas_div + a.water_div) @ a.mesh.V), abs=1e-13)
    if thermal:
        th = s.thermal
        ids = a.region.sub.cell_map
        torch.testing.assert_close(a.liquid_T, th.T.internal[ids])
        assert not torch.equal(a.liquid_T, a.T)
        assert torch.allclose(th.rhoCpPhi[th.mesh.patch("airInlet").slice].sum(), CP * a.liquid_mass_flux[pin.slice].sum())
        channel = a.mesh.cell_zones["cchannel"]
        torch.testing.assert_close(th.k[ids[channel]], K * (1 - a.alpha[channel]))


def test_vapour_transport_without_through_flow():
    """気体の流出入を止め、蒸発分が残留相の局所時間項に入ることを確認する。"""
    s = _solver()
    a = s.fluids["air"]
    a.alpha.fill_(0.1)
    a.gas_fraction.correct_boundary_conditions()
    a.Ya[0].internal.fill_(0.02)
    a.Ya[0].correct_boundary_conditions()
    a.correct()
    a.rdt.fill_(1000.)
    a.phi.zero_()
    before = a.Y[:, 0].clone()
    a._species(torch.zeros_like(a.Y))
    a._close()
    assert a.patch_species_diffusion("airInlet", 0) == 0.
    assert torch.all(a.Y[:, 0] > before)
    storage = 1e-6 * a.rho * a.rdt * (a.Y[:, 0] - before)
    assert float(a.evaporation @ a.mesh.V) == pytest.approx(float(storage @ a.mesh.V), rel=1e-6)


def test_vtk(tmp_path):
    s = _solver(thermal=True)
    s.run(3)
    s.write_vtk(tmp_path)
    air = (tmp_path / "air.vtu").read_bytes()
    for key in (b"alpha_water", b"T_air", b"T_water", b"U_water", b"Y_O2"):
        assert key in air


def test_charge_and_reaction_heat():
    # 温度・組成を固定し、電力 = 水分解の反応エンタルピー + 発熱を検証する。
    s = _solver(solve_flow=False, thermal=True, thermal_options={"reaction_entropy": "partial", "joule_heat": "faces"})
    th, s.thermal = s.thermal, None
    r = s.run(70)[-1]
    th.map_to_cell()
    assert r["I_anode"] == pytest.approx(-r["collector_current"], rel=2e-7)
    assert r["I_cathode"] == pytest.approx(-r["collector_current"], rel=2e-7)
    air, fuel = s.fluids["air"].gas, s.fluids["fuel"].gas
    t = torch.tensor([s.T0], dtype=torch.float64)
    h2 = fuel.h_over_RT(t)[0, fuel.index("H2")] * fuel.R * s.T0
    o2 = air.h_over_RT(t)[0, air.index("O2")] * air.R * s.T0
    dh = h2 + 0.5 * o2 - liquid_enthalpy(s.T0) * air.W[air.index("H2O")]
    expected = r["I_anode"] * (r["voltage"] - float(dh) / (2 * air.F))
    assert float(th.Q @ s.cell.mesh.V) == pytest.approx(expected, rel=1e-6)


def test_interface_heat_and_latent_heat():
    s = _solver(thermal=True)
    a = s.fluids["air"]
    a.alpha.fill_(0.1)
    a.Ya[0].internal[::2] = 0.08
    a.Ya[0].internal[1::2] = 0.02
    a.correct()
    t = a.interface_T
    vapour = a.gas.h_over_RT(t)[:, 0] * a.gas.R * t / a.gas.W[0]
    evap = a.transfer * (a.ratio * saturation_pressure(t) - a.Y[:, 0])
    assert torch.all(evap[::2] < 0) and torch.all(evap[1::2] > 0)
    sensible = a.hg * (a.T - t) + a.hw * (a.liquid_T - t)
    torch.testing.assert_close(sensible, evap * (vapour - liquid_enthalpy(t)), rtol=1e-7, atol=1e-5)
    assert s.interface_heat
    s.thermal.map_to_cell()
    ids = a.region.sub.cell_map
    torch.testing.assert_close(s.thermal.Q[ids], a.hw * (t - a.liquid_T))
    s.interface_heat = False
    s.thermal.map_to_cell()
    assert torch.all(s.thermal.Q[ids] == 0)


def test_ordered_smoothing_at_processor_face():
    """2 つの面から届く値の差が 1 % 以内なら、内部面で先に受け取った値を維持する。"""
    from types import SimpleNamespace

    import numpy as np

    from pyopenfuelcell.pemec import _OrderedSmooth

    # 0 ─ 2 ─ 1 ─ 3。2 と 1 の間が分割面。3 も内部面から更新される。
    ref = SimpleNamespace(n_internal_faces=3, owner_np=np.array([0, 1, 1]), neighbour_np=np.array([2, 2, 3]))
    order = np.array([3, 0, 1, 2])
    smooth = _OrderedSmooth(ref, order, np.array([0, 1, 0, 1]))
    raw = torch.tensor([120.8, 100., 100., 120.], dtype=torch.float64)
    expected = raw.clone()
    expected[1] = 120. / 1.05
    expected[2] = 120.8 / 1.05
    torch.testing.assert_close(smooth(raw), expected)
    # 分割面の情報がしきい値を超えると隣のランクからも伝わる。
    raw[0] = 125.
    expected[0] = 125.
    expected[1:3] = 125. / 1.05
    torch.testing.assert_close(smooth(raw), expected)


def test_liquid_flux_precedes_complement_update():
    """気相の流出から逆流に転じた面でも、液相流束を作る時点の液相分率は前の値。"""
    a = _solver().fluids["air"]
    out = a.mesh.patch(a.outlet_patch)
    a.alpha.fill_(0.2)
    a.gas_fraction.correct_boundary_conditions()
    a.gas_flux[out.slice] = -a.water_flux[out.slice]
    a._time_scale()
    a._transport_alpha()
    assert torch.all(a.gas_fraction.patch_field(a.outlet_patch).value == 0.)
    assert torch.all(a.phi[out.slice] == 0.)
    torch.testing.assert_close(a.liquid_mass_flux[out.slice], 800 * a.water_flux[out.slice], rtol=1e-12, atol=0.)


def test_gas_outlet_temperature_precedes_energy_and_pressure():
    """上流 mixedEnergy は e の求解前に T.air の流出値と逆流値を決める。"""
    s = _solver(thermal=True)
    a = s.fluids["air"]
    out = a.mesh.patch(a.outlet_patch)
    a.T.fill_(315.)
    a.gas_flux[out.slice][::2] *= -1
    a.correct()
    a._energy(a.alpha.clone())
    start = out.start - a.mesh.n_internal_faces
    tb = a.T_b[start:start + out.size].clone()
    assert torch.all(tb[::2] == s.T0)
    assert torch.all(tb[1::2] == 315.)
    assert not torch.equal(tb, a.T[out.face_cells])
    s.thermal.map_to_fluids()
    torch.testing.assert_close(a.T_b[start:start + out.size], tb)
