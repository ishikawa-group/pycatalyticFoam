"""低温 PEMFC。膜と両相の受け渡し、電荷、熱、相分率の保存を小さい断面で検証する。"""

import pytest
import torch

from pyopenfoam import fvc
from pyopenfuelcell import FuelCell, pemfc_properties
from pyopenfuelcell.dissolved_water import conductivity, diffusivity, equilibrium_lambda, saturation_pressure
from pyopenfuelcell.pem import liquid_enthalpy
from pyopenfuelcell.thermal import reconstruct
from pyopenfuelcell.two_phase import CP


def _solver(**kw):
    return FuelCell.planar(cell_type="PEMFC", dimension=2, cells_length=8).solver(**kw)


def _correct(s):
    for fl in s.fluids.values():
        fl.correct()
    s.update_reactions()


def test_defaults_and_initial_nernst():
    s = _solver()
    p = pemfc_properties()
    assert s.cell.spec.cells_electrolyte == 10
    assert s.T0 == 353.15 and s.current_density == 8000 and s.n_coupling == 12
    assert p.inlets["air"]["velocity"] == 0.8 and p.inlets["fuel"]["velocity"] == 0.25
    air = s.fluids["air"]
    assert air.Y[0].tolist() == pytest.approx([0.158/0.998, 0.31/0.998, 0.53/0.998])
    assert air.y_in.tolist() == pytest.approx([0.158, 0.31, 0.532])
    assert torch.all(air.alpha == 1) and torch.all(s.membrane.hydration == 1)
    _correct(s)
    # 上流 72e4415・最初の流れを解く前。2 次元は電極面積が 3 次元の半分。
    assert s.reactions["cathode"].E.mean() == pytest.approx(1.40404258808, abs=1e-10)
    assert s.reactions["anode"].E.mean() == pytest.approx(0.243748030769, abs=1e-10)
    assert s.reaction_currents()["cathode"] == pytest.approx(60.733383048 / 2, rel=1e-9)
    assert s.reaction_currents()["anode"] == pytest.approx(-18.0771335915 / 2, rel=1e-9)


def test_dissolved_water_uniform_solution():
    s = _solver()
    d = s.membrane
    w = torch.tensor([0., 0.5, 1., 2., 3., 3.01], dtype=torch.float64)
    assert equilibrium_lambda(w).tolist() == pytest.approx([0.043, 3.4855, 14.003, 15.4, 16.8, 15.8])
    assert conductivity(w, 303.).tolist()[:3] == pytest.approx([0., 0.09395, 0.188])
    assert float(saturation_pressure(w + 273.15)[0]) == pytest.approx(611.21)
    assert (diffusivity(w[1:], d.T[0]) > 0).all()
    # 無電流・収着なし・全周ゼロ勾配に対応する一様な含水率は拡散で変化しない。
    d.water.internal.fill_(5.)
    d.solve(torch.zeros_like(d.mesh.magSf), d.T, s.fluids["air"].gas.F)
    torch.testing.assert_close(d.hydration, torch.full_like(d.hydration, 5.), rtol=1e-11, atol=0)


@pytest.mark.parametrize("both", [False, True])
def test_water_and_reactant_balance(both):
    s = _solver(anode_sorption=both)
    _correct(s)
    currents = s.reaction_currents()
    for name, reactant, n, electrode in (("air", "O2", 4, "cathode"), ("fuel", "H2", 2, "anode")):
        fl = s.fluids[name]
        gas = fl.gas
        S, mdot = s.species_sources(name)
        torch.testing.assert_close(mdot, S.sum(-1))
        k = gas.index(reactant)
        mol = S[:, k] @ fl.mesh.V / gas.W[k]
        assert float(mol) == pytest.approx(-currents[electrode] / (n * gas.F), rel=1e-12)
        _, _, ids = s._links[electrode]
        sorbed = s.membrane.source[ids] @ s.membrane.mesh.V[ids]
        k = gas.index("H2O")
        water = S[:, k] @ fl.mesh.V / gas.W[k]
        if name == "air":
            assert water == 0 and sorbed > 0
            liquid = fl.liquid_source @ fl.mesh.V / gas.W[k]
            assert float(liquid + sorbed) == pytest.approx(currents[electrode] / (2 * gas.F), rel=1e-12)
        else:
            assert bool(sorbed > 0) == both
            assert float(water + sorbed) == pytest.approx(0., abs=1e-17)


def test_interface_heat_balance():
    """相間の顕熱の和と潜熱が釣り合い、乾いた空気へ蒸発、過飽和の空気から凝縮する。"""
    air = _solver().fluids["air"]
    air.alpha.fill_(0.99)
    air.Ya[1].internal[::2] = 0.4
    air.correct()
    t = air.interface_T
    k = air.gas.index("H2O")
    steam_h = air.gas.h_over_RT(t)[:, k] * air.gas.R * t / air.gas.W[k]
    evaporation = air.transfer * (air.ratio * saturation_pressure(t) - air.Y[:, k])
    assert torch.all(evaporation[::2] < 0) and torch.all(evaporation[1::2] > 0)
    sensible = air.hg * (air.T - t) + air.hw * (air.liquid_T - t)
    torch.testing.assert_close(sensible, evaporation * (steam_h - liquid_enthalpy(t)), rtol=1e-7, atol=1e-5)


def test_local_time_scale():
    """流れと相対流束の総和を別々に制限し、平滑化では 1 % の許容幅を使う。"""
    air = _solver().fluids["air"]
    m = air.mesh
    c = m.V.argmin()
    i, j = torch.where((m.own_int == c) | (m.neighbour == c))[0][:2]
    air.gas_flux.zero_()
    air.water_flux.zero_()
    unit = 10 * m.V[c]
    air.gas_flux[i] = air.water_flux[i] = 4 * unit
    air.gas_flux[j], air.water_flux[j] = 2 * unit, -2 * unit
    air._time_scale()
    # 流れは 4 + 2、相対流束は 0 + 4。面ごとに大きい方を取ると 8 になる。
    assert float(air.rdt[c]) == pytest.approx(6)
    air.gas_flux.zero_()
    air.water_flux.zero_()
    air.rdt.fill_(1)
    face = m.patch(air.inlet_patch).start
    air.gas_flux[face] = 1.057 * 10 * m.V[m.owner[face]]
    air._time_scale()
    assert (air.rdt > 1).sum() == 1
    air.gas_flux[face] = 1.07 * 10 * m.V[m.owner[face]]
    air._time_scale()
    assert (air.rdt > 1).sum() > 1


def test_reverse_flow_tangential_velocity():
    """各相の流束の符号で切り替え、逆流時も法線成分は拘束しない。"""
    air = _solver().fluids["air"]
    for field in (air.U, air.water_velocity):
        patch = field.patch_field(air.outlet_patch)
        field.internal[:] = field.internal.new_tensor([-3., 2., 1.])
        flux = torch.ones_like(patch.delta_coeffs)
        flux[::2] = -1
        patch.update_flux(flux)
        field.correct_boundary_conditions()
        expected = field.internal[patch.patch.face_cells]
        expected[::2, 1:] = 0
        torch.testing.assert_close(patch.value, expected)
        torch.testing.assert_close(patch.gradient_internal_coeffs()[:, 0], torch.zeros_like(flux))
        torch.testing.assert_close(patch.gradient_internal_coeffs()[::2, 1], -patch.delta_coeffs[::2])


def test_reverse_flow_temperature():
    """主メッシュは出口で勾配 0。空気側へ写すときだけ、逆流する面を初期温度に戻す。"""
    s = _solver(thermal=True)
    air = s.fluids["air"]
    m = air.mesh
    out = m.patch(air.outlet_patch)
    s.thermal.T.internal.fill_(s.T0 + 5)
    air.gas_flux[out.slice] = 1.
    air.gas_flux[out.slice][::2] = -1.
    s.thermal.map_to_fluids()
    tb = air.T_b[out.start - m.n_internal_faces:out.slice.stop - m.n_internal_faces]
    assert torch.all(tb[::2] == s.T0) and torch.all(tb[1::2] == s.T0 + 5)
    assert torch.all(air.T[out.face_cells] == s.T0 + 5)


def test_pressure_phase_fraction_derivative(monkeypatch):
    """圧力補正時の気相の体積源。副反復をまとめた局所時間微分を含める。"""
    s = _solver()
    air = s.fluids["air"]
    s.run(1)
    old = air.alpha.clone()
    pressure = air._pressure

    def check(gas, water, volume, previous, source):
        torch.testing.assert_close(previous, old)
        ddt = (air.alpha - old) * air.rdt
        assert ddt.abs().max() > 0
        div = fvc.div_flux(air.mesh, volume)
        rate = source + air.evaporation - fvc.div_flux(air.mesh, air.phi)
        solve = air._solve_pressure

        def verify(eq):
            torch.testing.assert_close(air.gas_div, rate / air.rho + div + ddt)
            return solve(eq)

        monkeypatch.setattr(air, "_solve_pressure", verify)
        pressure(gas, water, volume, previous, source)

    monkeypatch.setattr(air, "_pressure", check)
    s.run(1)


def test_condensation_kinetic_energy():
    """液相の移流も拡散もない極限で、凝縮する気体の運動エネルギーが液温を上げる。"""
    air = _solver().fluids["air"]
    air.U.internal[:, 0] = 3.
    air.correct()
    air.liquid_mass_flux = torch.zeros_like(air.phi)
    air.evaporation.fill_(-5.)
    initial = air.liquid_T.clone()
    air._energy()
    coeff = air.hw * air.hg / (air.hw + air.hg)
    rise = 5 * 0.5 * 3**2 / (coeff + 5 * CP)
    torch.testing.assert_close(air.liquid_T - initial, rise, atol=1e-10, rtol=1e-7)


def test_heat_transfer_after_species():
    """液温を解く時点の Cp には、まだ更新していない不活性種を含める。"""
    air = _solver().fluids["air"]
    air.correct()
    gas, t, y = air.gas, air.T, air.Y
    air.Ya[1].internal.fill_(0.6)
    updated = y.clone()
    updated[:, 1] = 0.6
    updated /= updated.sum(-1, keepdim=True)
    k = gas.conductivity(t, y) * gas.cp_mass(t, updated) / gas.cp_mass(t, y)
    air.liquid_mass_flux = torch.zeros_like(air.phi)
    air._energy()
    # 相対速度 0、気相分率 1 では Nu = 2、伝熱面積は残留分率で決まる。
    torch.testing.assert_close(air.hg, 6 * 1e-4 * k * 2 / (1.5e-4)**2)


@pytest.mark.parametrize("store", [False, True])
def test_liquid_energy_survives_pressure_correction(monkeypatch, store):
    """圧力が更新されても e は保存される。上流の保持方式ではバイト列も変わらない。"""
    props = pemfc_properties()
    if store:
        props.fluid_options["air"]["store_liquid_energy"] = True
    s = FuelCell.planar(cell_type="PEMFC", dimension=2, cells_length=8, properties=props).solver(thermal=True)
    air = s.fluids["air"]
    assert air.store_liquid_energy is store
    solve = air._solve_species
    states = []

    def observe(eq):
        if eq.psi.name == "e.water":
            states.append(eq.psi.internal.clone())
        result = solve(eq)
        if eq.psi.name == "e.water":
            states.append(eq.psi.internal.clone())
        return result

    monkeypatch.setattr(air, "_solve_species", observe)
    s.run(2)
    torch.testing.assert_close(states[1], states[2], atol=0 if store else 1e-9, rtol=0)
    torch.testing.assert_close(air.liquid_T, (states[3] + air.p_thermo / 1000.) / CP + 298.15)


def test_interface_iterations_with_property_reuse():
    """物性の計算を省いても毎回 Newton 反復を進める。"""
    a = _solver(thermal=True)
    b = _solver(thermal=True, reuse_fluid_properties=False)
    for s in (a, b):
        s.run(3)
    for field in ("interface_T", "liquid_T", "evaporation"):
        assert torch.equal(getattr(a.fluids["air"], field), getattr(b.fluids["air"], field))


@pytest.mark.parametrize("thermal", [False, True])
def test_phase_transport_and_shared_pressure(thermal):
    s = _solver(thermal=thermal)
    air = s.fluids["air"]
    s.run(6)
    assert s.history[0]["alpha_water_max"] < 1e-12
    assert s.history[1]["alpha_water_max"] > 0
    assert 0 < float(air.alpha.min()) < 1 and air.alpha.max() <= 1
    assert (air.Y >= 0).all()
    torch.testing.assert_close(air.Y.sum(1), torch.ones_like(air.alpha))
    assert float(air.evaporation.abs().max()) > 0
    # 圧力補正時の体積源の積分と境界の混合体積流束。
    net = air.mixture_flux[air.mesh.n_internal_faces:].sum()
    assert float(net) == pytest.approx(float((air.gas_div + air.water_div) @ air.mesh.V), abs=1e-13)
    assert s.history[-1]["current_density"] == pytest.approx(8000., rel=1e-8)
    if thermal:
        assert s.history[-1]["T_mean"] > s.T0
        wall = air.water_temperature.patch_field("air_to_electrolyte")
        assert wall.value.min() > s.T0
    else:
        assert torch.all(air.T == s.T0)


def test_charge_and_reaction_heat_with_liquid_product():
    """組成と温度を固定し、混合の項を含めると全発熱は反応エンタルピー消費量から電力を引いた量になる。"""
    s = _solver(solve_flow=False, thermal=True, thermal_options={"reaction_entropy": "partial"})
    th, s.thermal = s.thermal, None
    s.run(60)
    th.map_to_cell()
    r = s.report()
    assert r["I_anode"] == pytest.approx(r["I_cathode"], rel=1e-7)
    t = torch.tensor([s.T0], dtype=torch.float64)
    fuel, air = s.fluids["fuel"].gas, s.fluids["air"].gas
    h2 = fuel.h_over_RT(t)[0, 0] * fuel.R * s.T0
    o2 = air.h_over_RT(t)[0, 0] * air.R * s.T0
    dh = liquid_enthalpy(s.T0) * air.W[1] - h2 - 0.5 * o2
    expected = r["I_anode"] * (-float(dh) / (2 * air.F) - r["voltage"])
    # 上流のセル中心の |i|²/σ と、境界も含む面電流×電位差の総和は異なる。
    # 差を独立に評価し、離散の仕事に換算した後で熱収支を検証する。
    correction = 0.
    for er in s.electric.values():
        m = er.mesh
        phi = er.phi.internal
        other = torch.cat((phi[m.neighbour], er.phi.boundary_face_values()))
        work = er.last_flux @ (phi[m.owner] - other)
        joule = (reconstruct(m, er.last_flux).square().sum(1) / er.sigma) @ m.V
        correction += float(work - joule)
    assert abs(correction) < 0.01 * expected
    assert float(th.Q @ s.cell.mesh.V) + correction == pytest.approx(expected, rel=2e-6)


def test_interface_heat_switch():
    """上流の空の熱行列と相間熱を含む版の差。界面の熱と蒸発分は主メッシュの空気域にだけ加わる。"""
    s = _solver(thermal=True)
    s.run(4)
    th, air = s.thermal, s.fluids["air"]
    assert s.interface_heat
    th.map_to_cell()
    q, dq = th.Q.clone(), th.dQdT.clone()
    s.interface_heat = False
    th.map_to_cell()
    ids = air.region.sub.cell_map
    mask = torch.ones_like(q, dtype=torch.bool)
    mask[ids] = False
    assert torch.equal(q[mask], th.Q[mask])
    assert (q[ids] - th.Q[ids]).abs().max() > 0
    assert (dq[ids] < th.dQdT[ids]).all()


def test_vtk_and_separate_water_fields(tmp_path):
    s = _solver()
    s.run(2)
    s.write_vtk(tmp_path)
    assert b"lambda" in (tmp_path / "phiI.vtu").read_bytes()
    air = (tmp_path / "air.vtu").read_bytes()
    for key in (b"alpha_water", b"U_water", b"T_water", b"T_interface"):
        assert key in air
