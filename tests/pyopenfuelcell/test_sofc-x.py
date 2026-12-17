"""上流 run/SOFC_X のモル分率・利用率と、平板 SOFC の収支（小さい 2 次元格子）。"""
# ruff: noqa: N999  指定された担当名 sofc-x をファイル名に使う。

import pytest
import torch

from pyopenfoam import fvc
from pyopenfuelcell import FuelCell, sofc_properties, sofc_x_properties
from pyopenfuelcell.gas import F_CONST, R_GAS, GasMixture


def _cell(props=None, **kw):
    return FuelCell.planar(properties=props or sofc_x_properties(), dimension=2, cells_length=10, **kw)


def test_defaults_and_mole_fractions():
    """上流の X から起動時に生成された質量分率。入口と内部の両方を確認する。"""
    cell = _cell()
    p = cell.properties
    base = sofc_properties()
    assert p.porous == base.porous and p.thermal == base.thermal
    assert all(r["relax"] == 1.0 for r in p.reactions.values())
    assert base.reactions["anode"]["relax"] == 0.9 and base.inlets["fuel"]["velocity"] == 0.34
    s = cell.solver()
    assert s.max_phi_step == 0.2 and s.current_density == 8000.0
    for name, x, y in (("fuel", 0.9, 0.50177218466562468), ("air", 0.21, 0.23291751145757966)):
        fl = s.fluids[name]
        assert fl.relax_U_boundary and fl.relax_Y_boundary
        assert float(fl.y_in[0]) == pytest.approx(y, rel=1e-14)
        torch.testing.assert_close(fl.X[:, 0], torch.full_like(fl.X[:, 0], x))
        torch.testing.assert_close(fl.Y, fl.y_in.expand_as(fl.Y))


def test_mole_input_independent_of_inlet_and_velocity():
    """初期値と入口の組成は別々に、固定速度の場合にも指定できる。"""
    p = sofc_properties()
    p.initial_fluid["fuel"]["mole_fractions"] = {"H2O": 0.7, "H2": 0.3}
    p.inlets["fuel"] = {"mole_fractions": {"H2": 1.0}, "velocity": 0.42}
    fl = _cell(p).solver().fluids["fuel"]
    torch.testing.assert_close(fl.X[:, 0], torch.full_like(fl.X[:, 0], 0.3))
    assert fl.y_in.tolist() == [1, 0] and float(fl.u_in.norm()) == pytest.approx(0.42)
    gas = GasMixture.from_names(["N2", "H2O", "O2"])
    x = torch.tensor([[0.7, 0.1, 0.2], [0.0, 0.9, 0.1]], dtype=torch.float64)
    torch.testing.assert_close(gas.mole_fractions(gas.mass_fractions(x)), x)


def test_inlet_speed_and_variable_density():
    """理想気体で一様な入口は |I|RT/(z F u X p A)。逆向きの入口と不均一な面密度も検査する。"""
    s = _cell(flow="counter", length=0.03).solver(current_density=5200.0)
    current = 5200.0 * s.electric["phiEC"].collector_area
    for name, sign, x, z, u in (("fuel", 1, 0.90, 2, 0.8), ("air", -1, 0.21, 4, 0.25)):
        fl = s.fluids[name]
        m = fl.mesh
        pin = m.patch(fl.inlet_patch)
        area = float(m.magSf[pin.slice].sum())
        expected = current * R_GAS * s.T0 / (z * F_CONST * u * x * 1e5 * area)
        assert float(fl.u_in[0]) == pytest.approx(sign * expected, rel=1e-12)
        i = pin.start - m.n_internal_faces
        fl.T_b[i:i + pin.size // 2] *= 0.8
    s.run(1)
    for name, z, u in (("fuel", 2, 0.8), ("air", 4, 0.25)):
        fl = s.fluids[name]
        supplied = -float(fl.patch_species_flow(fl.inlet_patch)[0]) / float(fl.gas.W[0])
        assert supplied == pytest.approx(current / (z * F_CONST * u), rel=1e-12)
        speeds = fl.U.patch_field(fl.inlet_patch).value.norm(dim=1)
        torch.testing.assert_close(speeds, speeds[0].expand_as(speeds))


def test_explicit_current():
    p = sofc_x_properties()
    with pytest.raises(ValueError, match="current"):
        _cell(p).solver(voltage=0.8)
    for inlet in p.inlets.values():
        inlet.update(current=-0.5, current_fraction=0.4)
    fl = _cell(p).solver(voltage=0.8).fluids["fuel"]
    supplied = -float(fl.patch_species_flow(fl.inlet_patch)[0]) / float(fl.gas.W[0])
    assert supplied == pytest.approx(0.2 / (2 * F_CONST * 0.8), rel=1e-12)
    for inlet in p.inlets.values():
        inlet["current"] = 0.0
    fl = _cell(p).solver(voltage=0.8).fluids["air"]
    assert fl.patch_mass_flow(fl.inlet_patch) == 0.0
    assert fl.outlet_mean_velocity() == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [
    {"utilization": 0}, {"utilization": 1.1}, {"electron_number": 0}, {"current_fraction": -1},
    {"velocity": 1}, {"mass_fractions": {"H2": 1}}, {"mole_fractions": {"H2O": 1}},
    {"mole_fractions": {"H2": 0.8}}, {"mole_fractions": {"H2": 1.1, "H2O": -0.1}},
    {"mole_fractions": {"N2": 1}},
])
def test_bad_input(bad):
    p = sofc_x_properties()
    p.inlets["fuel"].update(bad)
    with pytest.raises(ValueError):
        _cell(p).solver()


def test_balances():
    """質量・化学種・電荷・熱の収支。既定の totalFlux では拡散流入がなく、指定した利用率になる。"""
    s = _cell().solver(thermal=True)
    s.run(280)
    r = s.report()
    assert r["I_anode"] == pytest.approx(r["collector_current"], rel=1e-6)
    assert r["I_cathode"] == pytest.approx(r["collector_current"], rel=1e-6)
    for name, u in (("fuel", 0.8), ("air", 0.25)):
        fl = s.fluids[name]
        S, mdot = s.species_sources(name)
        net = fl.patch_mass_flow(fl.inlet_patch) + fl.patch_mass_flow(fl.outlet_patch)
        assert abs(net - float((mdot * fl.mesh.V).sum())) < 1e-6 * abs(fl.patch_mass_flow(fl.inlet_patch))
        balance = fl.species_balance(S)[fl.species[0]]
        assert abs(balance["imbalance"]) < 5e-3 * abs(balance["source"])
        feed = -float(fl.patch_species_flow(fl.inlet_patch)[0])
        assert -balance["source"] / feed == pytest.approx(u, rel=1e-6)
    # 温度の式を積分。入口の熱伝導は 0、他の境界は断熱。
    th = s.thermal
    th.map_to_cell()
    m = s.cell.mesh
    flux = th.rhoCpPhi
    out = (flux[m.n_internal_faces:] * th.T.boundary_face_values()).sum()
    change = (fvc.div_flux(m, flux) * th.T.internal * m.V).sum()
    assert float(out - change) == pytest.approx(float((th.Q * m.V).sum()), rel=2e-3)
