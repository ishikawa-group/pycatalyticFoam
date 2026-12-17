"""上流 run/CHT/openFuelCell の向流熱交換器（2 次元断面）。"""

import pytest
import torch

from pyopenfoam import fvc
from pyopenfuelcell import HeatExchanger


@pytest.fixture(scope="module")
def exchanger():
    s = HeatExchanger.planar(dimension=2, cells_length=12).solver()
    s.run(100)
    return s


def test_defaults_and_properties():
    cell = HeatExchanger.planar(dimension=2)
    assert cell.mesh.n_cells == 40 * 65
    assert cell.mesh.n_dims == 2
    assert cell.regions["solid"].mesh.n_cells == 40 * 45
    s = cell.solver()
    assert s.thermal.T.internal.eq(434.15).all()
    assert not s.thermal.relax
    assert not s.electric and not s.reactions
    for name, u, T, z in (("hot", 2.36, 973.15, 0.00075), ("cold", -2.36, 293.15, -0.00075)):
        fl = s.fluids[name]
        assert float(fl.mesh.C[:, 2].mean()) == pytest.approx(z)
        assert fl.mesh.n_cells == 400
        assert float(fl.u_in[0]) == pytest.approx(u)
        assert fl.p.patch_field(fl.outlet_patch).value.eq(1e5).all()
        assert s.thermal.T.patch_field(fl.inlet_patch).value.eq(T).all()
        assert float(cell.mesh.magSf[cell.mesh.patch(fl.inlet_patch).slice].sum()) == pytest.approx(1e-6)
    hot, cold = s.fluids["hot"], s.fluids["cold"]
    for fl, ratio in ((hot, 1.0), (cold, 2.0)):
        rho = fl.gas.density(1e5, fl.T, fl.Y)
        torch.testing.assert_close(fl.gas.density(2e5, fl.T, fl.Y), ratio * rho)
    T = torch.full_like(hot.T, 973.15)
    assert float(hot.gas.density(1e5, T, hot.Y)[0]) == pytest.approx(0.355061274)
    assert float(hot.gas.cp_mass(T, hot.Y)[0]) == pytest.approx(1148.295357)


def test_pure_flow_mass_balance(exchanger):
    for fl in exchanger.fluids.values():
        assert fl.D is None and not fl.Ya
        assert fl.Y.eq(1).all() and fl.outlet_mean_mass_fractions().item() == 1
        into = -fl.patch_mass_flow(fl.inlet_patch)
        assert into > 0
        assert fl.patch_mass_flow(fl.outlet_patch) == pytest.approx(into, rel=1e-6, abs=0)
        assert float(fl.patch_species_flow(fl.outlet_patch)[0]) == pytest.approx(into, rel=1e-6, abs=0)


def test_heat_balance(exchanger):
    """熱の式を流路ごとに積分。比熱が変わるため境界の Σ(ṁ cp T) から体積の Σ(T div(ṁ cp) V) を引く。"""
    th = exchanger.thermal
    m, phi = th.mesh, th.rhoCpPhi
    correction = th.T.internal * fvc.div_flux(m, phi) * m.V
    heat = {}
    for name, fl in exchanger.fluids.items():
        flux = sum((phi[m.patch(p).slice] * th.T.patch_field(p).value).sum()
                   for p in (fl.inlet_patch, fl.outlet_patch))
        heat[name] = float(flux - correction[m.cell_zones[name]].sum())
    assert heat["cold"] > 0
    assert heat["cold"] == pytest.approx(-heat["hot"], rel=1e-6)
    assert th.Q.eq(0).all()
    r = exchanger.report()
    assert 293.15 < r["T_hot_out"] < r["T_cold_out"] < 973.15


def test_isothermal_plane_poiseuille():
    """等温の出口で十分発達した平行平板流。速度分布を平均で規格化し、壁間 10 セルの離散化誤差を許す。"""
    s = HeatExchanger.planar(dimension=2, cells_length=20).solver(thermal=False)
    s.run(100)
    for fl in s.fluids.values():
        assert fl.T.eq(434.15).all()
        cells = fl.mesh.patch(fl.outlet_patch).face_cells
        z = fl.mesh.C[cells, 2]
        u = fl.U.internal[cells, 0].abs()
        expected = 1.5 * (1 - ((z - z.mean()) / 0.0005) ** 2)
        torch.testing.assert_close(u / u.mean(), expected, rtol=0, atol=0.016)


@pytest.mark.parametrize("partitions", [None, 1, 4])
def test_linear_upwind_and_processor_flux(partitions):
    """中央の 1 面だけに流す。熱伝導率比 1:3 の段差から weightedFlux の面温度と各行の比熱を検算する。"""
    cell = HeatExchanger.planar(dimension=2, cells_length=8)
    s = cell.solver(upstream_partitions=partitions)
    th, m = s.thermal, cell.mesh
    fl = s.fluids["hot"]
    left = m.C[:, 0] < 0.02
    th.T.internal[left], th.T.internal[~left] = 400, 600
    th.T.correct_boundary_conditions()
    th.map_to_fluids()
    mesh = fl.mesh
    faces = torch.where((mesh.Cf[:mesh.n_internal_faces, 0] - 0.02).abs() < 1e-10)[0]
    f = faces[0]
    o, n = mesh.own_int[f], mesh.neighbour[f]
    assert fl.T[o] == 400 and fl.T[n] == 600
    fl.phi[f] = 1e-8
    th.map_to_cell()
    th.k[left], th.k[~left] = 1, 3
    # 面温度は 550 K。風上セルの反対面は 400 K、一次の補正は (550−400)/2 = 75 K。
    eq = th._convection(th.rhoCpPhi, th.T)
    residual = eq.residual_field() * m.V
    cp = fl.gas.cp_mass(fl.T, fl.Y)
    cp_o, cp_n = (cp[n], cp[o]) if partitions == 4 else ((cp[o] + cp[n]) * 0.5,) * 2
    P, N = fl.region.sub.cell_map[o], fl.region.sub.cell_map[n]
    assert float(residual[P]) == pytest.approx(float(1e-8 * cp_o * 75))
    assert float(residual[N]) == pytest.approx(float(1e-8 * cp_n * 125))
    # 逆流を与えると、既定だけが入口値（速度ゼロ）に切り替わる。
    fl.U.internal[:, 0] = -1
    fl.phi[mesh.patch(fl.outlet_patch).slice] = -1e-8
    fl._update_inlet_outlet()
    assert fl.outlet_mean_velocity() == pytest.approx(0.0 if partitions is None else -1.0)
