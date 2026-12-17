# ruff: noqa: N999
# 比較スクリプトと同じ担当名 sofc-surface をファイル名に使う。
"""SOFC_surface の面電流、境界での収支と電解質の発熱（小さい 2 次元格子）。"""

import pytest
import torch

from pyopenfuelcell import FuelCell, sofc_surface_properties
from pyopenfuelcell.gas import F_CONST, R_GAS, GasMixture
from pyopenfuelcell.surface import surface_current


def _cell(**kw):
    return FuelCell.planar(cell_type="SOFC_surface", dimension=2, cells_length=12, **kw)


def test_defaults_and_layers():
    cell = _cell()
    s = cell.solver()
    assert s.current_density == 8000 and s.T0 == 973.15
    assert not s.electric and not s.reactions and not s.thermal
    assert set(cell.regions) == {"air", "fuel", "electrolyte"}
    props = cell.properties
    assert props.surface["asr"] == 3e-6 and props.surface["electrons"] == 2
    for name, cl in (("air", "ccl"), ("fuel", "acl")):
        assert props.surface[name]["j0"] == 20000
        assert len(s.fluids[name].mesh.cell_zones[cl]) == 5 * 12
        assert s.fluids[name].inlet_species == "totalFlux"
    assert props.surface["air"]["reactants"] == {"O2": (1.0, 5.4)}
    assert props.surface["fuel"]["reactants"] == {"H2": (1.0, 26.3)}
    assert float(s.surface.area.sum()) == pytest.approx(40e-6)


@pytest.mark.parametrize("target", [8000.0, 0.0, -8000.0])
def test_uniform_solution_and_heat(target):
    """均一な反応面なら全ての面で j = ibar。電圧から逆に求めても同じになる。"""
    cell = _cell(electrolyte_thickness=40e-6)
    for name in ("fuel", "air"):
        cell.properties.surface[name]["reactants"] = {}
    s = cell.solver(current_density=target, solve_flow=False, thermal=True)
    rec = s.coupling_step()
    rx = s.surface
    torch.testing.assert_close(rx.j, torch.full_like(rx.j, target), rtol=0, atol=1e-6)
    T = torch.tensor([s.T0], dtype=torch.float64)
    gas = GasMixture.from_names(["H2", "H2O", "O2"])
    h = gas.h_over_RT(T)[0] * R_GAS * T
    dH = float(h[1] - h[0] - 0.5 * h[2])
    loss = 3e-6 * target + 2 * R_GAS * s.T0 / F_CONST * torch.asinh(T.new_tensor(target / 40000))
    v = float(rx.E[0] - loss)
    assert rec["voltage"] == pytest.approx(v, abs=1e-10)
    other = cell.solver(voltage=v, solve_flow=False)
    assert other.coupling_step()["current_density"] == pytest.approx(target, abs=1e-6)
    q = s.thermal.Q * cell.mesh.V
    assert float(q.sum()) == pytest.approx(rec["collector_current"] * (-dH / (2 * F_CONST) - v), abs=1e-11)
    torch.testing.assert_close(q[rx.heat_cells], rx.heat)
    q[rx.heat_cells] = 0
    assert not bool(q.any())
    assert not bool(s.thermal.rhoCpPhi[rx.main_faces].any())


def test_nonuniform_area_and_inactive_faces():
    x = torch.tensor([1., 2., 4.], dtype=torch.float64)
    k = torch.full_like(x, 0.08)
    j0 = x * 5000
    j0[1] = 0
    E = 1.1 - 0.02 * x
    j, v = surface_current(x, E, 3e-6, j0, j0, k, k, current_density=8000)
    assert j[1] == 0
    assert float((j * x).sum() / x.sum()) == pytest.approx(8000, abs=1e-6)
    active = j0 > 0
    loss = 3e-6 * j[active] + 0.16 * torch.asinh(j[active] / (2 * j0[active]))
    torch.testing.assert_close(E[active] - loss, torch.full_like(loss, v), atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="no active"):
        surface_current(x, E, 3e-6, j0 * 0, j0, k, k, current_density=1)


def test_reject_unbalanced_stoichiometry():
    props = sofc_surface_properties()
    props.surface["fuel"]["stoich"]["H2O"] = 0
    with pytest.raises(ValueError, match="conserve mass"):
        _cell(properties=props).solver()


def test_surface_balances():
    """電極間の電荷・質量と、各気相の対流・拡散を含む面流束。体積の反応源はゼロ。"""
    s = _cell().solver(fluid_options={"Y_scheme": ("upwind",)})
    rec = s.run(150)[-1]
    I = rec["collector_current"]
    assert rec["I_anode"] == pytest.approx(I)
    assert rec["I_cathode"] == pytest.approx(I)
    a, c = s.surface.electrodes["fuel"], s.surface.electrodes["air"]
    torch.testing.assert_close(a.current, c.current[s.surface.to_air], rtol=0, atol=0)
    # 上流の分子量表では H2O − H2 と 0.5 O2 が約 2.5 ppm 異なる。
    torch.testing.assert_close(a.total, -c.total[s.surface.to_air], rtol=3e-6, atol=0)
    for name, fl in s.fluids.items():
        side = fl.surface_patch
        S, mdot = s.species_sources(name)
        assert not bool(S.any()) and not bool(mdot.any())
        net = sum(fl.patch_mass_flow(p) for p in (fl.inlet_patch, fl.outlet_patch, side.name))
        assert abs(net) < abs(fl.patch_mass_flow(fl.inlet_patch)) * 1e-6
        torch.testing.assert_close(fl.phi[side.faces], -side.total, rtol=1e-12, atol=0)
        U = fl.U.patch_field(side.name).value
        flow = (U * fl.mesh.Sf[side.faces]).sum(-1) * fl.rho_b[side.b]
        torch.testing.assert_close(flow, -side.total, rtol=1e-10, atol=0)
        mol = side.production.sum(0) / fl.gas.W
        torch.testing.assert_close(mol, side.nu * I / (2 * F_CONST), rtol=1e-12, atol=0)
        for k, (sp, b) in enumerate(fl.species_balance(S).items()):
            outward = (float(fl.patch_species_flow(side.name)[k]) + fl.patch_species_diffusion(side.name, k)
                       + float(fl.dgm_correction[side.faces, k].sum()))
            production = float(side.production[:, k].sum())
            assert outward == pytest.approx(-production, rel=1e-9, abs=1e-18), sp
            assert abs(b["imbalance"]) < abs(production) * 1e-6, sp


def test_no_active_area_and_zero_current():
    props = sofc_surface_properties()
    props.surface["air"]["j0"] = 0
    s = _cell(properties=props).solver(current_density=0, solve_flow=False)
    rec = s.coupling_step()
    assert rec["voltage"] == pytest.approx(float(s.surface.E.mean()))
    assert rec["heat"] == rec["current_density"] == 0


def test_default_thermal_step():
    """主メッシュと入口の温度をそろえる既定と、比較用の流体温度。"""
    cell = _cell()
    s = cell.solver(thermal=True)
    assert s.thermal.fluid_inlet_T == {"air": 873.15, "fuel": 873.15}
    rec = s.run(4)[-1]
    assert rec["T_max"] > rec["T_min"] > 873.15
    assert float((s.thermal.Q * cell.mesh.V).sum()) == pytest.approx(rec["heat"])
    assert torch.all(s.surface.j > 0)
    other = cell.solver(thermal=True, thermal_options={"fluid_inlet_temperature": "upstream"})
    assert other.thermal.fluid_inlet_T == {"air": 973.15, "fuel": 973.15}
    with pytest.raises(ValueError, match="3D SOFC_surface"):
        cell.solver(upstream_surface=".")

def test_surface_output(tmp_path):
    """面電流と発熱は面の値として書き出す。"""
    from xml.etree import ElementTree

    s = _cell().solver()
    s.update_reactions()
    paths = s.write_vtk(tmp_path)
    assert tmp_path / "surface.vtp" in paths
    root = ElementTree.parse(tmp_path / "surface.vtp")
    j = root.find(".//CellData/DataArray[@Name='surfaceCurrent']")
    assert [float(x) for x in j.text.split()] == pytest.approx(s.surface.j.tolist())
