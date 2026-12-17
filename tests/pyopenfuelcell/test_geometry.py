"""平板セルのメッシュ生成と領域の試験。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pyopenfoam.mesh import read_polymesh
from pyopenfoam.meshgen import block_fv_mesh
from pyopenfuelcell import FuelCell

DATA = Path(__file__).parent / "data"


def _sorted_keys(mesh):
    k = np.round(mesh.C.cpu().numpy() / 1e-7).astype(np.int64)
    order = np.lexsort(k.T[::-1])
    labels = np.empty(mesh.n_cells, dtype=object)
    for name, cells in mesh.cell_zones.items():
        labels[cells.cpu().numpy()] = name
    return k[order], labels[order]


def test_default_planar_cell_matches_openfuelcell2_sofc_blockmesh():
    """既定の寸法・分割数で、openFuelCell2 run/SOFC の blockMesh とセル・ゾーン・パッチの面積が一致する。"""
    ref = block_fv_mesh(DATA / "sofc_blockMeshDict")
    mesh = FuelCell.planar().mesh
    assert mesh.n_cells == ref.n_cells == 52000
    kr, zr = _sorted_keys(ref)
    km, zm = _sorted_keys(mesh)
    assert np.array_equal(kr, km)
    assert np.array_equal(zr, zm)
    for p in ref.patches:
        q = mesh.patch(p.name)
        assert q.size == p.size
        assert float(mesh.magSf[q.slice].sum()) == pytest.approx(float(ref.magSf[p.slice].sum()), rel=1e-12)


def test_regions_follow_openfuelcell2_layout():
    cell = FuelCell.planar(cells_length=4)
    r = cell.regions
    n = {k: v.mesh.n_cells for k, v in r.items()}
    per_layer = 4 * 20 * 5  # x 4、y 20、層の z 5
    assert n["fuel"] == 4 * 10 * 10 + 3 * per_layer  # 流路 + anode・ampl・acl
    assert n["phiI"] == 3 * per_layer
    # 電子の領域：片側の interconnect（板 + リブ）と電極
    assert n["phiEA"] == n["phiEC"] == 4 * 20 * 5 + 2 * 4 * 5 * 10 + 3 * per_layer
    assert {p.name for p in r["fuel"].mesh.patches} >= {"fuelInlet", "fuelOutlet", "fuel_to_electrolyte",
                                                        "fuel_to_interconnect"}
    assert "interconnect1" in {p.name for p in r["phiEA"].mesh.patches}
    assert "interconnect0" in {p.name for p in r["phiEC"].mesh.patches}
    # 部分メッシュの体積の和は主メッシュのゾーンの体積の和
    m = cell.mesh
    v_fuel = float(m.V[m.zone_mask("achannel", "anode", "ampl", "acl")].sum())
    assert float(r["fuel"].mesh.V.sum()) == pytest.approx(v_fuel, rel=1e-12)


def test_custom_dimensions_and_counter_flow():
    cell = FuelCell.planar(length=0.1, channel_width=2e-3, rib_width=1e-3, anode_thickness=500e-6,
                           electrolyte_thickness=10e-6, cathode_thickness=50e-6, cells_length=10, flow="counter")
    m = cell.mesh
    assert float(m.V.sum()) == pytest.approx(0.1 * 3e-3 * (2 * 1e-3 + 2 * 1e-3 + 500e-6 + 50e-6 + 10e-6 + 4 * 20e-6))
    # 電解質の中心が z = 0
    el = m.cell_zones["electrolyte"]
    assert float(m.C[el, 2].mean()) == pytest.approx(0.0, abs=1e-15)
    # 向流：空気の入口は x = length
    inlet = m.patch("airInlet")
    assert float(m.Cf[inlet.slice, 0].min()) == pytest.approx(0.1)


def test_two_dimensional_cell_has_ideal_collectors():
    cell = FuelCell.planar(dimension=2, cells_length=5)
    assert cell.mesh.n_dims == 2
    assert "interconnect" not in cell.mesh.cell_zones
    for name, collector in (("phiEA", "phiEA_to_achannel"), ("phiEC", "phiEC_to_cchannel")):
        sub = cell.regions[name].mesh
        assert sub.n_dims == 2
        assert sub.patch(collector).size == 5


def test_write_and_read_back(tmp_path):
    cell = FuelCell.planar(dimension=2, cells_length=5)
    cell.write(tmp_path)
    main = read_polymesh(tmp_path)
    assert main.n_cells == cell.mesh.n_cells and set(main.cell_zones) == set(cell.mesh.cell_zones)
    for name, region in cell.regions.items():
        sub = read_polymesh(tmp_path, region=name)
        assert sub.n_cells == region.mesh.n_cells
        torch.testing.assert_close(sub.V, region.mesh.V)
        addr = (tmp_path / "constant" / name / "polyMesh" / "cellRegionAddressing").read_text()
        assert f"\n{region.mesh.n_cells}\n(" in addr
