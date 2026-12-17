"""平板セルの境界層メッシュ（``boundary_layer=True``）。"""

import numpy as np
import pytest
import torch

from pyopenfuelcell import FuelCell
from pyopenfuelcell.geometry import PlanarSpec, boundary_layer_heights, planar_mesh


def _z_nodes(mesh, zone):
    """ゾーンのセルの z の節点（セル中心の間の幅から復元する代わりに、面の z を集める）。"""
    cells = mesh.cell_zones[zone].cpu().numpy()
    z = mesh.C[cells, 2].cpu().numpy()
    return np.unique(np.round(z, 12))


def test_heights_smooth_transition_and_explicit():
    h = boundary_layer_heights(1e-3, 10, 5, 1.2)
    core = (1e-3 - 2 * h.sum()) / 10
    assert h[-1] == pytest.approx(core, rel=1e-12)  # 一番外側の層 = 中央のセル
    np.testing.assert_allclose(h[1:] / h[:-1], 1.2, rtol=1e-12)
    h = boundary_layer_heights(1e-3, 10, 4, 1.3, 10e-6)
    np.testing.assert_allclose(h, 10e-6 * 1.3 ** np.arange(4), rtol=1e-12)
    with pytest.raises(ValueError):
        boundary_layer_heights(1e-3, 10, 10, 1.5, 50e-6)  # 層が流路の半分を超える


@pytest.mark.parametrize("dimension", [2, 3])
def test_mesh_volume_zones_and_grading(dimension):
    base = planar_mesh(PlanarSpec(dimension=dimension, cells_length=4))
    spec = PlanarSpec(dimension=dimension, cells_length=4, boundary_layer=True, boundary_layer_first_height=10e-6)
    mesh = planar_mesh(spec)
    # 体積・ゾーンごとの体積は変わらない（同じ形を細かく分けただけ）
    assert float(mesh.V.sum()) == pytest.approx(float(base.V.sum()), rel=1e-12)
    for zone, cells in base.cell_zones.items():
        assert float(mesh.V[mesh.cell_zones[zone]].sum()) == pytest.approx(float(base.V[cells].sum()), rel=1e-12)
    assert set(mesh.cell_zones) == set(base.cell_zones)
    assert {p.name for p in mesh.patches} == {p.name for p in base.patches}
    for p in base.patches:
        assert float(mesh.magSf[mesh.patch(p.name).slice].sum()) == pytest.approx(
            float(base.magSf[p.slice].sum()), rel=1e-12), p.name
    assert float(mesh.V.min()) > 0
    # 流路の高さ方向：両端に 5 層ずつ、第一層は 10 µm、比 1.2
    n = spec.cells_channel_height + 2 * spec.boundary_layer_layers
    for zone in ("achannel", "cchannel"):
        z = _z_nodes(mesh, zone)
        assert len(z) == n
        dz = np.diff(z)
        # セル中心の間隔は隣り合う 2 つの厚さの平均
        h = 10e-6 * 1.2 ** np.arange(5)
        np.testing.assert_allclose(dz[:4], 0.5 * (h[1:] + h[:-1]), rtol=1e-9)
        np.testing.assert_allclose(dz[::-1][:4], 0.5 * (h[1:] + h[:-1]), rtol=1e-9)
    # 3 次元はリブの面にも層が入る（流路の帯の y の節点）
    if dimension == 3:
        cells = mesh.cell_zones["achannel"].cpu().numpy()
        y = np.unique(np.round(mesh.C[cells, 1].cpu().numpy(), 12))
        assert len(y) == spec.cells_channel_width + 2 * spec.boundary_layer_layers
        assert y[1] - y[0] == pytest.approx(0.5 * (10e-6 + 12e-6), rel=1e-9)


def test_selected_walls_only():
    spec = PlanarSpec(dimension=3, cells_length=4, boundary_layer=True, boundary_layer_walls=("electrode",))
    mesh = planar_mesh(spec)
    base = planar_mesh(PlanarSpec(dimension=3, cells_length=4))
    # 電極側だけ：流路の層ごとに 5 層増え、y は変わらない
    for zone in ("achannel", "cchannel"):
        assert len(_z_nodes(mesh, zone)) == spec.cells_channel_height + 5
    assert mesh.n_cells == base.n_cells // (spec.cells_channel_height * 2 + _other(spec)) * (
        (spec.cells_channel_height + 5) * 2 + _other(spec))
    with pytest.raises(ValueError):
        planar_mesh(PlanarSpec(dimension=3, boundary_layer=True, boundary_layer_walls=("top",)))


def _other(spec):
    """流路以外の z の分割数（3 次元）。"""
    return (2 * spec.cells_interconnect + 2 * spec.cells_electrode + 2 * spec.cells_mpl + 2 * spec.cells_cl
            + spec.cells_electrolyte)


def test_sofc_on_boundary_layer_mesh_conserves_mass_species_and_charge():
    """境界層メッシュ（不等間隔）の 2 次元 SOFC で、質量・化学種・電荷の収支が閉じる。"""
    cell = FuelCell.planar(dimension=2, cells_length=12, boundary_layer=True)
    s = cell.solver(fluid_options={"Y_scheme": ("upwind",)})
    s.run(200)
    r = s.report()
    assert abs(r["I_anode"] - r["I_cathode"]) < 1e-8 * abs(r["I_anode"])
    for name, fl in s.fluids.items():
        S, mdot = s.species_sources(name)
        net = fl.patch_mass_flow(fl.inlet_patch) + fl.patch_mass_flow(fl.outlet_patch)
        src = float((mdot * fl.mesh.V).sum())
        assert abs(net - src) < 1e-6 * abs(fl.patch_mass_flow(fl.inlet_patch)), (name, net, src)
        for sp, b in fl.species_balance(S).items():
            assert abs(b["imbalance"]) < 5e-3 * max(abs(b["source"]), 1e-12), (name, sp, b)
    # 等間隔の格子との差は小さい（同じ問題の離散化の違いだけ）
    s0 = FuelCell.planar(dimension=2, cells_length=12).solver(fluid_options={"Y_scheme": ("upwind",)})
    s0.run(200)
    assert r["voltage"] == pytest.approx(s0.report()["voltage"], abs=5e-3)
    assert torch.isfinite(s.fluids["fuel"].Y).all()


def test_block_mesh_dict_round_trip(tmp_path):
    """書き出した blockMeshDict を blockMesh（pyopenfoam の実装）で読むと同じ格子になる（C++ 版で同じ格子を作るため）。"""
    from pyopenfoam.meshgen import block_cell_zones, block_mesh
    from pyopenfuelcell.geometry import planar_block_dict, write_block_mesh_dict

    spec = PlanarSpec(dimension=3, cells_length=4, boundary_layer=True)
    path = tmp_path / "blockMeshDict"
    write_block_mesh_dict(path, planar_block_dict(spec))
    points, _, owner, _, boundary = block_mesh(path)
    mesh = planar_mesh(spec)
    np.testing.assert_allclose(points, mesh.points_np, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(owner, mesh.owner_np)
    assert [b[0] for b in boundary] == [p.name for p in mesh.patches]
    zones = block_cell_zones(path)
    assert set(zones) == set(mesh.cell_zones)
    for name, cells in zones.items():
        np.testing.assert_array_equal(np.sort(cells), np.sort(mesh.cell_zones[name].cpu().numpy()))
