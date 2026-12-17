"""セルゾーンと部分メッシュの切り出し（pyopenfoam.subset）の試験。"""

import numpy as np
import torch

from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.mesh import read_polymesh
from pyopenfoam.meshgen import block_cell_zones, block_fv_mesh, write_cell_zones, write_polymesh
from pyopenfoam.subset import subset_mesh

# z 方向に 3 層（下 a・中 b・上 c）。x に 4、y に 2、z に各 2 セル。
BLOCK = """
convertToMeters 1;
vertices ( (0 0 0) (4 0 0) (4 2 0) (0 2 0)
           (0 0 1) (4 0 1) (4 2 1) (0 2 1)
           (0 0 3) (4 0 3) (4 2 3) (0 2 3)
           (0 0 4) (4 0 4) (4 2 4) (0 2 4) );
blocks ( hex (0 1 2 3 4 5 6 7) a (4 2 2) simpleGrading (1 1 1)
         hex (4 5 6 7 8 9 10 11) b (4 2 2) simpleGrading (1 1 1)
         hex (8 9 10 11 12 13 14 15) c (4 2 2) simpleGrading (1 1 1) );
boundary (
  bottom { type wall; faces ((0 3 2 1)); }
  top { type wall; faces ((12 13 14 15)); }
  sides { type patch; faces ((0 1 5 4) (4 5 9 8) (8 9 13 12) (3 7 6 2) (7 11 10 6) (11 15 14 10)
                            (0 4 7 3) (4 8 11 7) (8 12 15 11) (1 2 6 5) (5 6 10 9) (9 10 14 13)); }
);
"""


def _mesh():
    return block_fv_mesh(parse_foam_text(BLOCK), dtype=torch.float64)


def test_block_zones_follow_block_order():
    zones = block_cell_zones(parse_foam_text(BLOCK))
    assert list(zones) == ["a", "b", "c"]
    assert [len(z) for z in zones.values()] == [16, 16, 16]
    m = _mesh()
    zc = {k: m.C[v, 2] for k, v in m.cell_zones.items()}
    assert float(zc["a"].max()) < 1 < float(zc["b"].min())
    assert float(zc["b"].max()) < 3 < float(zc["c"].min())


def test_subset_geometry_and_maps():
    m = _mesh()
    labels = np.empty(m.n_cells, dtype=object)
    for name, cells in m.cell_zones.items():
        labels[cells.numpy()] = name
    sub = subset_mesh(m, m.zone_mask("b", "c"), neighbour_labels=labels, prefix="upper")
    s = sub.mesh
    assert s.n_cells == 32
    assert torch.equal(sub.cell_map, torch.cat([m.cell_zones["b"], m.cell_zones["c"]]))
    torch.testing.assert_close(s.V, m.V[sub.cell_map])
    torch.testing.assert_close(s.C, m.C[sub.cell_map])
    names = [p.name for p in s.patches]
    assert names == ["top", "sides", "upper_to_a"]
    exposed = s.patch("upper_to_a")
    assert exposed.size == 8
    # 露出面は z = 1 の面で、法線は部分メッシュの外向き（-z）
    sl = exposed.slice
    torch.testing.assert_close(s.Cf[sl, 2], torch.ones(8, dtype=s.dtype))
    assert torch.all(s.Sf[sl, 2] < 0)
    torch.testing.assert_close(s.magSf[sl].sum(), torch.tensor(8.0, dtype=s.dtype))
    # 外向き：面中心 − owner セル中心 と面積ベクトルの内積が正
    d = s.Cf - s.C[s.owner]
    assert torch.all((d * s.Sf).sum(1) > 0)
    # 面の写像：部分メッシュの面中心は主メッシュの対応する面の中心
    torch.testing.assert_close(s.Cf, m.Cf[sub.face_map])
    flip = sub.flipped
    torch.testing.assert_close(s.Sf[~flip], m.Sf[sub.face_map[~flip]])
    torch.testing.assert_close(s.Sf[flip], -m.Sf[sub.face_map[flip]])
    # ゾーンは入ったセルだけ
    assert set(s.cell_zones) == {"b", "c"}
    p2s = sub.parent_to_sub
    assert int((p2s >= 0).sum()) == 32 and torch.equal(p2s[sub.cell_map], torch.arange(32))


def test_subset_flips_faces_where_subset_is_neighbour():
    m = _mesh()
    sub = subset_mesh(m, m.zone_mask("a"), exposed_patch="toB")
    s = sub.mesh
    # a は z<1 で、露出面 z=1 は主メッシュでは a のセルが owner（番号が小さい）→ 反転しない
    assert not bool(sub.flipped.any())
    sub_c = subset_mesh(m, m.zone_mask("c"), exposed_patch="toB")
    sc = sub_c.mesh
    sl = sc.patch("toB").slice
    # 反転するのは露出面（主メッシュで c のセルが neighbour）の 8 面だけ
    assert int(sub_c.flipped.sum()) == 8 and bool(sub_c.flipped[sl].all())
    assert torch.all(sc.Sf[sl, 2] < 0)  # c の下面は -z 向き
    assert s.patch("toB").size == 8


def test_subset_laplacian_matches_linear_profile():
    """部分メッシュで解いた 1 次元の拡散が、露出面の固定値との間で線形分布になる。"""
    from pyopenfoam import fvm
    from pyopenfoam.fields import make_field

    m = _mesh()
    sub = subset_mesh(m, m.zone_mask("b", "c"), exposed_patch="interface")
    s = sub.mesh
    spec = {"interface": {"type": "fixedValue", "value": 1.0}, "top": {"type": "fixedValue", "value": 0.0}}
    phi = make_field("phi", s, 0.5, spec)
    gamma = torch.full((s.n_faces,), 2.0, dtype=s.dtype)
    eq = -fvm.laplacian(gamma, phi)
    eq.solve({"solver": "direct"})
    z = s.C[:, 2]
    exact = (4.0 - z) / 3.0  # z=1 で 1、z=4 で 0
    torch.testing.assert_close(phi.internal, exact, atol=1e-10, rtol=0)


def test_cell_zones_roundtrip(tmp_path):
    m = _mesh()
    b = [(p.name, {"type": p.type, "startFace": p.start, "nFaces": p.size}) for p in m.patches]
    write_polymesh(tmp_path, m.points_np, m.faces_np, m.owner_np, m.neighbour_np, b)
    write_cell_zones(tmp_path, m.cell_zones)
    r = read_polymesh(tmp_path)
    assert list(r.cell_zones) == ["a", "b", "c"]
    for k in m.cell_zones:
        assert torch.equal(r.cell_zones[k], m.cell_zones[k])
