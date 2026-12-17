from pathlib import Path

import numpy as np
import pytest
import torch

from pycatalyticfoam import Reactor
from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import polymesh_from_cell_shapes, write_polymesh

KINETICS = Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics"
CONFIG = {"length": 0.006, "diameter": 0.003, "particle_diameter": 0.001, "mesh_size": 0.0004}


@pytest.mark.parametrize("dim,axial", [(3, False), (2, False), (2, True)])
def test_resolved_sphere(dim, axial, tmp_path):
    pytest.importorskip("gmsh")
    r = Reactor.sphere(dimension=dim, axisymmetric=axial, **CONFIG)
    m = r.mesh
    if dim == 2 and not axial:
        exact = (0.006 * 0.003 - np.pi * 0.0005**2) * 0.003
        assert m.empty_directions == [1]
    else:
        exact = np.pi * 0.0015**2 * 0.006 - np.pi * 0.001**3 / 6
        if axial:
            exact *= np.deg2rad(5) / (2 * np.pi)
            assert m.patch("wedge1").size > 0
    assert m.V.sum().item() == pytest.approx(exact, rel=0.04)
    closure = torch.zeros_like(m.C).index_add_(0, m.owner, m.Sf)
    closure.index_add_(0, m.neighbour, -m.Sf[: m.n_internal_faces])
    assert closure.abs().max().item() < 1e-18
    assert r.mesh_quality()["min_volume"] > 0
    if dim == 3:
        s = r.create_solver(KINETICS, case_dir=tmp_path, inert_species="N2", verbose=False)
        s.set_physics(heterogeneous_reactions=False)
        s.set_inlet(velocity=0.01, temperature=300.0, mass_fractions={"N2": 1})
        s.set_outlet()
        s.set_time(end_time=1e-6, delta_t=1e-6)
        result = s.run(write=False)
        assert np.isfinite(result.pressure_drop())


@pytest.mark.parametrize("dim", [2, 3])
def test_packing_mix_reproducibility_and_porosity(dim):
    pytest.importorskip("gmsh")
    kw = dict(dimension=dim, **CONFIG, n_particles=4, seed=42)
    a, b = Reactor.packed_bed(**kw), Reactor.packed_bed(**kw)
    np.testing.assert_array_equal(a.particle_positions, b.particle_positions)
    volume = 0.006 * 0.003**2 if dim == 2 else 0.006 * np.pi * 0.0015**2
    assert a.mesh.V.sum().item() == pytest.approx(a.porosity * volume, rel=0.04)
    np.testing.assert_array_equal(
        a.particle_positions,
        Reactor.packed_bed(**kw, particle_positions=a.particle_positions).particle_positions,
    )
    a.set_particle_catalysts({0: "Pt.yaml", 3: "Pd.yaml"})
    assert set(a.catalysts) == {"catalyst_Pt", "catalyst_Pd"}
    for basis in ("particle_count", "surface_area"):
        mix = {
            "fractions": {"Pt": 0.5, "Pd": 0.25, "Cu": 0.25},
            "mechanisms": {n: n + ".yaml" for n in ("Pt", "Pd", "Cu")},
            "seed": 5,
            "basis": basis,
        }
        for r in (a, b):
            r.mix_catalysts(**mix)
        for name in a.catalysts:
            np.testing.assert_array_equal(
                a.mesh.Cf[a.mesh.patch(name).slice], b.mesh.Cf[b.mesh.patch(name).slice]
            )
        if basis == "particle_count":
            for name, expected in zip(("Pt", "Pd", "Cu"), (2, 1, 1)):
                centres = a.mesh.Cf[a.mesh.patch("catalyst_" + name).slice].numpy()
                nearest = np.linalg.norm(centres[:, None, [0, 2]] - a.particle_positions[:, [0, 2]], axis=2)
                if dim == 3:
                    nearest = np.linalg.norm(centres[:, None] - a.particle_positions, axis=2)
                assert len(np.unique(nearest.argmin(axis=1))) == expected


def test_target_porosity_and_area_mix():
    pytest.importorskip("gmsh")
    target = 1 - 4 * (np.pi * 0.001**3 / 6) / (0.006 * np.pi * 0.0015**2)
    r = Reactor.packed_bed(**CONFIG, porosity=target, seed=3)
    assert len(r.particle_positions) == 4
    assert r.porosity == pytest.approx(1 - (1 - target) * 0.98**3)
    r.mix_catalysts(
        fractions={"first": 0.5, "second": 0.5},
        mechanisms=dict.fromkeys(["first", "second"], KINETICS),
        basis="surface_area",
        seed=7,
    )
    a, b = [
        float(r.mesh.magSf[r.mesh.patch(name).slice].sum()) for name in ("catalyst_first", "catalyst_second")
    ]
    assert abs(a / (a + b) - 0.5) < 0.02


@pytest.mark.parametrize(
    "options,match",
    [
        ({"n_particles": 2, "particle_positions": [[0.003, 0, 0]]}, "conflicts"),
        ({"n_particles": 1, "porosity": 0.2}, "porosity"),
        ({"particle_positions": [[0.001, 0, 0], [0.0015, 0, 0]]}, "overlapping"),
        ({"particle_positions": [[0.002, 0.001, 0.001]]}, "wall"),
    ],
)
def test_inconsistent_packing(options, match):
    with pytest.raises(ValueError, match=match):
        Reactor.packed_bed(**CONFIG, **options)


def test_axisymmetric_off_axis_sphere():
    with pytest.raises(ValueError, match="axis"):
        Reactor.sphere(**CONFIG, dimension=2, axisymmetric=True, particle_positions=[[0.002, 0.0002, 0]])


def test_optional_gmsh_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "gmsh", None)
    with pytest.raises(ImportError, match=r"pycatalyticfoam\[mesh\]"):
        Reactor.sphere(**CONFIG)


def test_generic_mixed_shapes_and_nonmanifold():
    # A cube, a pyramid on top, and a tetrahedron sharing a triangular pyramid face.
    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [0.5, 0.5, 2],
            [0.5, -0.5, 2],
        ],
        dtype=float,
    )
    blocks = [np.array([[0, 1, 2, 3, 4, 5, 6, 7]]), np.array([[4, 5, 6, 7, 8]]), np.array([[4, 5, 8, 9]])]
    m = FvMesh(points, *polymesh_from_cell_shapes(points, blocks, [], ("walls", "wall")))
    np.testing.assert_array_equal(m.owner_np[:2], [0, 1])
    np.testing.assert_array_equal(m.neighbour_np, [1, 2])
    np.testing.assert_allclose(m.V, [1.0, 1 / 3, 1 / 6])
    with pytest.raises(ValueError, match="non-manifold"):
        polymesh_from_cell_shapes(points, [*blocks, blocks[1]], [])


@pytest.mark.parametrize("width", [3, 4])
def test_compact_polymesh_ascii_across_chunks(tmp_path, width):
    """一様な三角形・四角形と従来の面リストで、チャンク境界を含む ASCII を照合する。"""
    faces = np.tile(np.arange(width, dtype=np.int32), (32769, 1))
    labels = np.arange(len(faces), dtype=np.int64)
    points = np.eye(width, 3)
    a = write_polymesh(tmp_path / "compact", points, faces, labels, labels + 1, [])
    b = write_polymesh(tmp_path / "list", points, list(faces), labels, labels + 1, [])
    assert (a / "faces").read_bytes() == (b / "faces").read_bytes()
    for name, values in (("owner", labels), ("neighbour", labels + 1)):
        assert (a / name).read_text().endswith("(\n" + "\n".join(map(str, values)) + "\n)\n")


# 34 球の充填層（管径 8.4 mm、粒径 2.5 mm、隙間 0.5 mm）。格子は作らずに配置だけを見る
BED34 = {
    "length": 0.072,
    "diameter": 0.0084,
    "particle_diameter": 0.0025,
    "n_particles": 34,
    "seed": 0,
    "bed_range": (0.024, 0.048),
    "particle_gap": 0.0005,
    "wall_gap": 0.0005,
    "placement": "push_apart",
    "shrink": 0.0,
    "mesh_size": 0.0004,
}


class _Placed(Exception):
    pass


def placed(monkeypatch, **options):
    """packed_bed が Gmsh に渡す粒子中心（格子は作らない）。"""
    from pycatalyticfoam.geometry import particles

    captured = {}

    def capture(size, diameter, centres, *args):
        captured["centres"] = centres
        raise _Placed

    monkeypatch.setattr(particles, "particle_mesh", capture)
    with pytest.raises(_Placed):
        Reactor.packed_bed(**options)
    return captured["centres"]


def gaps(c, d):
    dist = np.linalg.norm(c[:, None] - c[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    return dist.min() - d


def test_push_apart_fills_a_dense_bed(monkeypatch):
    """押し離しは、逐次挿入では入らない密度まで詰め、隙間と範囲を守る。同じ seed なら同じ配置。"""
    c = placed(monkeypatch, **BED34)
    np.testing.assert_array_equal(placed(monkeypatch, **BED34), c)
    assert gaps(c, 0.0025) > 0.0005 * (1 - 1e-3)
    assert np.linalg.norm(c[:, 1:], axis=1).max() <= 0.0042 - 0.00125 - 0.0005 + 1e-15
    assert c[:, 0].min() >= 0.024 + 0.00125 - 1e-15 and c[:, 0].max() <= 0.048 - 0.00125 + 1e-15
    # 今までの配置（逐次挿入）ではこの密度に詰められない
    with pytest.raises(ValueError, match="could not fit.*push_apart"):
        placed(monkeypatch, **{**BED34, "placement": "insertion"})


def test_seeded_insertion_is_unchanged(monkeypatch):
    """引数を足す前と同じ配置（seed=42、3D 円管と平面 2D）。CPU によって最後の桁が違う（arm64 と x86 で 7e-16）。"""
    expected = {
        3: [[0.004369780242779816, -0.00012224312049589537, 0.0007171958398227649],
            [0.004305698509951764, 0.0005721286105539077, -0.0007437727346489083],
            [0.0027519296894778352, -0.0002584039515348375, 0.0008535299776972037],
            [0.0016361936089238842, 0.00010916957403166961, -0.0008723654877916494]],
        2: [[0.004369780242779816, 0.0015, 0.002217195839822765],
            [0.004305698509951764, 0.0015, 0.0007562272653510917],
            [0.0027519296894778352, 0.0015, 0.0023535299776972036],
            [0.0016361936089238842, 0.0015, 0.0006276345122083507]],
    }
    for dim, positions in expected.items():
        c = placed(monkeypatch, dimension=dim, **CONFIG, n_particles=4, seed=42)
        np.testing.assert_allclose(c, np.array(positions), rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("placement", ["insertion", "push_apart"])
@pytest.mark.parametrize("vessel", ["tube", "box", "planar"])
def test_gaps_and_bed_range_in_each_vessel(monkeypatch, placement, vessel):
    d, gap, wall = 0.001, 0.0003, 0.0002
    shape = {
        "tube": {"diameter": 0.004},
        "box": {"width": 0.004, "height": 0.003},
        "planar": {"dimension": 2, "height": 0.004},
    }[vessel]
    c = placed(monkeypatch, length=0.012, particle_diameter=d, n_particles=8, seed=1, mesh_size=0.0005,
               bed_range=(0.003, 0.009), particle_gap=gap, wall_gap=wall, placement=placement, shrink=0.0, **shape)
    assert len(c) == 8
    assert gaps(c, d) >= gap * (1 - 1e-3)
    assert c[:, 0].min() >= 0.0035 - 1e-15 and c[:, 0].max() <= 0.0085 + 1e-15
    if vessel == "tube":
        assert np.linalg.norm(c[:, 1:], axis=1).max() <= 0.002 - 0.0005 - wall + 1e-15
    elif vessel == "box":
        assert c[:, 1].min() >= 0.0005 + wall - 1e-15 and c[:, 1].max() <= 0.004 - 0.0005 - wall + 1e-15
        assert c[:, 2].min() >= 0.0005 + wall - 1e-15 and c[:, 2].max() <= 0.003 - 0.0005 - wall + 1e-15
    else:
        np.testing.assert_array_equal(c[:, 1], np.full(8, 0.0005))  # 奥行き方向は中央
        assert c[:, 2].min() >= 0.0005 + wall - 1e-15 and c[:, 2].max() <= 0.004 - 0.0005 - wall + 1e-15


def test_porosity_refers_to_the_bed_region(monkeypatch):
    bed = 0.024 * np.pi * 0.0042**2
    solid = np.pi * 0.0025**3 / 6
    porosity = 1 - 34 * solid / bed
    c = placed(monkeypatch, **{**BED34, "n_particles": None, "porosity": porosity})
    assert len(c) == 34


@pytest.mark.parametrize(
    "options,match",
    [
        ({"bed_range": (0.05, 0.04)}, "bed_range"),
        ({"bed_range": (0.0, 0.08)}, "bed_range"),
        ({"particle_gap": -1e-4}, "particle_gap"),
        ({"placement": "lattice"}, "placement"),
        ({"n_particles": 80}, "do not fit"),
        ({"wall_gap": 0.003}, "no room"),
    ],
)
def test_invalid_bed_options(monkeypatch, options, match):
    with pytest.raises(ValueError, match=match):
        placed(monkeypatch, **{**BED34, **options})


def test_given_positions_are_checked_against_the_gaps(monkeypatch):
    c = placed(monkeypatch, **BED34)
    given = {**BED34, "n_particles": None, "seed": None}
    np.testing.assert_array_equal(placed(monkeypatch, **given, particle_positions=c), c)
    closer = c.copy()
    closer[1] = closer[0] + [0.0029, 0.0, 0.0]  # 中心間 2.9 mm < 2.5 + 0.5 mm
    with pytest.raises(ValueError, match="particle_gap"):
        placed(monkeypatch, **given, particle_positions=closer)
    outside = c.copy()
    outside[0, 0] = 0.024  # 球の一部が bed_range の外
    with pytest.raises(ValueError, match="bed_range"):
        placed(monkeypatch, **given, particle_positions=outside)
    near_wall = c.copy()
    near_wall[0, 1:] = [0.0027, 0.0]  # 管壁まで 0.25 mm < wall_gap
    with pytest.raises(ValueError, match="wall_gap"):
        placed(monkeypatch, **given, particle_positions=near_wall)


def test_meshed_bed_with_gaps():
    """隙間を空けた充填層を Gmsh で格子にする（各粒子のパッチ、bed_range で測った空隙率、体積）。"""
    pytest.importorskip("gmsh")
    r = Reactor.packed_bed(length=0.012, diameter=0.004, particle_diameter=0.001, n_particles=6, seed=2,
                           bed_range=(0.003, 0.009), particle_gap=0.0003, wall_gap=0.0002, placement="push_apart",
                           shrink=0.0, mesh_size=0.0005)
    bed = 0.006 * np.pi * 0.002**2
    assert r.porosity == pytest.approx(1 - 6 * np.pi * 0.001**3 / 6 / bed, rel=1e-12)
    exact = 0.012 * np.pi * 0.002**2 - 6 * np.pi * 0.001**3 / 6
    assert r.mesh.V.sum().item() == pytest.approx(exact, rel=0.02)
    assert r.mesh.patch("catalyst").size > 0 and r.mesh_quality()["min_volume"] > 0


def test_no_tetrahedron_has_two_faces_on_the_particles():
    """Netgen の最適化（gmsh_mesh.particle_mesh）で、粒子の面に 2 面が接する薄い四面体が残らない。

    この密な充填層（92 粒子）は、最適化なしだと該当するセルが 6 個できる。そうしたセルでは、補間した勾配から作る拡散流束
    が 2 点の流束と 15〜20 倍ずれ、定常解法が発散した（mlip-cfd の docs/pycatalyticfoam/steady.md）。
    """
    pytest.importorskip("gmsh")
    r = Reactor.packed_bed(length=0.006, width=0.004, height=0.004, particle_diameter=0.001, porosity=0.5,
                           mesh_size=0.0004, seed=42)
    m = r.mesh
    surface = [p for p in m.patches if p.name.startswith(("particle", "catalyst"))]
    cells = torch.cat([m.owner[p.start:p.start + p.size] for p in surface])
    assert len(r.particle_positions) > 50 and cells.numel() > 0
    assert torch.bincount(cells, minlength=m.n_cells).max().item() == 1
