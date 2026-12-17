import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from pycatalyticfoam import CatalyticFoam, Reactor
from pyopenfoam.fields import make_patch_field
from pyopenfoam.mesh import read_polymesh
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

CASE = Path(__file__).resolve().parents[2] / "tutorials" / "case"
KINETICS = CASE / "kinetic" / "kinetics"


def test_reactor_reproduces_tutorial_topology_geometry_and_flow(tmp_path):
    r = Reactor.channel(
        length=0.25, height=0.05, width=0.0001, cells=(90, 20), axial_sections=[(0.05, 15), (0.20, 75)]
    )
    mech = Mechanism.from_opensmoke(KINETICS)
    r.set_catalyst_region(mech, x_range=(0.05, 0.25), z_range=(0.049, 0.051))
    m, ref = r.mesh, block_fv_mesh(CASE / "system" / "blockMeshDict")
    for key in ("points_np", "faces_np", "owner_np", "neighbour_np"):
        assert np.array_equal(getattr(m, key), getattr(ref, key))
    shipped = read_polymesh(CASE)
    np.testing.assert_allclose(m.points_np, shipped.points_np, atol=1e-15, rtol=0)
    for key in ("faces_np", "owner_np", "neighbour_np"):
        assert np.array_equal(getattr(m, key), getattr(shipped, key))
    assert [(p.start, p.size, p.type) for p in m.patches] == [(p.start, p.size, p.type) for p in ref.patches]
    for key in ("Cf", "C", "Sf", "V", "weights", "delta_coeffs", "nonorth_correction_vectors"):
        torch.testing.assert_close(getattr(m, key), getattr(ref, key), atol=1e-14, rtol=0)
    r.write(tmp_path)
    reread = read_polymesh(tmp_path)
    assert np.array_equal(m.faces_np, reread.faces_np)
    assert [p.name for p in reread.patches] == list(r.patch_roles)
    a = r.create_solver(inert_species="N2", verbose=False)
    b = CatalyticFoam.create(ref, mech, inert_species="N2", verbose=False)
    b.set_wall("inertWall")
    b.set_catalytic_wall("reactingWall")
    for s in (a, b):
        s.set_physics(heterogeneous_reactions=False)
        s.set_initial_conditions(temperature=573.15)
        s.set_inlet(velocity=1.0, temperature=573.15, mass_fractions={"N2": 0.99, "H2": 0.01})
        s.set_outlet()
        s.set_time(end_time=1e-4, delta_t=1e-6)
        s.run(max_steps=4, write=False)
    for f, g in zip([a.p, a.U, a.T, *a.Y], [b.p, b.U, b.T, *b.Y]):
        torch.testing.assert_close(f.internal, g.internal, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["wedge", "pipe", "half", "rectangle", "planar_monolith", "monolith"])
def test_volume_and_closure(kind):
    if kind in ("wedge", "pipe", "half"):
        r = Reactor.tube(
            dimension=2 if kind == "wedge" else 3,
            length=0.2,
            diameter=0.02,
            cells=(5, 4),
            half=kind == "half",
        )
        area = (
            0.5 * 0.01**2 * np.sin(np.deg2rad(5))
            if kind == "wedge"
            else 16 * 0.01**2 * np.sin(2 * np.pi / 32) / (2 if kind == "half" else 1)
        )
    elif kind == "rectangle":
        r = Reactor.channel(dimension=3, length=0.2, height=0.01, width=0.02, cells=(5, 3, 4))
        area = 0.01 * 0.02
    else:
        n = (1, 2) if kind == "planar_monolith" else (2, 2)
        r = Reactor.monolith(
            dimension=2 if kind == "planar_monolith" else 3,
            length=0.2,
            n_channels=n,
            channel_width=0.01,
            wall_thickness=0.002,
            cells=(5, 3),
        )
        area = np.prod(n) * 0.01**2
    m = r.mesh
    closure = torch.zeros_like(m.C).index_add_(0, m.owner, m.Sf)
    closure.index_add_(0, m.neighbour, -m.Sf[: m.n_internal_faces])
    assert closure.abs().max().item() < 1e-17
    assert m.V.sum().item() == pytest.approx(0.2 * area, rel=1e-12)
    assert r.mesh_quality()["min_volume"] > 0
    assert np.all(m.owner_np[: len(m.neighbour_np)] < m.neighbour_np)
    if kind == "monolith":
        r.set_channel_catalysts({(0, 0): "Pt.yaml", (1, 1): "Pd.yaml"})
        assert set(r.catalysts) == {"catalyst_Pt", "catalyst_Pd"}
        assert r.mesh.patch("walls").size == 2 * r.mesh.patch("catalyst_Pt").size


@pytest.mark.parametrize("typ", ["wedge", "symmetry", "symmetryPlane"])
def test_constraint_coefficients_and_gradient(typ):
    m = Reactor.tube(length=0.2, diameter=0.02, cells=(4, 3)).mesh
    p = m.patch("wedge0")
    for n in (1, 3):
        v = (
            torch.ones(m.n_cells, dtype=m.dtype)
            if n == 1
            else torch.tensor([2.0, 0.3, 1.7], dtype=m.dtype).repeat(m.n_cells, 1)
        )
        pf = make_patch_field(p, m, n, {"type": typ})
        pf.evaluate(v)
        owner = v[p.face_cells]
        w = m.weights[p.slice]
        torch.testing.assert_close(
            pf.value, pf.value_internal_coeffs(w) * owner + pf.value_boundary_coeffs(w)
        )
        grad = pf.sn_grad(v)
        torch.testing.assert_close(
            grad, pf.gradient_internal_coeffs() * owner + pf.gradient_boundary_coeffs()
        )
        if n == 1:
            assert torch.equal(grad, owner * 0)
            assert torch.equal(pf.value, owner)
        elif typ == "wedge":
            a = np.deg2rad(2.5)

            def rot(t):
                return torch.tensor(
                    [[1.0, 0.0, 0.0], [0.0, np.cos(t), np.sin(t)], [0.0, -np.sin(t), np.cos(t)]],
                    dtype=m.dtype,
                )

            torch.testing.assert_close(pf.value, owner @ rot(a).T)
            torch.testing.assert_close(
                grad, 0.5 * (owner @ rot(2 * a).T - owner) * m.delta_coeffs[p.slice, None]
            )
        else:
            assert (pf.value * m.nf[p.slice]).sum(-1).abs().max() < 1e-14


def test_region_precedence_and_unsupported_multiple_mechanisms(tmp_path):
    r = Reactor.channel(length=1, height=0.1, cells=(10, 2))
    r.set_catalysts(regions=[(0, 0.4, "Pt.yaml"), (0.4, 0.8, "Pd.yaml")])
    assert r.mesh.patch("walls").size == 4
    before = r.mesh
    with pytest.raises(ValueError, match="overlap"):
        r.set_catalysts(regions=[(0, 0.7, "a"), (0.6, 1.0, "b")])
    assert r.mesh is before
    r.set_catalyst_region("Cu.yaml", x_range=(0.8, 1))
    assert list(r.catalysts.values()) == ["Pt.yaml", "Pd.yaml", "Cu.yaml"]
    if "mechanism" not in inspect.signature(CatalyticFoam.set_catalytic_wall).parameters:
        with pytest.raises(NotImplementedError, match="multiple mechanisms"):
            r.create_solver(inert_species="N2")
    r.set_catalysts(regions=[(0, 1, str(KINETICS))])
    s = r.create_solver(KINETICS, case_dir=tmp_path, inert_species="N2", verbose=False)
    assert s.pm.catalytic_walls == ["catalyst"]
    yaml = tmp_path / "Rh.yaml"
    s.mech.to_yaml(yaml)
    r.set_catalysts(regions=[(0, 1, yaml)])
    assert r.create_solver(inert_species="N2").site_species == s.site_species


@pytest.mark.skipif(
    "mechanism" not in inspect.signature(CatalyticFoam.set_catalytic_wall).parameters,
    reason="pending per-patch mechanism support in the solver",
)
def test_solver_multiple_mechanisms_and_gas_mismatch(tmp_path):
    r = Reactor.channel(length=1.0, height=0.1, cells=(6, 2))
    a = Mechanism.from_opensmoke(KINETICS)
    path = tmp_path / "Rh.yaml"
    a.to_yaml(path)
    r.set_catalysts(regions=[(0, 0.5, a), (0.5, 1, path)])
    solver = r.create_solver(inert_species="N2")
    first, second = solver.pm.catalytic_walls
    solver.set_catalytic_wall(first, alfa_catalyst=2.0)
    solver.set_catalytic_wall(second, alfa_catalyst=4.0, mechanism=path)
    other = CASE.parents[1] / "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics"
    r.set_catalysts(regions=[(0, 0.5, a), (0.5, 1, other)])
    with pytest.raises(ValueError):
        r.create_solver(inert_species="N2")


def test_steady_mode_forwarding():
    r = Reactor.channel(length=1.0, height=0.1, cells=(4, 2))
    try:
        s = r.create_solver(KINETICS, inert_species="N2", mode="steady", verbose=False)
    except TypeError as exc:
        if "unexpected keyword argument 'mode'" in str(exc):
            pytest.skip("pending steady mode in CatalyticFoam.create")
        raise
    s.set_physics(heterogeneous_reactions=False)
    s.set_inlet(velocity=0.01, temperature=300.0, mass_fractions={"N2": 1})
    s.set_outlet()
    s.run(max_steps=2, write=False)
    assert s.history and s.history[-1].monitors


def test_block_mesh_three_point_arcs(tmp_path):
    diag = 2**-0.5
    corners = [(1, 0), (2, 0), (0, 2), (0, 1)]
    arcs, lines = [], []
    for z, k in [(0, 0), (1, 4)]:
        for i, j, radius in [(3, 0, 1), (1, 2, 2)]:
            x = radius * diag
            arcs.extend(["arc", i + k, j + k, [x, x, z]])
            lines.append(f"arc {i + k} {j + k} ({x} {x} {z})")
    mesh = block_fv_mesh(
        {
            "vertices": [(x, y, z) for z in (0, 1) for x, y in corners],
            "blocks": ["hex", list(range(8)), (2, 8, 1), "simpleGrading", (1, 1, 1)],
            "edges": arcs,
        }
    )
    # Inscribed quarter annulus with eight straight chords per circular edge.
    assert mesh.V.sum().item() == pytest.approx(8 * 0.5 * (2**2 - 1**2) * np.sin(np.pi / 16))
    np.testing.assert_allclose(
        np.unique(np.round(np.linalg.norm(mesh.points_np[:, :2], axis=1), 8)), [1.0, 1.5, 2.0]
    )
    (tmp_path / "curves").write_text("edges (\n" + "\n".join(lines) + "\n);")
    path = tmp_path / "blockMeshDict"
    path.write_text(
        "vertices ((1 0 0) (2 0 0) (0 2 0) (0 1 0) (1 0 1) (2 0 1) (0 2 1) (0 1 1));\n"
        "blocks (hex (0 1 2 3 4 5 6 7) (2 8 1) simpleGrading (1 1 1));\n"
        '#include "curves"\n'
    )
    np.testing.assert_array_equal(block_fv_mesh(path).points_np, mesh.points_np)
