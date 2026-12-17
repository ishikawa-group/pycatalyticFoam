"""Radial layers and finite-volume operators on mixed first-order cells."""

import numpy as np
import pytest
import torch

from pycatalyticfoam import Reactor
from pyopenfoam import fvc, fvm
from pyopenfoam.fields import uniform_field
from pyopenfoam.mesh import read_polymesh
from pyopenfoam.meshgen import polymesh_from_cell_shapes, write_polymesh

BED = {
    "length": 0.005,
    "diameter": 0.003,
    "particle_diameter": 0.001,
    "particle_positions": [[0.0015, 0, 0], [0.0035, 0, 0]],
    "mesh_size": 0.0005,
    "shrink": 0,
}


def check_fv(mesh):
    assert torch.all(mesh.V > 0)
    assert torch.all((mesh.Sf * mesh.delta).sum(-1) > 0)
    assert torch.all((mesh.weights > 0) & (mesh.weights <= 1))
    # Integral of the unit normal is zero. Integral of x.n is 3V (divergence theorem).
    flux = (mesh.Cf * mesh.Sf).sum(-1)
    torch.testing.assert_close(fvc.div_flux(mesh, flux), torch.full_like(mesh.V, 3), rtol=1e-11, atol=0)
    area = fvc.surface_sum_div(mesh, mesh.Sf)
    assert area.abs().max() < 1e-14 * mesh.magSf.max()
    field = uniform_field("phi", mesh, 0.0, patch_type="fixedValue")
    field.internal[:] = torch.sin(mesh.C[:, 0] / mesh.C[:, 0].abs().max())
    gamma = torch.ones_like(mesh.magSf)
    matrix = fvm.laplacian(gamma, field, "corrected")
    explicit = fvc.laplacian(gamma, field, "corrected")
    torch.testing.assert_close(matrix.flux(), mesh.magSf * fvc.sn_grad(field, "corrected"))
    torch.testing.assert_close(
        matrix.residual_field(), explicit, rtol=1e-10, atol=1e-12 * explicit.abs().max().item()
    )


def test_hex_prism_pyramid_tet_round_trip(tmp_path):
    # A prism on the right, a pyramid above and a tetrahedron on the pyramid.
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
            [2, 0, 0],
            [2, 0, 1],
        ]
    )
    cells = [
        np.arange(8).reshape(1, 8),
        np.array([[1, 10, 2, 5, 11, 6]]),
        np.array([[4, 5, 6, 7, 8]]),
        np.array([[4, 5, 8, 9]]),
    ]
    data = polymesh_from_cell_shapes(points, cells, [], ("walls", "wall"), compact=True)
    write_polymesh(tmp_path, points, *data)
    mesh = read_polymesh(tmp_path)
    np.testing.assert_array_equal(mesh.owner_np[:3], [0, 0, 2])
    np.testing.assert_array_equal(mesh.neighbour_np, [1, 2, 3])
    np.testing.assert_allclose(mesh.V, [1, 1 / 2, 1 / 3, 1 / 6], rtol=1e-14)
    check_fv(mesh)


@pytest.mark.parametrize("layers,first,growth", [(1, 40e-6, 1), (5, 20e-6, 1.2)])
def test_prisms_on_every_particle_face(tmp_path, layers, first, growth):
    pytest.importorskip("gmsh")
    reactor = Reactor.packed_bed(
        **BED,
        boundary_layer=True,
        boundary_layer_layers=layers,
        boundary_layer_first_height=first,
        boundary_layer_growth=growth,
    )
    reactor.write(tmp_path)
    mesh = read_polymesh(tmp_path)
    np.testing.assert_array_equal(mesh.owner_np, reactor.mesh.owner_np)
    np.testing.assert_array_equal(mesh.neighbour_np, reactor.mesh.neighbour_np)
    np.testing.assert_array_equal(mesh.points_np, reactor.mesh.points_np)
    torch.testing.assert_close(mesh.V, reactor.mesh.V, rtol=1e-12, atol=0)
    check_fv(mesh)
    assert {p.name for p in mesh.patches} == {"catalyst", "walls", "inlet", "outlet"}
    wall = mesh.patch("catalyst")
    n_faces = np.bincount(np.r_[mesh.owner_np, mesh.neighbour_np])
    assert np.all(n_faces[wall.face_cells.numpy()] == 5)
    assert len(wall.face_cells.unique()) == wall.size
    assert (n_faces == 5).sum() == layers * wall.size
    assert (n_faces == 4).sum() == mesh.n_cells - layers * wall.size > 0
    # Follow the triangular caps from each wall face through exactly N prisms to a tetrahedron.
    caps = {}
    for i, face in enumerate(mesh.faces_np[: mesh.n_internal_faces]):
        if len(face) == 3:
            a, b = mesh.owner_np[i], mesh.neighbour_np[i]
            for u, v in ((a, b), (b, a)):
                if n_faces[u] == 5:
                    caps.setdefault(u, []).append((v, face))
    heights = np.r_[0, np.cumsum(first * growth ** np.arange(layers))]
    for i in range(wall.start, wall.start + wall.size):
        prev, cell, face = -1, mesh.owner_np[i], mesh.faces_np[i]
        centres = reactor.particle_positions
        centre = centres[np.linalg.norm(centres - mesh.points_np[face[0]], axis=1).argmin()]
        for j, height in enumerate(heights):
            radii = np.linalg.norm(mesh.points_np[face] - centre, axis=1)
            np.testing.assert_allclose(radii, reactor.effective_diameter / 2 + height, rtol=1e-12)
            if j < layers:
                [(other, face)] = [(v, f) for v, f in caps[cell] if v != prev]
                prev, cell = cell, other
        assert n_faces[cell] == 4
    reactor.set_particle_catalysts({0: "Pt.yaml", 1: "Rh.yaml"})
    assert {p.name for p in reactor.mesh.patches if p.is_wall} == {"catalyst_Pt", "catalyst_Rh", "walls"}


@pytest.mark.filterwarnings("error::UserWarning")
def test_default_uses_automatic_layers_and_false_turns_them_off():
    pytest.importorskip("gmsh")
    default = Reactor.packed_bed(**BED)
    auto = Reactor.packed_bed(**BED, boundary_layer="auto")
    off = Reactor.packed_bed(**BED, boundary_layer=False)
    assert default.boundary_layer_heights == auto.boundary_layer_heights != ()
    np.testing.assert_array_equal(default.mesh.points_np, auto.mesh.points_np)
    assert [list(f) for f in default.mesh.faces_np] == [list(f) for f in auto.mesh.faces_np]
    np.testing.assert_array_equal(default.mesh.owner_np, auto.mesh.owner_np)
    assert off.boundary_layer_heights == ()
    assert off.mesh.faces_np.shape[1] == 3


def test_boundary_layer_requires_boolean():
    with pytest.raises(TypeError, match="boolean"):
        Reactor.packed_bed(**BED, boundary_layer="false")


@pytest.mark.parametrize(
    "options,match",
    [
        ({"dimension": 2}, "3D"),
        ({"boundary_layer_first_height": 1e-22}, "coordinate resolution"),
        ({"boundary_layer_layers": 0}, "positive integer"),
        ({"boundary_layer_layers": 1.5}, "positive integer"),
        ({"boundary_layer_growth": 0}, "positive and finite"),
        ({"boundary_layer_first_height": np.inf}, "positive and finite"),
        ({"boundary_layer_growth": 1e100}, "finite and strictly increasing"),
        ({"particle_positions": [[0.002, 0, 0], [0.0032, 0, 0]]}, "half"),
        ({"particle_positions": [[0.002, 0.0006, 0.0006]]}, "half"),
        ({"particle_positions": [[0.0043, 0, 0]]}, "half"),
        (
            {
                "diameter": None,
                "width": 0.003,
                "height": 0.003,
                "particle_positions": [[0.002, 0.0007, 0.0015]],
            },
            "half",
        ),
        ({"boundary_layer_layers": 1, "boundary_layer_first_height": 0.0005}, "half"),
    ],
)
def test_invalid_layers(options, match):
    with pytest.raises(ValueError, match=match):
        Reactor.packed_bed(**(BED | {"boundary_layer": True} | options))
