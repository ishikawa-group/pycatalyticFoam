"""Only implicit automatic layers may fall back on valid but unsuitable beds."""

import inspect

import numpy as np
import pytest

from pycatalyticfoam import Reactor, defaults
from pycatalyticfoam.geometry import particles

BED = {
    "length": 0.005,
    "diameter": 0.003,
    "particle_diameter": 0.001,
    "mesh_size": 0.0005,
    "shrink": 0.0,
    "particle_positions": [[0.0015, 0.0, 0.0], [0.0035, 0.0, 0.0]],
}


def assert_same_mesh(tmp_path, first, second):
    a, b = first.write(tmp_path / "first"), second.write(tmp_path / "second")
    for name in ("points", "faces", "owner", "neighbour", "boundary"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_target_defaults_to_automatic_layers_with_fallback():
    assert defaults._CURRENT.boundary_layer is False
    assert defaults._TARGET.boundary_layer is None
    assert inspect.signature(Reactor.packed_bed).parameters["boundary_layer"].default is None


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"particle_positions": [[0.0015, 0.0, 0.0], [0.0025, 0.0, 0.0]]}, "touching particles"),
        ({"particle_positions": [[0.0005, 0.0, 0.0]]}, "touches a vessel boundary"),
        ({"particle_positions": [[0.0015, 0.001, 0.0], [0.0035, 0.0, -0.001]]}, "touches a vessel boundary"),
        ({"dimension": 2, "particle_positions": [[0.0015, 0.0005]]}, "touches a vessel boundary"),
    ],
)
def test_contact_without_shrink_is_invalid_even_without_layers(options, error):
    bed = BED | options
    with pytest.raises(ValueError, match=error) as off:
        Reactor.packed_bed(**bed, boundary_layer=False)
    with pytest.raises(ValueError) as implicit:
        Reactor.packed_bed(**bed, boundary_layer=None)
    assert implicit.type is off.type and implicit.value.args == off.value.args
    for strict in ("auto", True):
        with pytest.raises(ValueError):
            Reactor.packed_bed(**bed, boundary_layer=strict)


@pytest.mark.filterwarnings("error::UserWarning")
def test_failed_layerless_mesh_propagates_without_fallback_warning(monkeypatch):
    def fail_mesh(*args):
        raise RuntimeError("mesh generation failed")

    monkeypatch.setattr(particles, "particle_mesh", fail_mesh)
    bed = BED | {"shrink": 1e-10, "particle_positions": [[0.0015, 0.001, 0.0]]}
    for mode in (False, None):
        with pytest.raises(RuntimeError, match="mesh generation failed"):
            Reactor.packed_bed(**bed, boundary_layer=mode)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"dimension": 2, "particle_positions": [[0.0015, 0.0015]]}, "3D"),
        # A positive shrink opens a gap of 5e-14 m, below the 1e-13 m clearance tolerance.
        ({"shrink": 1e-10, "particle_positions": [[0.0005, 0.0, 0.0]]}, "separated"),
        ({"boundary_layer_reynolds": 1e4, "boundary_layer_schmidt": 1.0}, "more than 10"),
        ({"shrink": 0.02, "particle_positions": [[0.0015, 0.0, 0.0], [0.0025, 0.0, 0.0]]}, "thin prisms"),
    ],
)
def test_fallback_mesh_and_strict_requests(tmp_path, options, reason):
    pytest.importorskip("gmsh")
    bed = BED | options
    with pytest.warns(UserWarning, match=reason) as caught:
        reactor = Reactor.packed_bed(**bed, boundary_layer=None)
    assert len(caught) == 1 and "without layers" in str(caught[0].message)
    assert reactor.boundary_layer_heights == ()
    assert reactor.effective_diameter == bed["particle_diameter"] * (1 - bed["shrink"])
    mesh = reactor.mesh
    assert (mesh.V > 0).all() and mesh.patch("catalyst").size > 0
    if reactor.dimension == 3:
        np.testing.assert_array_equal(reactor.particle_positions, bed["particle_positions"])
        assert (np.bincount(np.r_[mesh.owner_np, mesh.neighbour_np]) == 4).all()
    # Reynolds and Schmidt are inputs to the automatic schedule only.
    geometry = {k: v for k, v in bed.items() if not k.startswith("boundary_layer_")}
    assert_same_mesh(tmp_path, reactor, Reactor.packed_bed(**geometry, boundary_layer=False))
    for strict in ("auto", True):
        with pytest.raises(ValueError):
            Reactor.packed_bed(**bed, boundary_layer=strict)


def test_implicit_auto_preserves_layered_mesh(tmp_path):
    pytest.importorskip("gmsh")
    auto = Reactor.packed_bed(**BED, boundary_layer="auto")
    implicit = Reactor.packed_bed(**BED, boundary_layer=None)
    assert implicit.boundary_layer_heights == auto.boundary_layer_heights != ()
    assert_same_mesh(tmp_path, implicit, auto)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"particle_positions": [[0.0015, 0.0, 0.0], [0.002, 0.0, 0.0]]}, "overlapping"),
        ({"particle_positions": [[0.0015, 0.0012, 0.0]]}, "bounds"),
        ({"boundary_layer_reynolds": 100}, "together"),
        ({"boundary_layer_layers": 4}, "manual"),
    ],
)
def test_invalid_bed_and_parameters_still_raise(options, error):
    with pytest.raises(ValueError, match=error):
        Reactor.packed_bed(**(BED | options), boundary_layer=None)
