"""Automatic sphere layers, including the actual post-placement clearances."""

import numpy as np
import pytest

from pycatalyticfoam import Reactor
from pycatalyticfoam.geometry.particles import _auto_offsets

BED = {
    "length": 0.005,
    "diameter": 0.003,
    "particle_diameter": 0.001,
    "particle_positions": [[0.0015, 0, 0], [0.0035, 0, 0]],
    "mesh_size": 0.0005,
    "shrink": 0.0,
}


def test_off_and_manual_schedules_remain_distinct_from_auto():
    pytest.importorskip("gmsh")
    off = Reactor.packed_bed(**BED, boundary_layer=False)
    manual = Reactor.packed_bed(**BED, boundary_layer=True)
    auto = Reactor.packed_bed(**BED, boundary_layer="auto")
    assert off.boundary_layer_heights == ()
    np.testing.assert_array_equal(off.particle_positions, auto.particle_positions)
    np.testing.assert_array_equal(off.particle_positions, manual.particle_positions)
    np.testing.assert_allclose(manual.boundary_layer_heights, 20e-6 * 1.2 ** np.arange(5), rtol=1e-14)
    np.testing.assert_allclose(auto.boundary_layer_heights, 8e-6 * 1.2 ** np.arange(5), rtol=1e-14)
    m = auto.mesh
    nfaces = np.bincount(np.r_[m.owner_np, m.neighbour_np])
    assert (nfaces == 5).sum() == 5 * m.patch("catalyst").size
    assert (m.V > 0).all()


@pytest.mark.parametrize("scale", [1e-3, 1, 1e3])
def test_geometry_scaling_and_34_sphere_schedule(scale):
    offsets = _auto_offsets(scale * 0.0025, scale * 0.0004, scale * 0.0004997, None, None)
    np.testing.assert_allclose(np.diff(offsets, prepend=0), scale * 20e-6 * 1.2 ** np.arange(5), rtol=1e-14)


def test_input_transport_scale_limits_first_height_while_retaining_total():
    pytest.importorskip("gmsh")
    re, sc = 200, 0.76
    r = Reactor.packed_bed(
        **BED, boundary_layer="auto", boundary_layer_reynolds=re, boundary_layer_schmidt=sc
    )
    heights = np.array(r.boundary_layer_heights)
    sh = 2 + 1.1 * re**0.6 * sc ** (1 / 3)
    assert heights[0] == pytest.approx(0.1 * r.effective_diameter / sh, rel=1e-12)
    assert 5 < len(heights) <= 10
    assert 1.2 <= heights[1] / heights[0] <= 1.3
    np.testing.assert_allclose(heights[1:] / heights[:-1], heights[1] / heights[0], rtol=1e-13)
    assert heights.sum() == pytest.approx(
        0.008 * r.effective_diameter * sum(1.2**i for i in range(5)), rel=1e-12
    )


def test_shrink_actual_spacing_and_limits():
    pytest.importorskip("gmsh")
    opts = BED | {"shrink": 0.1, "particle_positions": [[0.0015, 0, 0], [0.0025, 0, 0]]}
    reactor = Reactor.packed_bed(**opts, boundary_layer="auto")
    assert sum(reactor.boundary_layer_heights) == pytest.approx(0.3 * 0.0001, rel=1e-12)
    assert _auto_offsets(0.0025, 0.0001, 0.001, None, None)[-1] == pytest.approx(0.75 * 0.0001, rel=1e-12)
    with pytest.raises(ValueError, match="thin prisms"):
        Reactor.packed_bed(**(opts | {"shrink": 0.02}), boundary_layer="auto")
    with pytest.raises(ValueError, match="more than 10"):
        _auto_offsets(0.0025, 0.0004, 0.0005, 1e4, 1)


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"dimension": 2}, "3D"),
        ({"boundary_layer_layers": 4}, "manual"),
        ({"boundary_layer_growth": 1.1}, "manual"),
        ({"boundary_layer_first_height": 10e-6}, "manual"),
        ({"boundary_layer_schmidt": 1}, "together"),
        ({"boundary_layer_reynolds": 4}, "together"),
        ({"boundary_layer": False, "boundary_layer_reynolds": 10, "boundary_layer_schmidt": 1}, "together"),
        ({"boundary_layer_reynolds": 2, "boundary_layer_schmidt": 1}, "between"),
        ({"boundary_layer_reynolds": 1.1e4, "boundary_layer_schmidt": 1}, "between"),
        ({"boundary_layer_reynolds": 10, "boundary_layer_schmidt": -1}, "positive"),
        ({"boundary_layer_reynolds": 10, "boundary_layer_schmidt": np.nan}, "positive"),
    ],
)
def test_invalid_auto(opts, match):
    with pytest.raises(ValueError, match=match):
        Reactor.packed_bed(**(BED | {"boundary_layer": "auto"} | opts))
