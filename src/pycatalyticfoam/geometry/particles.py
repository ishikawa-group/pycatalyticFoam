"""Particle placements and CAD dimensions in metres."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .. import defaults
from .gmsh_mesh import CURVATURE_SAMPLES, particle_mesh
from .mesh import integer, positive


def _dimensions(dimension, axisymmetric, length, diameter, width, height, particle_diameter):
    if dimension not in (2, 3) or (axisymmetric and dimension != 2):
        raise ValueError("axisymmetry requires dimension=2")
    length = positive(length, "length")
    if diameter is not None:
        if width is not None or height is not None:
            raise ValueError("give diameter or rectangular width and height")
        diameter = positive(diameter, "diameter")
        width, height = diameter, diameter
    else:
        if axisymmetric:
            raise ValueError("an axisymmetric vessel requires diameter")
        width = positive(particle_diameter if width is None and dimension == 2 else width, "width")
        height = positive(height, "height")
    return np.array([length, width, height]), diameter


def _packing(count, low, high, circular, radius, rng, planar):
    """Random sequential insertion, falling back to a randomized subset of a close-packed lattice."""

    def inside(p):
        return not circular or np.linalg.norm(p[1:]) <= high[2] + radius * 1e-10

    d = 2 * radius
    pts = []
    for _ in range(max(500, 60 * count)):
        p = rng.uniform(low, high)
        if inside(p) and (not pts or np.all(np.linalg.norm(np.asarray(pts) - p, axis=1) >= d)):
            pts.append(p)
            if len(pts) == count:
                return np.array(pts)
    # Densest regular plane/space packing, clipped to the vessel.
    if planar:
        step = np.array([d, d, d * np.sqrt(3)])
        motif = np.array([[0, 0, 0], [0.5, 0, 0.5]])
    else:
        step = np.full(3, d * np.sqrt(2))
        motif = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    base = np.indices(np.ceil((high - low) / step + 1).astype(int)).reshape(3, -1).T
    for attempt in range(12):
        shift = np.zeros(3) if attempt == 0 else rng.random(3)
        if planar:
            shift[1] = 0
        pts = low + (base[:, None] + motif + shift).reshape(-1, 3) * step
        pts = pts[(pts <= high + d * 1e-10).all(axis=1)]
        if circular:
            pts = pts[np.linalg.norm(pts[:, 1:], axis=1) <= high[2] + d * 1e-10]
        if len(pts) >= count:
            return pts[rng.choice(len(pts), count, replace=False)]
    raise ValueError(
        f"could not fit {count} particles; supply feasible positions, increase porosity, or use "
        "placement='push_apart' (random centres pushed apart, which reaches denser beds)"
    )


def _push_apart(count, low, high, circular, spacing, rng, iterations=20000):
    """Random centres pushed apart pair by pair until every two are ``spacing`` apart (to 1e-4 of it).

    The draws are made in the axis order (y, z, x), so a seed always gives the same layout. In a tube
    the cross-section is sampled evenly over the disk of radius ``high[2]``; centres are clipped to [low, high] and
    pulled back onto that disk after every round.
    """
    order = [1, 2, 0]
    lo, hi = low[order], high[order]
    c = rng.uniform(lo, hi, size=(count, 3))
    if circular:
        half = hi[1]
        radial = half * np.sqrt(rng.uniform(0.0, 1.0, count))
        angle = rng.uniform(0.0, 2.0 * np.pi, count)
        c[:, 0] = radial * np.cos(angle)
        c[:, 1] = radial * np.sin(angle)
    for _ in range(iterations):
        offsets = c[:, None, :] - c[None, :, :]
        distances = np.linalg.norm(offsets, axis=2)
        np.fill_diagonal(distances, np.inf)
        shortfall = np.clip(spacing - distances, 0.0, None)
        if shortfall.max() < 1e-4 * spacing:
            break
        c = np.clip(c + 0.5 * np.sum((shortfall / distances)[:, :, None] * offsets, axis=1), lo, hi)
        if circular:
            radial = np.linalg.norm(c[:, :2], axis=1)
            outside = radial > half
            c[outside, :2] *= (half / radial[outside])[:, None]
    else:
        raise ValueError(
            f"{count} particles do not fit with these gaps ({iterations} push-apart rounds, shortfall "
            f"{shortfall.max():.3g} m left); lower n_particles, particle_gap or wall_gap, or widen bed_range"
        )
    return c[:, [2, 0, 1]]


def _nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be zero or positive")
    return value


def _layer_offsets(layers, first, growth):
    """Cumulative radial heights from a particle surface, in metres."""
    layers = integer(layers, "boundary_layer_layers")
    first = positive(first, "boundary_layer_first_height")
    growth = positive(growth, "boundary_layer_growth")
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = np.cumsum(first * np.power(growth, np.arange(layers)))
    if not np.isfinite(offsets[-1]) or np.any(np.diff(offsets) <= 0):
        raise ValueError("boundary layer heights must be finite and strictly increasing")
    return offsets


class _LayerUnavailable(ValueError):
    """A valid bed for which the automatic prism schedule is not feasible."""


def _auto_offsets(diameter, h, min_gap, reynolds, schmidt):
    """Uniform schedule for all particles. Dimensions and gaps are post-shrink, in metres."""
    # Reference schedule: 20 microns at 2.5 mm diameter, five layers at 1.2.
    # Keep the total thickness when reducing the first height. Changing both
    # moved the tetrahedron/prism interface and shifted NTU in the 34-sphere study.
    first = 0.008 * diameter
    total = min(_layer_offsets(5, first, 1.2)[-1], 0.30 * min_gap, 0.75 * h)
    if total <= 0:
        raise _LayerUnavailable("boundary_layer='auto' needs separated particles and walls")
    if reynolds is not None:
        # Wakao & Funazkri, Chem. Eng. Sci. 33 (1978), 1375-1384. Use only as a length scale.
        sh = 2 + 1.1 * reynolds**0.6 * schmidt ** (1 / 3)
        first = min(first, 0.1 * diameter / sh)

    # Prefer 1.2. Fit the total without exceeding 1.3, adding shells if needed.
    for layers in range(5, 11):
        if _layer_offsets(layers, first, 1.3)[-1] >= total:
            break
    else:
        raise _LayerUnavailable("boundary_layer='auto' needs more than 10 layers; choose a manual schedule")
    offsets = _layer_offsets(layers, first, 1.2)
    if offsets[-1] >= total:
        offsets *= total / offsets[-1]
    else:
        lo, hi = 1.2, 1.3
        for _ in range(45):
            mid = (lo + hi) / 2
            if _layer_offsets(layers, first, mid)[-1] < total:
                lo = mid
            else:
                hi = mid
        offsets = _layer_offsets(layers, first, lo)

    # Estimate the tangential size with the same curvature setting as Gmsh.
    # This is a pre-mesh guard, not a bound on the final cell aspect ratios.
    tangential = min(h, np.pi * (diameter + 2 * total) / CURVATURE_SAMPLES)
    if tangential > 80 * offsets[0]:
        raise _LayerUnavailable(
            "boundary_layer='auto' would require overly thin prisms; refine mesh_size, "
            "increase the gap or check a manual schedule"
        )
    return offsets


def _make(
    cls,
    *,
    packed,
    dimension,
    axisymmetric,
    length,
    diameter,
    width,
    height,
    particle_diameter,
    n_particles,
    particle_positions,
    porosity,
    seed,
    shrink,
    mesh_size,
    wedge_angle,
    device,
    dtype,
    bed_range=None,
    particle_gap=0.0,
    wall_gap=0.0,
    placement="insertion",
    offsets=None,
    auto=None,
    fallback=False,
):
    d = positive(particle_diameter, "particle_diameter")
    gap = _nonnegative(particle_gap, "particle_gap")
    wall = _nonnegative(wall_gap, "wall_gap")
    if placement not in ("insertion", "push_apart"):
        raise ValueError("placement must be 'insertion' or 'push_apart'")
    h = positive(mesh_size, "mesh_size")
    size, diameter = _dimensions(dimension, axisymmetric, length, diameter, width, height, d)
    if not 0 <= shrink < 1:
        raise ValueError("shrink must lie in [0, 1)")
    if axisymmetric and not 0 < wedge_angle < 45:
        raise ValueError("wedge_angle must lie between 0 and 45 degrees")
    layer_warning = None
    layered = offsets is not None or auto is not None
    if layered and dimension != 3:
        if not fallback:
            raise ValueError("boundary_layer requires a 3D packed bed")
        layer_warning = "boundary_layer requires a 3D packed bed"
        auto = None
        layered = False
    planar = dimension == 2 and not axisymmetric
    circular = diameter is not None and not planar
    if bed_range is None:
        x0, x1 = 0.0, size[0]
    else:
        x0, x1 = (float(v) for v in bed_range)
        if not (np.isfinite([x0, x1]).all() and 0 <= x0 < x1 <= size[0]):
            raise ValueError("bed_range must be (start, end) with 0 <= start < end <= length")
    # Porosity (requested and reported) refers to the bed region when bed_range is given, else to the vessel.
    if planar:
        solid, vessel = np.pi * (d / 2) ** 2, (x1 - x0) * size[2]
    else:
        solid = np.pi * d**3 / 6
        vessel = (x1 - x0) * (np.pi * (diameter / 2) ** 2 if circular else size[1] * size[2])

    n = None if n_particles is None else integer(n_particles, "n_particles")
    if particle_positions is not None:
        pts = np.asarray(particle_positions, dtype=float)
        if planar and pts.ndim == 2 and pts.shape[1] == 2:
            pts = np.insert(pts, 1, size[1] / 2, axis=1)
        if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
            raise ValueError("particle_positions must be finite (x,y,z) centres, or (x,z) in planar 2D")
        if n is not None and n != len(pts):
            raise ValueError("n_particles conflicts with particle_positions")
        n = len(pts)
    if porosity is not None:
        if not 0 < porosity < 1:
            raise ValueError("porosity must lie between zero and one")
        target = int(np.floor((1 - porosity) * vessel / solid + 0.5))
        if target < 1 or (n is not None and n != target):
            raise ValueError("porosity conflicts with particle count after rounding")
        n = target
    if n is None:
        if packed:
            raise ValueError("provide porosity, n_particles or particle_positions")
        n = 1

    origin = np.array([0.0, -size[1] / 2, -size[2] / 2]) if circular else np.zeros(3)
    low, high = origin + d / 2, origin + size - d / 2
    if planar:
        low[1] = high[1] = size[1] / 2
    if (high < low).any():
        raise ValueError("particle diameter exceeds vessel dimensions")
    # Where centres may lie: inside bed_range along x and wall_gap away from the side walls. The vessel bounds
    # (low, high) are kept apart for the contact checks below.
    place_low, place_high = low.copy(), high.copy()
    if bed_range is not None:
        place_low[0], place_high[0] = x0 + d / 2, x1 - d / 2
    side = [2] if planar else [1, 2]
    place_low[side] += wall
    place_high[side] -= wall
    if (place_high < place_low).any():
        raise ValueError("bed_range and wall_gap leave no room for a particle")
    if particle_positions is None:
        if packed:
            rng = np.random.default_rng(seed)
            if placement == "push_apart":
                pts = _push_apart(n, place_low, place_high, circular, d + gap, rng)
            else:
                pts = _packing(n, place_low, place_high, circular, (d + gap) / 2, rng, planar)
        else:
            pts = np.tile((low + high) / 2, (n, 1))
            pts[:, 0] = (np.arange(n) + 0.5) * size[0] / n
    tol = 1e-10 * d
    if (pts < low - tol).any() or (pts > high + tol).any():
        raise ValueError("particle centre is outside the admissible vessel bounds")
    if circular and (np.linalg.norm(pts[:, 1:], axis=1) > high[2] + tol).any():
        raise ValueError("particle crosses the tube wall")
    if axisymmetric and (np.abs(pts[:, 1:]) > tol).any():
        raise ValueError("axisymmetric spheres must be centred on the x axis")
    if bed_range is not None or wall > 0:
        loose = 1e-6 * d
        outside = (pts < place_low - loose).any() or (pts > place_high + loose).any()
        if circular:
            outside |= bool((np.linalg.norm(pts[:, 1:], axis=1) > place_high[2] + loose).any())
        if outside:
            raise ValueError("particle lies outside bed_range or closer than wall_gap to a side wall")
    if gap > 0 and len(pts) > 1:
        dist = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(dist, np.inf)
        if dist.min() < d + gap - 1e-4 * (d + gap):
            raise ValueError("particles are closer than particle_gap")
    eff = d * (1 - shrink)
    if layered:
        # Check actual clearances, including supplied centres, shrinkage, tube curvature and both ends.
        clearance = min(pts[:, 0].min(), size[0] - pts[:, 0].max())
        if circular:
            side_distance = diameter / 2 - np.linalg.norm(pts[:, 1:], axis=1).max()
        else:
            side_distance = min(pts[:, 1:].min(), (size[1:] - pts[:, 1:]).min())
        min_gap = min(clearance, side_distance) - eff / 2
    for i, p in enumerate(pts):
        dist = np.linalg.norm(pts[:i] - p, axis=1)
        if layered and i:
            min_gap = min(min_gap, dist.min() - eff)
        if (dist < d - tol).any() or (shrink == 0 and (dist <= d + tol).any()):
            raise ValueError(
                "overlapping or touching particles; separate centres or shrink contacting particles"
            )
    if shrink == 0:
        active = [0, 2] if planar else ([0] if circular else [0, 1, 2])
        if (
            (pts[:, active] <= low[active] + tol).any()
            or (pts[:, active] >= high[active] - tol).any()
            or (circular and (np.linalg.norm(pts[:, 1:], axis=1) >= high[2] - tol).any())
        ):
            raise ValueError("particle touches a vessel boundary; separate it or specify shrink")
    if auto is not None:
        try:
            offsets = _auto_offsets(eff, h, 0.0 if min_gap <= tol else min_gap, *auto)
        except _LayerUnavailable as exc:
            if not fallback:
                raise
            layer_warning = str(exc)
    if offsets is not None and np.min(np.diff(offsets, prepend=0.0)) <= np.spacing(size.max()):
        raise ValueError("boundary layer height is below the mesh coordinate resolution")
    if offsets is not None and 2 * offsets[-1] >= min_gap - tol:
        raise ValueError(
            f"boundary layer thickness {offsets[-1]:.6g} m must be less than half the smallest "
            f"particle or vessel gap ({min_gap:.6g} m)"
        )
    mesh = particle_mesh(
        size, diameter, pts, eff / 2, h, dimension, axisymmetric, wedge_angle, device, dtype, offsets
    )
    reactor = cls(
        mesh,
        dimension=dimension,
        axisymmetric=axisymmetric,
        particle_positions=pts.copy(),
        particle_diameter=d,
        effective_diameter=eff,
        porosity=1 - n * solid * (1 - shrink) ** (2 if planar else 3) / vessel,
    )
    if packed:
        reactor.boundary_layer_heights = (
            () if offsets is None else tuple(np.diff(offsets, prepend=0.0).tolist())
        )
    # Report fallback only after the same validation and meshing as boundary_layer=False succeeded.
    if layer_warning is not None:
        warnings.warn(f"{layer_warning}; meshing without layers", stacklevel=3)
    return reactor


def sphere(
    cls,
    *,
    dimension=3,
    axisymmetric=False,
    length,
    diameter=None,
    width=None,
    height=None,
    particle_diameter,
    n_particles=None,
    particle_positions=None,
    mesh_size,
    shrink=0.0,
    wedge_angle=5.0,
    device="cpu",
    dtype=torch.float64,
):
    """Resolve spheres in 3D or on the axis. Planar 2D circles represent cylinder cross-sections."""
    return _make(
        cls,
        packed=False,
        porosity=None,
        seed=None,
        dimension=dimension,
        axisymmetric=axisymmetric,
        length=length,
        diameter=diameter,
        width=width,
        height=height,
        particle_diameter=particle_diameter,
        n_particles=n_particles,
        particle_positions=particle_positions,
        mesh_size=mesh_size,
        shrink=shrink,
        wedge_angle=wedge_angle,
        device=device,
        dtype=dtype,
    )


def packed_bed(
    cls,
    *,
    dimension=3,
    length,
    diameter=None,
    width=None,
    height=None,
    particle_diameter,
    porosity=None,
    n_particles=None,
    particle_positions=None,
    seed=None,
    mesh_size,
    shrink=0.02,
    bed_range=None,
    particle_gap=0.0,
    wall_gap=0.0,
    placement="insertion",
    boundary_layer=defaults._ACTIVE.boundary_layer,
    boundary_layer_layers=5,
    boundary_layer_first_height=20e-6,
    boundary_layer_growth=1.2,
    boundary_layer_reynolds=None,
    boundary_layer_schmidt=None,
    device="cpu",
    dtype=torch.float64,
):
    """Resolved bed; porosity targets the nominal particles before contact shrinkage.

    bed_range: (start, end) along x [m] that holds the whole particles (default: the whole vessel). porosity, given
    or reported, then refers to this region.
    particle_gap: smallest gap between two particle surfaces [m]; wall_gap: smallest gap between a particle and a
    side wall (tube wall, or the y/z walls; only z in planar 2D). Both use the nominal diameter and are met to 1e-4
    of (particle_diameter + particle_gap) between particles; given particle_positions are checked against them.
    placement: "insertion" (random sequential insertion, falling back to a close-packed lattice) or "push_apart"
    (random centres pushed apart until the gaps are met; the same seed and sizes always give the same layout).
    boundary_layer: 3D radial prisms on all particles. The layer count, first height [m]
    and successive height ratio are used only when enabled. Total thickness must be less than half
    the smallest actual gap to another particle, the side wall or an end, after shrinkage.
    False disables layers. None (the default) tries the automatic schedule and warns when a valid bed is
    meshed without layers (2D, insufficient clearance, more than ten layers or overly thin prisms).
    The same contact checks as for False apply, including particle and wall contact at shrink=0.
    Set True for the manual schedule or "auto" for a strict geometry-based schedule (initial target 0.008
    times the effective diameter). In auto mode, optionally supply both boundary_layer_reynolds
    (superficial velocity and effective diameter) and boundary_layer_schmidt (species of interest)
    to limit the first height to 0.1 times diameter/Sh (3 <= Re <= 10000). Auto uses 5 to 10 layers
    with a growth ratio of 1.2 to 1.3, caps total thickness at 30% of the smallest gap and 75%
    of mesh_size, and rejects very thin prisms. No gas properties are inferred at mesh time.
    The resulting boundary_layer_heights tuple lists radial widths [m] from wall to core, or () if off.
    """
    fallback = boundary_layer is None
    if fallback:
        boundary_layer = "auto"
    if not isinstance(boundary_layer, bool) and not (
        isinstance(boundary_layer, str) and boundary_layer == "auto"
    ):
        raise TypeError("boundary_layer must be a boolean, 'auto' or None")
    offsets = None
    auto = None
    if boundary_layer_reynolds is not None or boundary_layer_schmidt is not None:
        if boundary_layer != "auto" or boundary_layer_reynolds is None or boundary_layer_schmidt is None:
            raise ValueError("supply Reynolds and Schmidt together with boundary_layer='auto'")
        boundary_layer_reynolds = positive(boundary_layer_reynolds, "boundary_layer_reynolds")
        boundary_layer_schmidt = positive(boundary_layer_schmidt, "boundary_layer_schmidt")
        if not 3 <= boundary_layer_reynolds <= 1e4:
            raise ValueError("boundary_layer_reynolds must be between 3 and 10000 for the Sh correlation")
    if boundary_layer == "auto":
        if (boundary_layer_layers, boundary_layer_first_height, boundary_layer_growth) != (5, 20e-6, 1.2):
            raise ValueError("manual layer parameters cannot be combined with boundary_layer='auto'")
        auto = (boundary_layer_reynolds, boundary_layer_schmidt)
    elif boundary_layer:
        offsets = _layer_offsets(boundary_layer_layers, boundary_layer_first_height, boundary_layer_growth)
    return _make(
        cls,
        packed=True,
        axisymmetric=False,
        dimension=dimension,
        length=length,
        diameter=diameter,
        width=width,
        height=height,
        particle_diameter=particle_diameter,
        n_particles=n_particles,
        particle_positions=particle_positions,
        mesh_size=mesh_size,
        porosity=porosity,
        seed=seed,
        shrink=shrink,
        wedge_angle=0.0,
        device=device,
        dtype=dtype,
        bed_range=bed_range,
        particle_gap=particle_gap,
        wall_gap=wall_gap,
        placement=placement,
        offsets=offsets,
        auto=auto,
        fallback=fallback,
    )
