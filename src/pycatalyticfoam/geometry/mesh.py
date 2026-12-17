"""Structured sweeps and finite-volume mesh diagnostics."""

import operator

import numpy as np

from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import polymesh_from_cell_shapes


def positive(value, name):
    if value is None or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def integer(value, name):
    try:
        n = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if isinstance(value, bool) or n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def subdivisions(lengths, mesh_size, cells):
    if (mesh_size is None) == (cells is None):
        raise ValueError("give exactly one of mesh_size (metres) and cells (counts)")
    if mesh_size is not None:
        h = positive(mesh_size, "mesh_size")
        return tuple(max(1, int(np.ceil(d / h))) for d in lengths)
    if len(cells) != len(lengths):
        raise ValueError(f"expected {len(lengths)} cell counts")
    return tuple(integer(n, "cell count") for n in cells)


def rectangular_section(y, z):
    """CCW quadrilaterals and four ordered boundary edge sets in the yz plane."""
    zz, yy = np.meshgrid(z, y, indexing="ij")
    pts = np.column_stack((yy.ravel(), zz.ravel()))
    ids = np.arange(len(pts)).reshape(zz.shape)
    polys = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], axis=-1).reshape(-1, 4)
    edges = [np.column_stack((v[:-1], v[1:])) for v in (ids[:, 0], ids[:, -1], ids[0], ids[-1])]
    return pts, polys, edges


def sweep(x, yz, polygons, edge_patches, device, dtype):
    """Sweep CCW first-order cross-section cells along +x; each edge sweeps a wall face."""
    stride = len(yz)
    points = np.column_stack((np.repeat(x, stride), np.tile(yz, (len(x), 1))))
    offsets = (np.arange(len(x) - 1) * stride)[:, None, None]
    blocks, inlet, outlet = [], [], []
    for polygon in polygons:
        base = polygon + offsets
        blocks.append(np.concatenate((base, base + stride), axis=2).reshape(-1, 2 * polygon.shape[1]))
        inlet.extend(polygon)
        outlet.extend(polygon + (len(x) - 1) * stride)
    patches = [("inlet", "patch", inlet), ("outlet", "patch", outlet)]
    for name, kind, edges in edge_patches:
        low = edges + offsets
        faces = np.concatenate((low, low[:, :, ::-1] + stride), axis=2).reshape(-1, 4)
        patches.append((name, kind, faces))
    data = polymesh_from_cell_shapes(points, blocks, patches, compact=True)
    if len(data[-1]) != len(patches):
        raise ValueError("unclassified swept boundary")
    return FvMesh(points, *data, device=device, dtype=dtype)


def mesh_quality(mesh):
    """Max face non-orthogonality [deg], relative skew, cell aspect ratio and minimum volume."""
    c, cf, normal, vol = (a.detach().cpu().numpy() for a in (mesh.C, mesh.Cf, mesh.nf, mesh.V))
    own, nei = mesh.owner_np, mesh.neighbour_np
    ni = len(nei)
    d = cf - c[own]
    line = d.copy()
    line[:ni] = c[nei] - c[own[:ni]]
    norm = np.linalg.norm(line, axis=1)
    dot = np.einsum("ij,ij->i", line, normal)
    angles = np.rad2deg(np.arccos(np.clip(dot / norm, -1, 1)))
    height = np.einsum("ij,ij->i", d, normal)
    intersect = normal * height[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        intersect[:ni] = line[:ni] * (height[:ni] / dot[:ni])[:, None]
    skew = np.linalg.norm(d - intersect, axis=1) / norm
    near = np.full(mesh.n_cells, np.inf)
    far = np.zeros(mesh.n_cells)
    np.minimum.at(near, own, height)
    np.maximum.at(far, own, np.linalg.norm(d, axis=1))
    np.minimum.at(near, nei, dot[:ni] - height[:ni])
    np.maximum.at(far, nei, np.linalg.norm(cf[:ni] - c[nei], axis=1))
    return {
        "max_non_orthogonality": float(angles.max()),
        "max_skewness": float(skew.max()),
        "max_aspect_ratio": float(
            np.max(np.divide(far, near, out=np.full_like(far, np.inf), where=near > 0))
        ),
        "min_volume": float(vol.min()),
    }
