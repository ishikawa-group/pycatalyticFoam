"""One-cell axisymmetric wedge and circular structured O-grid."""

import numpy as np
import torch

from .mesh import positive, rectangular_section, subdivisions, sweep


def tube(
    cls,
    *,
    dimension=2,
    axisymmetric=None,
    length,
    diameter,
    mesh_size=None,
    cells=None,
    wedge_angle=5.0,
    half=False,
    device="cpu",
    dtype=torch.float64,
):
    """Round tube. cells=(axial, radial); half=True cuts the 3D O-grid on a symmetryPlane."""
    if dimension not in (2, 3) or (axisymmetric is not None and axisymmetric != (dimension == 2)):
        raise ValueError("use dimension=2 for an axisymmetric tube or dimension=3 for a full tube")
    if half and dimension != 3:
        raise ValueError("half requires a 3D tube")
    r, length = positive(diameter, "diameter") / 2, positive(length, "length")
    nx, nr = subdivisions((length, r), mesh_size, cells)
    if dimension == 2:
        if not 0 < wedge_angle < 45:
            raise ValueError("wedge_angle must lie between 0 and 45 degrees")
        a = np.deg2rad(wedge_angle / 2)
        radii = np.arange(1, nr + 1) * (r / nr)
        pairs = np.arange(1, 2 * nr + 1).reshape(-1, 2)
        yz = np.vstack(
            (
                [0.0, 0.0],
                np.column_stack(
                    (np.outer(radii, [np.sin(a), -np.sin(a)]).ravel(), np.repeat(radii * np.cos(a), 2))
                ),
            )
        )
        polygons = [np.array([[0, *pairs[0]]])]
        if nr > 1:
            polygons.append(np.column_stack((pairs[:-1, 0], pairs[1:, 0], pairs[1:, 1], pairs[:-1, 1])))
        edges = [("walls", "wall", pairs[-1:])]
        for j in (0, 1):
            ids = np.r_[0, pairs[:, j]]
            edges.append((f"wedge{j}", "wedge", np.column_stack((ids[:-1], ids[1:]))))
    else:
        z = np.linspace(-1, 1, 2 * nr + 1)
        yz, poly, sides = rectangular_section(z[nr:] if half else z, z)
        # Square core and four annular sectors. Angular spacing is uniform on the pipe wall.
        level = np.abs(yz).max(axis=1)
        outer = level > 0.5
        u, v = (yz[outer] / level[outer, None]).T
        angle = np.where(np.abs(u) >= np.abs(v), np.where(u > 0, v, 4 - v), np.where(v > 0, 2 - u, 6 + u)) * (
            np.pi / 4
        )
        t = 2 * level[outer, None] - 1
        yz[outer] = (1 - t) * 0.5 * np.column_stack((u, v)) + t * np.column_stack(
            (np.cos(angle), np.sin(angle))
        )
        yz *= r
        polygons = [poly]
        edges = [("walls", "wall", np.concatenate(sides[1:] if half else sides))]
        if half:
            edges.append(("midplane", "symmetryPlane", sides[0]))
    mesh = sweep(np.linspace(0, length, nx + 1), yz, polygons, edges, device, dtype)
    return cls(mesh, dimension=dimension, axisymmetric=dimension == 2)
