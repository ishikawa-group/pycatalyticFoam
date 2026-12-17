"""Disconnected fluid channels with a common inlet and outlet."""

import numpy as np
import torch

from .mesh import integer, positive, rectangular_section, subdivisions, sweep


def monolith(
    cls,
    *,
    dimension=3,
    length,
    n_channels=(1, 1),
    channel_width,
    wall_thickness,
    mesh_size=None,
    cells=None,
    device="cpu",
    dtype=torch.float64,
):
    """Square passages; n_channels indexes (y,z). A planar slice has one row in y."""
    w, length = positive(channel_width, "channel_width"), positive(length, "length")
    pitch = w + positive(wall_thickness, "wall_thickness")
    ny, nz = (integer(n, "n_channels") for n in n_channels)
    if dimension not in (2, 3) or (dimension == 2 and ny != 1):
        raise ValueError("use n_channels=(1, nz) for a planar monolith")
    nx, nc = subdivisions((length, w), mesh_size, cells)
    u = np.linspace(0, w, nc + 1)
    yz, quad, sides = rectangular_section([0, w] if dimension == 2 else u, u)
    points, polygons, edges, empty, channels = [], [], [], [], {}
    for j in range(ny):
        for k in range(nz):
            offset = len(yz) * len(points)
            tag = f"channel_{j}_{k}"
            channels[j, k] = tag
            points.append(yz + [j * pitch, k * pitch])
            polygons.append(quad + offset)
            walls = sides
            if dimension == 2:
                empty.extend(s + offset for s in sides[:2])
                walls = sides[2:]
            edges.append((tag, "wall", np.concatenate(walls) + offset))
    if empty:
        edges.append(("frontAndBack", "empty", np.concatenate(empty)))
    mesh = sweep(
        np.linspace(0, length, nx + 1),
        np.concatenate(points),
        [np.concatenate(polygons)],
        edges,
        device,
        dtype,
    )
    return cls(mesh, dimension=dimension, channels=channels)
