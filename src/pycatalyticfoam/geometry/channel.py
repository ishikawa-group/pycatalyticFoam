"""Parallel plates or a rectangular duct, with optional axial block subdivisions."""

import numpy as np
import torch

from pyopenfoam.meshgen import HEX_FACES, block_fv_mesh

from .mesh import integer, positive, subdivisions


def channel(
    cls,
    *,
    dimension=2,
    length,
    height,
    width=None,
    mesh_size=None,
    cells=None,
    axial_sections=None,
    device="cpu",
    dtype=torch.float64,
):
    """Structured channel. cells=(nx, nz[, ny]); axial_sections contains (length, nx) pairs."""
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    length, height = positive(length, "length"), positive(height, "height")
    width = positive(height if width is None else width, "width")
    counts = subdivisions((length, height) if dimension == 2 else (length, height, width), mesh_size, cells)
    nx, nz, ny = (*counts, 1) if dimension == 2 else counts
    sections = (
        [(length, nx)]
        if axial_sections is None
        else [(positive(d, "section length"), integer(n, "section count")) for d, n in axial_sections]
    )
    if not np.isclose(sum(d for d, _ in sections), length, rtol=1e-12, atol=0):
        raise ValueError("axial section lengths must sum to length")
    if cells is not None and sum(n for _, n in sections) != nx:
        raise ValueError("axial section cell counts must sum to cells[0]")
    vertices, blocks, sides = [], [], []
    # The same trilinear interpolation and numbering as a hand-written blockMeshDict.
    for x in np.r_[0.0, np.cumsum([d for d, _ in sections])]:
        vertices.extend([(x, 0, 0), (x, width, 0), (x, 0, height), (x, width, height)])
    for i, (_, n) in enumerate(sections):
        v = (4 * i + np.array([0, 4, 5, 1, 2, 6, 7, 3])).tolist()
        blocks.extend(["hex", v, (n, ny, nz), "simpleGrading", (1, 1, 1)])
        sides.append([[v[j] for j in face] for face in HEX_FACES])
    walls = [s[k] for k in (5, 4) for s in sides]
    front_back = [s[k] for s in sides for k in (2, 3)]
    boundary = {
        "walls": {"type": "wall", "faces": walls if dimension == 2 else walls + front_back},
        "inlet": {"type": "patch", "faces": [sides[0][0]]},
        "outlet": {"type": "patch", "faces": [sides[-1][1]]},
    }
    if dimension == 2:
        boundary["frontAndBack"] = {"type": "empty", "faces": front_back}
    mesh = block_fv_mesh({"vertices": vertices, "blocks": blocks, "boundary": boundary}, device, dtype)
    return cls(mesh, dimension=dimension)
