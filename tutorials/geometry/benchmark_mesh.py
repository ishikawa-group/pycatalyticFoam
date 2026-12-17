"""Time topology and FV geometry separately. Run from the repository root."""

import argparse
from inspect import signature
from time import perf_counter

import numpy as np
import torch

from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import block_mesh, polymesh_from_cell_shapes


def timed_mesh(size=None):
    # Also runs against the original generator, which always produced a list.
    compact = {"compact": True} if "compact" in signature(polymesh_from_cell_shapes).parameters else {}
    if size is None:
        start = perf_counter()
        data = block_mesh("tutorials/case/system/blockMeshDict", **compact)
    else:
        nx, ny, nz = size
        z, y, x = np.indices((nz + 1, ny + 1, nx + 1))
        points = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
        labels = np.arange(len(points)).reshape(x.shape)
        corners = [(0, 0), (0, 1), (1, 1), (1, 0)]
        cells = np.stack(
            [labels[k : k + nz, j : j + ny, i : i + nx].ravel() for k in (0, 1) for j, i in corners], axis=1
        )
        start = perf_counter()
        data = (points, *polymesh_from_cell_shapes(points, cells, [], ("walls", "wall"), **compact))
    topology = perf_counter() - start
    start = perf_counter()
    mesh = FvMesh(*data)
    print(f"{mesh.n_cells:,} cells  topology {topology:.3f} s  FV {perf_counter() - start:.3f} s", flush=True)
    return mesh, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    timed_mesh(args.size)
