"""Velocity glyphs and streamlines seeded just inside inlet faces."""

import numpy as np

from .mesh import array, canvas, finish, mesh_to_pyvista, plane, plotter, pyvista


def plot_vectors(result, *, stride=1, scale=None, save=None, show=True):
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    mesh = result.mesh
    centres = array(mesh.C)[::stride]
    velocity = array(result.velocity)[::stride]
    layer = plane(mesh)
    if layer:
        axes = layer[0]
        obj, ax = canvas(mesh)
        ax.quiver(
            *centres[:, axes].T,
            *velocity[:, axes].T,
            angles="xy",
            scale_units="xy",
            scale=None if scale is None else 1 / scale,
        )
    else:
        obj = plotter(show)
        points = pyvista().PolyData(centres)
        points.point_data["U"] = velocity
        factor = (
            scale
            if scale is not None
            else 0.7 * np.cbrt(float(mesh.V.mean())) / max(np.linalg.norm(velocity, axis=1).max(), 1e-30)
        )
        arrows = points.glyph(orient="U", scale="U", factor=factor)
        obj.add_mesh(arrows, color="#2878ad")
    return finish(obj, show, save)


def plot_streamlines(result, *, inlet="inlet", seeds=None, max_seeds=80, save=None, show=True):
    m = result.mesh
    if seeds is None:
        p = m.patch(inlet)
        if max_seeds < 1:
            raise ValueError("max_seeds must be positive")
        ids = np.linspace(p.start, p.start + p.size - 1, min(p.size, max_seeds), dtype=int)
        # Numerical seeds must be inside the starting cells, including on a curved inlet.
        seeds = 0.99 * array(m.Cf)[ids] + 0.01 * array(m.C)[m.owner_np[ids]]
    seeds = np.asarray(seeds, dtype=float)
    if seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds):
        raise ValueError("seeds must contain (x,y,z) coordinates")
    pv = pyvista()
    grid = mesh_to_pyvista(m, {"U": result.velocity}).cell_data_to_point_data()
    lines = grid.streamlines_from_source(pv.PolyData(seeds), vectors="U", integration_direction="forward")
    if not lines.n_lines:
        raise ValueError("no streamlines; check inlet velocity and seed positions")
    layer = plane(m)
    if layer:
        from matplotlib.collections import LineCollection

        obj, ax = canvas(m)
        paths, pos = [], 0
        conn = lines.lines
        while pos < len(conn):
            n = conn[pos]
            paths.append(lines.points[conn[pos + 1 : pos + n + 1]][:, layer[0]])
            pos += n + 1
        ax.add_collection(LineCollection(paths, colors="#2878ad", linewidths=1.5))
    else:
        obj = plotter(show)
        obj.add_mesh(grid.outline(), color="#75818a")
        obj.add_mesh(lines, scalars="U", line_width=3, scalar_bar_args={"title": "Speed [m/s]"})
    return finish(obj, show, save)
