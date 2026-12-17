"""Cell fields, plane cuts, surface coverage and net surface reaction rates."""

import numpy as np
import torch

from .mesh import (
    array,
    canvas,
    finish,
    mesh_to_pyvista,
    patch_surface,
    plane,
    plotter,
    polygons,
    pyplot,
    segments,
)

FIELD_NAMES = {"velocity": "U", "pressure": "p", "temperature": "T", "density": "rho"}
UNITS = {"velocity": "m/s", "pressure": "Pa", "temperature": "K", "density": "kg/m³"}


def field_values(result, field, fraction):
    if fraction not in ("mass", "mole"):
        raise ValueError("fraction must be 'mass' or 'mole'")
    if field in FIELD_NAMES:
        data = array(getattr(result, field))
        return np.linalg.norm(data, axis=1) if field == "velocity" else data
    method = result.mass_fraction if fraction == "mass" else result.mole_fraction
    return array(method(field))


def label(field, fraction):
    return f"{field} [{UNITS[field]}]" if field in UNITS else f"{field} ({fraction} fraction)"


def cell_plot(mesh, values, title, *, show, clim=None):
    layer = plane(mesh)
    if layer:
        from matplotlib.collections import PolyCollection

        obj, ax = canvas(mesh)
        artist = PolyCollection(polygons(mesh, layer), array=values[mesh.owner_np[layer[1]]], cmap="viridis")
        if clim is not None:
            artist.set_clim(*clim)
        ax.add_collection(artist)
        obj.colorbar(artist, ax=ax, label=title, shrink=0.8)
    else:
        obj = plotter(show)
        grid = mesh_to_pyvista(mesh, {title: values})
        obj.add_mesh(grid, scalars=title, clim=clim)
    return obj


def plot(result, field, *, fraction="mass", save=None, show=True):
    values = field_values(result, field, fraction)
    return finish(cell_plot(result.mesh, values, label(field, fraction), show=show), show, save)


def plot_slice(result, field="velocity", *, normal="x", origin=None, fraction="mass", save=None, show=True):
    values = field_values(result, field, fraction)
    name = label(field, fraction)
    grid = mesh_to_pyvista(result.mesh, {name: values})
    direction = np.eye(3)[("x", "y", "z").index(normal)] if isinstance(normal, str) else np.asarray(normal)
    if direction.shape != (3,) or not np.isfinite(direction).all() or not np.linalg.norm(direction):
        raise ValueError("normal must be a nonzero 3-vector or an axis name")
    direction = direction / np.linalg.norm(direction)
    cut = grid.slice(normal=direction, origin=origin)
    if not cut.n_cells:
        raise ValueError("slice does not intersect the fluid mesh")
    layer = plane(result.mesh)
    if layer and np.linalg.norm(direction[layer[0]]) < 1e-12:
        from matplotlib.collections import PolyCollection

        obj, ax = canvas(result.mesh)
        polys = [cell.points[:, layer[0]] for cell in cut.cell]
        artist = PolyCollection(polys, array=cut.cell_data[name], cmap="viridis")
        ax.add_collection(artist)
        obj.colorbar(artist, ax=ax, label=name)
    elif layer:
        axes = layer[0]
        thickness = next(i for i in range(3) if i not in axes)
        line = cut.slice(normal=np.eye(3)[thickness], origin=grid.center)
        if not line.n_cells:
            raise ValueError("slice does not intersect the computation midplane")
        axis = axes[np.ptp(line.points[:, axes], axis=0).argmax()]
        intervals = [cell.points[:, axis] for cell in line.cell]
        obj, ax = pyplot().subplots(layout="constrained")
        ax.hlines(line.cell_data[name], [x.min() for x in intervals], [x.max() for x in intervals])
        ax.set(xlabel=f"{'xyz'[axis]} [m]", ylabel=name)
    else:
        obj = plotter(show)
        obj.add_mesh(cut, scalars=name)
        obj.view_vector(direction)
    return finish(obj, show, save)


def _walls(result, patch):
    walls = result.solver.pm.catalytic_walls
    if not walls or (patch is not None and patch not in walls):
        raise ValueError("choose a catalytic wall with surface data")
    return [patch] if patch is not None else walls


def surface_plot(result, walls, values, title, save, show):
    mesh = result.mesh
    layer = plane(mesh)
    vals = np.concatenate(values)
    if layer:
        from matplotlib.collections import LineCollection

        obj, ax = canvas(mesh)
        lines = [edge for wall in walls for edge in segments(mesh, mesh.patch(wall), layer[0])]
        artist = LineCollection(lines, array=vals, cmap="viridis", linewidths=4)
        ax.add_collection(artist)
        obj.colorbar(artist, ax=ax, label=title)
    else:
        obj = plotter(show)
        for wall, v in zip(walls, values):
            surf = patch_surface(mesh, mesh.patch(wall))
            surf.cell_data[title] = v
            obj.add_mesh(surf, scalars=title, clim=(vals.min(), vals.max()))
    return finish(obj, show, save)


def plot_coverage(result, name, *, patch=None, save=None, show=True):
    walls = _walls(result, patch)
    return surface_plot(result, walls, [array(result.coverage(name, w)) for w in walls], name, save, show)


def plot_rate(result, reaction, *, patch=None, save=None, show=True):
    """Net reaction rate per active surface area at the reference site density (zero-based reaction index)."""
    from pyopensmoke.constants import R_J_KMOL

    s = result.solver
    walls = _walls(result, patch)
    values = []
    for w in walls:
        if w in getattr(s, "_geometry_secondary_mechanisms", ()):
            raise NotImplementedError(
                "plot_rate requires access to the solver's patch-specific surface state"
            )
        t, p = (f.patch_field(w).value for f in (s.T, s.p))
        y = torch.stack([f.patch_field(w).value for f in s.Y], dim=1)
        x, _ = s.gas.mole_fractions_from_mass(y)
        c = x * (p / (R_J_KMOL * t))[:, None]
        z = torch.stack([result.coverage(n, w) for n in s.surface.site_species_names], dim=1)
        gamma = s.surface.site_density.expand(len(t), -1)
        rates = s.surface.reaction_rates(t, p, c, z, gamma)
        if not isinstance(reaction, int) or not 0 <= reaction < rates.shape[1]:
            raise ValueError(f"reaction must be an index in [0, {rates.shape[1]})")
        values.append(array(rates[:, reaction]))
    return surface_plot(result, walls, values, f"Reaction {reaction} [kmol/(m² s)]", save, show)
