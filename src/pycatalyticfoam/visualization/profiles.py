"""Area and signed mass-flux integrals on physical cross sections."""

import numpy as np

from .fields import field_values, label
from .mesh import array, finish, mesh_to_pyvista, pyplot


def plot_profile(
    result, fields, *, axis="x", average="area", fraction="mole", n_samples=40, save=None, show=True
):
    j = ("x", "y", "z").index(axis)
    if average not in ("area", "mass_flux") or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("use average='area' or 'mass_flux' and a positive n_samples")
    fields = [fields] if isinstance(fields, str) else list(fields)
    if not fields:
        raise ValueError("choose at least one profile field")
    data = {f: field_values(result, f, fraction) for f in fields}
    if average == "mass_flux":
        data["_flux"] = array(result.density) * array(result.velocity)[:, j]
    grid = mesh_to_pyvista(result.mesh, data)
    low, high = grid.points[:, j].min(), grid.points[:, j].max()
    xs = low + (high - low) * (np.arange(n_samples) + 0.5) / n_samples
    profiles = np.full((len(fields), len(xs)), np.nan)
    origin = np.array(grid.center)
    for k, x in enumerate(xs):
        origin[j] = x
        cut = grid.slice(normal=axis, origin=origin, generate_triangles=True)
        if not cut.n_cells:
            continue
        weights = cut.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
        if average == "mass_flux":
            weights = weights * cut.cell_data["_flux"]
        den = weights.sum()
        if abs(den) > np.finfo(float).eps * np.abs(weights).sum():
            profiles[:, k] = [np.dot(weights, cut.cell_data[f]) / den for f in fields]
    fig, axes = pyplot().subplots(len(fields), 1, sharex=True, squeeze=False, layout="constrained")
    for ax, name, y in zip(axes[:, 0], fields, profiles):
        ax.plot(xs, y)
        ax.set_ylabel(label(name, fraction))
    axes[-1, 0].set_xlabel(f"{axis} [m]")
    return finish(fig, show, save)
