"""Animate numeric OpenFOAM time directories without modifying the live solver."""

from pathlib import Path

import numpy as np
import torch

from pyopenfoam.fields import read_vol_field

from .fields import FIELD_NAMES, cell_plot, label
from .mesh import array, finish, mesh_to_pyvista, plane, plotter, pyplot


def _snapshot(result, folder, field, fraction):
    def read(name):
        path = folder / name
        if not path.is_file() and name in result.solver.species:
            path = folder / "Ydefault"
        return read_vol_field(path, result.mesh).internal

    if field in FIELD_NAMES:
        data = array(read(FIELD_NAMES[field]))
        return np.linalg.norm(data, axis=1) if field == "velocity" else data
    idx = result.solver.species.index(field)
    if fraction == "mass":
        return array(read(field))
    y = torch.stack([read(n) for n in result.solver.species], dim=1)
    return array(result.solver.gas.mole_fractions_from_mass(y)[0][:, idx])


def animate(result, field="temperature", *, directory=None, fraction="mass", fps=8, save=None, show=True):
    """Return a Figure with a player; save GIF (Pillow), MP4 (FFmpeg) or the final frame (PNG)."""
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    if fraction not in ("mass", "mole") or not np.isfinite(fps) or fps <= 0:
        raise ValueError("use a positive fps and mass or mole fractions")
    root = Path(result.solver.output_dir if directory is None else directory)
    folders = []
    for path in root.iterdir():
        try:
            time = float(path.name)
        except ValueError:
            continue
        if path.is_dir() and np.isfinite(time):
            folders.append((time, path))
    folders.sort()
    if not folders:
        raise ValueError(f"no numeric time directories in {root}")
    title = label(field, fraction)
    mesh = result.mesh
    # One common scale across all frames. Keep only the current field in memory.
    lo, hi = np.inf, -np.inf
    for _, path in folders:
        vals = _snapshot(result, path, field, fraction)
        lo, hi = min(lo, vals.min()), max(hi, vals.max())
    first = _snapshot(result, folders[0][1], field, fraction)
    layer = plane(mesh)
    if layer:
        fig = cell_plot(mesh, first, title, show=False, clim=(lo, hi))
        ax = fig.axes[0]
        artist = ax.collections[0]

        def update(values):
            artist.set_array(values[mesh.owner_np[layer[1]]])
    else:
        scene = plotter(False)
        grid = mesh_to_pyvista(mesh, {title: first})
        scene.add_mesh(grid, scalars=title, clim=(lo, hi))
        scene.show(auto_close=False, interactive=False)
        fig, ax = pyplot().subplots(layout="constrained")
        ax.axis("off")
        artist = ax.imshow(scene.screenshot())
        fig.canvas.mpl_connect("close_event", lambda event: scene.close())

        def update(values):
            grid.cell_data[title][:] = values
            scene.render()
            artist.set_data(scene.screenshot())

    def draw(index):
        time, path = folders[index]
        update(_snapshot(result, path, field, fraction))
        ax.set_title(f"t = {time:g} s")
        return (artist,)

    player = FuncAnimation(
        fig, draw, frames=len(folders), interval=1000 / fps, repeat=True, cache_frame_data=False
    )
    fig.reactor_animation = player  # Keep the timer alive for the lifetime of the Figure.
    fig.canvas.draw()
    if save is not None:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix == ".png":
            draw(len(folders) - 1)
            fig.savefig(path)
        elif suffix in (".gif", ".mp4"):
            writer = PillowWriter if suffix == ".gif" else FFMpegWriter
            if not writer.isAvailable():
                raise ImportError("MP4 animation requires the ffmpeg executable on PATH")
            player.save(path, writer=writer(fps=fps))
        else:
            raise ValueError("animation save path must end in .gif, .mp4 or .png")
    return finish(fig, show, None)
