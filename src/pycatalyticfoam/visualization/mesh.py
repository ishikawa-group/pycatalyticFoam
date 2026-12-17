"""In-memory VTK topology, planar projection and common rendering functions."""

import os
import sys
from pathlib import Path

import numpy as np

from pyopenfoam.vtk import polyhedron_faces


def pyvista():
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("3D visualization requires pip install 'pycatalyticfoam[viz]'") from exc
    return pv


def pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plotting requires pip install 'pycatalyticfoam[viz]'") from exc
    return plt


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def mesh_to_pyvista(mesh, cell_data=None):
    """Convert any FvMesh to one VTK_POLYHEDRON per FV cell, retaining cell order."""
    pv = pyvista()
    stream = []
    for faces in polyhedron_faces(mesh):
        stream.extend((1 + sum(1 + len(f) for f in faces), len(faces)))
        for face in faces:
            stream.append(len(face))
            stream.extend(face)
    grid = pv.UnstructuredGrid(
        np.asarray(stream), np.full(mesh.n_cells, pv.CellType.POLYHEDRON, np.uint8), mesh.points_np
    )
    for name, values in (cell_data or {}).items():
        grid.cell_data[name] = array(values)
    return grid


def patch_surface(mesh, patch):
    pv = pyvista()
    faces = mesh.faces_np[patch.slice]
    stream = np.concatenate([np.r_[len(face), face] for face in faces])
    return pv.PolyData(mesh.points_np, faces=stream)


def plane(mesh):
    """Return axes and one projected face per cell for a one-layer planar/wedge mesh."""
    for p in mesh.patches:
        if p.size and (p.is_empty or p.type == "wedge"):
            normals = array(mesh.nf[p.slice])
            k = np.abs(normals).mean(0).argmax()
            axes = [i for i in range(3) if i != k]
            sel = np.arange(p.start, p.start + p.size)
            if p.is_empty and np.any(normals[:, k] > 0.5):
                sel = sel[normals[:, k] > 0.5]
            cells = mesh.owner_np[sel]
            if len(np.unique(cells)) == len(cells) == mesh.n_cells:
                return axes, sel
    return None


def canvas(mesh):
    plt = pyplot()
    axes, _ = plane(mesh)
    span = np.ptp(mesh.points_np[:, axes], axis=0)
    height = np.clip(1.7 + 4.5 * span[1] / span[0], 2.4, 6)
    fig, ax = plt.subplots(figsize=(6.8, height), layout="constrained")
    ax.set(xlabel=f"{'xyz'[axes[0]]} [m]", ylabel=f"{'xyz'[axes[1]]} [m]", aspect="equal")
    ax.update_datalim(mesh.points_np[:, axes])
    ax.autoscale_view()
    return fig, ax


def polygons(mesh, layer):
    axes, faces = layer
    points = mesh.points_np[:, axes]
    return [points[mesh.faces_np[i]] for i in faces]


def segments(mesh, patch, axes):
    """In-plane cross-section of each thickness-spanning boundary face."""
    lines = []
    points = mesh.points_np[:, axes]
    for face in mesh.faces_np[patch.slice]:
        xy = points[face]
        axis = np.ptp(xy, axis=0).argmax()
        lines.append(xy[[xy[:, axis].argmin(), xy[:, axis].argmax()]])
    return lines


def plotter(show):
    pv = pyvista()
    off_screen = not show or pv.OFF_SCREEN
    scene = pv.Plotter(off_screen=off_screen)
    # Cocoa's VTK factory currently ignores VTK_DEFAULT_OPENGL_WINDOW. Honour an
    # explicit OSMesa selection for headless macOS builds that include this backend.
    if (
        off_screen
        and sys.platform == "darwin"
        and os.getenv("VTK_DEFAULT_OPENGL_WINDOW") == "vtkOSOpenGLRenderWindow"
    ):
        from vtkmodules.vtkRenderingOpenGL2 import vtkOSOpenGLRenderWindow

        old = scene.render_window
        if not old.IsA("vtkOSOpenGLRenderWindow"):
            window = vtkOSOpenGLRenderWindow()
            window.SetOffScreenRendering(True)
            window.SetMultiSamples(old.GetMultiSamples())
            window.SetSize(*old.GetSize())
            window.SetNumberOfLayers(old.GetNumberOfLayers())
            for renderer in list(old.GetRenderers()):
                old.RemoveRenderer(renderer)
                window.AddRenderer(renderer)
            scene.ren_win = window
            scene.iren.set_render_window(window)
    return scene


def finish(obj, show, save):
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "savefig"):
        if save is not None:
            obj.savefig(save, dpi=150)
        if show:
            pyplot().show()
    elif show:
        obj.show(screenshot=str(save) if save else None, auto_close=False)
    elif save is not None:
        obj.show(screenshot=str(save), auto_close=False, interactive=False)
    return obj
