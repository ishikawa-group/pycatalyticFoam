"""Optional visualization of reactor geometry and solver results."""

from .animation import animate
from .fields import plot, plot_coverage, plot_rate, plot_slice
from .flow import plot_streamlines, plot_vectors
from .history import plot_history
from .mesh import mesh_to_pyvista
from .profiles import plot_profile

__all__ = [
    "animate",
    "mesh_to_pyvista",
    "plot",
    "plot_coverage",
    "plot_history",
    "plot_profile",
    "plot_rate",
    "plot_slice",
    "plot_streamlines",
    "plot_vectors",
]
