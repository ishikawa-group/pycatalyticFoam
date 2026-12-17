"""Print resolved-fluid volume, closure and mesh quality on CPU."""

from time import perf_counter

import numpy as np
import torch

from pycatalyticfoam import Reactor


def cases():
    common = {"length": 0.012, "diameter": 0.004, "particle_diameter": 0.001, "mesh_size": 0.00045}
    yield "sphere", lambda: Reactor.sphere(**common, n_particles=4), np.pi * 0.002**2 * 0.012
    yield "bed", lambda: Reactor.packed_bed(**common, n_particles=12, seed=42), np.pi * 0.002**2 * 0.012
    yield (
        "dense_bed",
        lambda: Reactor.packed_bed(
            length=0.006,
            width=0.004,
            height=0.004,
            particle_diameter=0.001,
            porosity=0.5,
            mesh_size=0.0004,
            seed=42,
        ),
        0.006 * 0.004**2,
    )
    yield (
        "monolith",
        lambda: Reactor.monolith(
            length=0.012, n_channels=(3, 2), channel_width=0.001, wall_thickness=0.0002, mesh_size=0.00025
        ),
        6 * 0.001**2 * 0.012,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, make, vessel in cases():
        start = perf_counter()
        r = make()
        elapsed = perf_counter() - start
        m = r.mesh
        exact = vessel * (1 if r.porosity is None else r.porosity)
        closure = torch.zeros_like(m.C).index_add_(0, m.owner, m.Sf)
        closure.index_add_(0, m.neighbour, -m.Sf[: m.n_internal_faces])
        print(
            name,
            m.n_cells,
            f"{elapsed:.3f}s V={float(m.V.sum()):.10g} Vexact={exact:.10g} "
            f"error={100 * (float(m.V.sum()) / exact - 1):+.4f}% closure={float(closure.norm(dim=1).max()):.3g}",
            r.mesh_quality(),
        )
