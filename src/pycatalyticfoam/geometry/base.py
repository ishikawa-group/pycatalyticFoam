"""Reactor geometry, boundary roles and solver construction."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np

from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import write_polymesh

from .channel import channel
from .mesh import mesh_quality
from .monolith import monolith
from .particles import packed_bed, sphere
from .regions import CatalystRegions
from .tube import tube


def same_mechanism(a, b):
    if isinstance(a, (str, Path)) and isinstance(b, (str, Path)):
        return Path(a).resolve() == Path(b).resolve()
    return a is b


class Reactor(CatalystRegions):
    """SI reactor with a finite-volume fluid mesh. Construct via a named geometry factory."""

    channel = classmethod(channel)
    tube = classmethod(tube)
    sphere = classmethod(sphere)
    packed_bed = classmethod(packed_bed)
    monolith = classmethod(monolith)

    def __init__(
        self,
        mesh,
        *,
        dimension,
        axisymmetric=False,
        particle_positions=None,
        channels=None,
        particle_diameter=None,
        effective_diameter=None,
        porosity=None,
    ):
        self._source = self.mesh = mesh
        self.dimension = dimension
        self.axisymmetric = axisymmetric
        self.particle_positions = particle_positions
        self.particle_diameter = particle_diameter
        self.effective_diameter = effective_diameter
        self.porosity = porosity
        self.channels = channels or {}
        self._particles = (
            {} if particle_positions is None else {i: f"particle_{i}" for i in range(len(particle_positions))}
        )
        self._offset = mesh.n_internal_faces
        self._source_ids = np.repeat(np.arange(len(mesh.patches)), [p.size for p in mesh.patches])
        groups = list(self._particles.values()) + list(self.channels.values())
        eligible = groups or [p.name for p in mesh.patches if p.is_wall]
        self._eligible = np.isin(self._source_ids, [mesh.patch_index(name) for name in eligible])
        self._entries = [(None, "default")]
        labels = np.where(self._eligible & bool(groups), 0, -1)
        self._repatch(labels, self._entries)

    def _assign(self, updates, reset):
        labels = np.full_like(self._labels, -1) if reset else self._labels.copy()
        entries = self._entries[:1] if reset else self._entries.copy()
        for selector, mechanism, name in updates:
            if mechanism is None:
                raise ValueError("specify a catalyst mechanism object or path")
            if not labels[selector].size:
                raise ValueError("catalyst selection contains no eligible boundary faces")
            stem = None if name is None else re.sub(r"[^a-zA-Z0-9_]", "_", name)
            for idx, (other, existing) in enumerate(entries):
                if same_mechanism(other, mechanism) and (stem is None or existing == stem):
                    break
            else:
                if name is None:
                    name = (
                        Path(mechanism).stem if isinstance(mechanism, (str, Path)) else f"mech{len(entries)}"
                    )
                stem = re.sub(r"[^a-zA-Z0-9_]", "_", name) or "mechanism"
                name = stem
                suffix = 2
                while any(existing == name for _, existing in entries):
                    name = f"{stem}_{suffix}"
                    suffix += 1
                idx = len(entries)
                entries.append((mechanism, name))
            labels[selector] = idx
        self._repatch(labels, entries)
        return self

    def _repatch(self, labels, entries):
        src = self._source
        active = np.unique(labels[labels >= 0])
        parts, roles, mechanisms = [], {}, {}
        boundary = []
        start = self._offset

        def add(name, typ, role, mask):
            nonlocal start
            indices = np.flatnonzero(mask) + self._offset
            if len(indices):
                parts.append(indices)
                roles[name] = role
                boundary.append((name, {"type": typ, "startFace": start, "nFaces": len(indices)}))
                start += len(indices)

        for idx in active:
            mech, name = entries[idx]
            patch = "catalyst" if len(active) == 1 else f"catalyst_{name}"
            add(patch, "wall", "catalyst", labels == idx)
            mechanisms[patch] = mech
        wall_ids = [p.index for p in src.patches if p.is_wall]
        add("walls", "wall", "inert_wall", (labels < 0) & np.isin(self._source_ids, wall_ids))
        for p in src.patches:
            if not p.is_wall:
                role = "symmetry" if p.type.startswith("symmetry") else p.type
                add(
                    p.name,
                    p.type,
                    p.name if p.name in ("inlet", "outlet") else role,
                    self._source_ids == p.index,
                )
        if [(p.name, p.type, p.start, p.size) for p in src.patches] == [
            (n, d["type"], d["startFace"], d["nFaces"]) for n, d in boundary
        ] and np.array_equal(np.concatenate(parts), np.arange(self._offset, src.n_faces)):
            mesh = src
        else:
            order = np.concatenate([np.arange(self._offset), *parts])
            faces = (
                src.faces_np[order]
                if isinstance(src.faces_np, np.ndarray)
                else [src.faces_np[i] for i in order]
            )
            mesh = FvMesh(
                src.points_np,
                faces,
                src.owner_np[order],
                src.neighbour_np,
                boundary,
                device=src.device,
                dtype=src.dtype,
            )
        self._labels, self._entries = labels, entries
        self.mesh, self.patch_roles, self.catalysts = mesh, roles, mechanisms

    def write(self, case_dir):
        """Write constant/polyMesh and a ParaView .foam marker. Return the polyMesh directory."""
        m = self.mesh
        b = [(p.name, {"type": p.type, "startFace": p.start, "nFaces": p.size}) for p in m.patches]
        path = write_polymesh(case_dir, m.points_np, m.faces_np, m.owner_np, m.neighbour_np, b)
        (Path(case_dir) / "reactor.foam").touch()
        return path

    def mesh_quality(self):
        return mesh_quality(self.mesh)

    def create_solver(self, mechanism=None, *, inert_species, case_dir=None, **kwargs):
        """Create a solver with wall conditions. Set inlet and outlet on the returned solver."""
        from ..config import load_mechanism
        from ..solver import CatalyticFoam

        if mechanism is None:
            mechanism = next((m for m in self.catalysts.values() if m is not None), None)
        if mechanism is None:
            raise ValueError("provide a primary mechanism or assign a catalyst mechanism first")
        different = {
            p: m for p, m in self.catalysts.items() if m is not None and not same_mechanism(m, mechanism)
        }
        if different and "mechanism" not in inspect.signature(CatalyticFoam.set_catalytic_wall).parameters:
            raise NotImplementedError(
                "multiple mechanisms require solver.set_catalytic_wall(..., mechanism=...)"
            )
        main = load_mechanism(mechanism) if isinstance(mechanism, (str, Path)) else mechanism
        if case_dir is not None:
            kwargs["case_dir"] = case_dir
        solver = CatalyticFoam.create(self.mesh, main, inert_species=inert_species, **kwargs)
        if different:
            solver._geometry_secondary_mechanisms = frozenset(different)
        for name, role in self.patch_roles.items():
            if role == "inert_wall":
                solver.set_wall(name)
            elif role == "catalyst":
                solver.set_catalytic_wall(
                    name, **({"mechanism": different[name]} if name in different else {})
                )
        return solver

    def view(self, show_mesh=False, *, save=None, show=True):
        from ..visualization.geometry import view

        return view(self, "geometry", show_mesh, save=save, show=show)

    def view_mesh(self, *, save=None, show=True):
        return self.view(show_mesh=True, save=save, show=show)

    def view_catalysts(self, *, save=None, show=True):
        from ..visualization.geometry import view

        return view(self, "catalysts", False, save=save, show=show)

    def view_boundaries(self, *, save=None, show=True):
        from ..visualization.geometry import view

        return view(self, "boundaries", False, save=save, show=show)
