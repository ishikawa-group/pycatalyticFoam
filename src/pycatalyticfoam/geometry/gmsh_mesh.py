"""Isolated Gmsh OCC model for resolved particle surfaces."""

from contextlib import contextmanager
from inspect import signature
from threading import RLock
from uuid import uuid4

import numpy as np

from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import polymesh_from_gmsh

_LOCK = RLock()
CURVATURE_SAMPLES = 18


@contextmanager
def _model(options):
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise ImportError("particle meshing requires Gmsh: pip install 'pycatalyticfoam[mesh]'") from exc
    with _LOCK:
        owned = not gmsh.isInitialized()
        if owned:
            opts = (
                {"interruptible": False} if "interruptible" in signature(gmsh.initialize).parameters else {}
            )
            gmsh.initialize([], readConfigFiles=False, **opts)
        model = gmsh.model
        previous = model.getCurrent()
        saved = {k: gmsh.option.getNumber(k) for k in options}
        model.add(f"reactor_{uuid4().hex}")
        try:
            for k, v in options.items():
                gmsh.option.setNumber(k, v)
            yield model
        finally:
            model.remove()
            for k, v in saved.items():
                gmsh.option.setNumber(k, v)
            if previous in model.list():
                model.setCurrent(previous)
            if owned:
                gmsh.finalize()


def _insert_prisms(model, patches, centres, offsets):
    """Fill the gap between each unit sphere and its triangulated outer shell, after Netgen."""
    mesh = model.mesh
    tags, xyz, _ = mesh.getNodes()
    order = np.argsort(tags)
    points = np.asarray(xyz).reshape(-1, 3)[order]
    tags = np.asarray(tags)[order]
    next_tag = int(tags[-1]) + 1
    # Keep the outer triangles' node tags shared with the tetrahedra. Only the innermost
    # triangles belong to the wall. No subsequent remeshing or node merging is needed.
    radii = 1 + np.r_[0.0, offsets[:-1]]
    for i, centre in enumerate(centres):
        name = f"particle_{i}"
        typ, surfaces = patches[name]
        blocks = []
        for surface in surfaces:
            kinds, _, nodes = mesh.getElements(2, surface)
            if list(kinds) != [2]:
                raise ValueError(f"{name}: expected first-order triangles for the prism layer")
            blocks.append(nodes[0].reshape(-1, 3))
        outer, inverse = np.unique(np.concatenate(blocks), return_inverse=True)
        tri = inverse.reshape(-1, 3)
        rays = points[np.searchsorted(tags, outer)] - centre
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # Orient each base towards the fluid for positive Gmsh type 6 prisms.
        a, b, c = rays[tri].transpose(1, 0, 2)
        sign = np.einsum("ij,ij->i", np.cross(b - a, c - a), a)
        if np.any(sign == 0):
            raise ValueError(f"{name}: degenerate triangle on particle")
        tri[sign < 0] = tri[sign < 0, ::-1]
        volume = model.addDiscreteEntity(3)
        wall = model.addDiscreteEntity(2)
        coords = centre + radii[:, None, None] * rays
        ids = np.arange(next_tag, next_tag + len(outer) * len(radii), dtype=np.uint64)
        next_tag += len(ids)
        mesh.addNodes(3, volume, ids, coords.ravel())
        shells = np.vstack((ids.reshape(len(radii), -1), outer))
        prisms = np.concatenate((shells[:-1, tri], shells[1:, tri]), axis=2)
        mesh.addElementsByType(volume, 6, [], prisms.ravel())
        mesh.addElementsByType(wall, 2, [], shells[0, tri].ravel())
        patches[name] = (typ, [wall])


def particle_mesh(size, diameter, centres, radius, h, dimension, axial, angle, device, dtype, offsets=None):
    # Work in units of particle radius; OCC's absolute CAD tolerance then also works at micron scales.
    length, width, height = size / radius
    centres = centres / radius
    outer_radius = 1.0 if offsets is None else 1 + offsets[-1] / radius
    angle = np.deg2rad(angle)
    opts = {
        "General.Terminal": 0,
        "General.NumThreads": 1,
        "Mesh.ElementOrder": 1,
        "Mesh.MeshSizeMax": h / radius,
        "Mesh.MeshSizeMin": 0,
        "Mesh.MeshSizeFromCurvature": CURVATURE_SAMPLES,
    }
    if dimension == 3:
        # Netgen's optimiser removes the flat tetrahedra Gmsh leaves on curved surfaces (two faces on a particle,
        # A/V ~50x the median). Their diffusion fluxes from interpolated cell gradients are 15-20x off the two-point
        # flux, which made the steady solver oscillate and diverge (a 34-sphere packed bed, mesh_size 0.4 mm:
        # max non-orthogonality 87.8 -> 62.1 deg, aspect ratio 37.9 -> 4.9, meshing 7 s -> 20 s).
        opts["Mesh.OptimizeNetgen"] = 1
    with _model(opts) as model:
        cad = model.occ
        if dimension == 3:
            container = (
                cad.addBox(0, 0, 0, length, width, height)
                if diameter is None
                else cad.addCylinder(0, 0, 0, length, 0, 0, height / 2)
            )
            tools = [(3, cad.addSphere(*p, outer_radius)) for p in centres]
            cad.cut([(3, container)], tools)
        else:
            face = cad.addRectangle(0, 0, 0, length, height / 2 if axial else height)
            disks = [(2, cad.addDisk(x, z, 0, 1, 1)) for x, _, z in centres]
            fluid, _ = cad.cut([(2, face)], disks)
            cad.rotate(fluid, 0, 0, 0, 1, 0, 0, np.pi / 2 - (angle / 2 if axial else 0))
            if axial:
                cad.revolve(fluid, 0, 0, 0, 1, 0, 0, angle, numElements=[1], recombine=True)
            else:
                cad.extrude(fluid, 0, width, 0, numElements=[1], recombine=True)
        cad.synchronize()
        model.mesh.generate(3)
        patches = {}
        for _, tag in model.getEntities(2):
            _, coords, _ = model.mesh.getNodes(2, tag, includeBoundary=True)
            xyz = np.asarray(coords).reshape(-1, 3)
            if not len(xyz):
                continue
            x, y, z = xyz.T

            def near(values, target):
                return np.all(np.abs(values - target) < 1e-7)

            if near(x, 0):
                name, typ = "inlet", "patch"
            elif near(x, length):
                name, typ = "outlet", "patch"
            elif axial and near(y, z * np.tan(angle / 2)):
                name, typ = "wedge0", "wedge"
            elif axial and near(y, -z * np.tan(angle / 2)):
                name, typ = "wedge1", "wedge"
            elif dimension == 2 and not axial and (near(y, 0) or near(y, width)):
                name, typ = "frontAndBack", "empty"
            else:
                name, typ = "walls", "wall"
                axes = [0, 2] if dimension == 2 and not axial else [0, 1, 2]
                distance = np.linalg.norm(centres[:, axes] - xyz[0, axes], axis=1)
                for i in np.flatnonzero(np.abs(distance - outer_radius) < 1e-7):
                    if near(np.linalg.norm(xyz[:, axes] - centres[i, axes], axis=1), outer_radius):
                        name = f"particle_{i}"
                        break
            patches.setdefault(name, (typ, []))[1].append(tag)
        for name in ("inlet", "outlet", *(f"particle_{i}" for i in range(len(centres)))):
            if name not in patches:
                raise ValueError(f"Gmsh failed to resolve boundary {name}; check geometry and mesh_size")
        if offsets is not None:
            _insert_prisms(model, patches, centres, offsets / radius)
        points, *data = polymesh_from_gmsh(model, patches)
    return FvMesh(points * radius, *data, device=device, dtype=dtype)
