"""VTK XML（.vtu / .vtp, ASCII）出力。任意の多面体セルを VTK_POLYHEDRON（型 42）で書く。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import FvMesh

__all__ = ["write_patch_vtp", "write_vtu"]


def _data_array(name: str, a: np.ndarray, kind: str = "Float64") -> str:
    a = np.asarray(a)
    ncomp = 1 if a.ndim == 1 else a.shape[1]
    flat = a.reshape(-1)
    if kind.startswith("Float"):
        body = " ".join(f"{x:.10g}" for x in flat)
    else:
        body = " ".join(str(int(x)) for x in flat)
    return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">{body}</DataArray>'


def _cell_faces(mesh: FvMesh) -> list[list[int]]:
    cells: list[list[int]] = [[] for _ in range(mesh.n_cells)]
    own = mesh.owner_np
    nei = mesh.neighbour_np
    for f in range(mesh.n_faces):
        cells[own[f]].append(f)
    for f in range(len(nei)):
        cells[nei[f]].append(f)
    return cells


def polyhedron_faces(mesh):
    """Yield outward-oriented polygons per cell, shared by XML and in-memory VTK."""
    for cell, indices in enumerate(_cell_faces(mesh)):
        yield [mesh.faces_np[i] if mesh.owner_np[i] == cell else mesh.faces_np[i][::-1] for i in indices]


def write_vtu(path: str | Path, mesh: FvMesh, cell_data: dict[str, np.ndarray]) -> Path:
    """セル中心の場を .vtu に書く（ParaView で開ける）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn, offsets, fstream, foffsets = [], [], [], []
    for cf in polyhedron_faces(mesh):
        pts = sorted({int(p) for face in cf for p in face})
        conn.extend(pts)
        offsets.append(len(conn))
        fstream.append(len(cf))
        for face in cf:
            fstream.append(len(face))
            fstream.extend(face)
        foffsets.append(len(fstream))
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">',
        "<UnstructuredGrid>",
        f'<Piece NumberOfPoints="{mesh.n_points}" NumberOfCells="{mesh.n_cells}">',
        "<Points>",
        _data_array("Points", mesh.points_np),
        "</Points>",
        "<Cells>",
        _data_array("connectivity", np.array(conn), "Int64"),
        _data_array("offsets", np.array(offsets), "Int64"),
        _data_array("types", np.full(mesh.n_cells, 42), "UInt8"),
        _data_array("faces", np.array(fstream), "Int64"),
        _data_array("faceoffsets", np.array(foffsets), "Int64"),
        "</Cells>",
        "<CellData>",
    ]
    for name, a in cell_data.items():
        lines.append(_data_array(name, np.asarray(a, dtype=np.float64)))
    lines += ["</CellData>", "</Piece>", "</UnstructuredGrid>", "</VTKFile>"]
    path.write_text("\n".join(lines))
    return path


def write_patch_vtp(path: str | Path, mesh: FvMesh, patch_names: list[str], face_data: dict[str, np.ndarray]) -> Path:
    """境界パッチの面と面の値（例：被覆率）を .vtp に書く。face_data は指定パッチの面を順に並べた値。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faces = []
    for name in patch_names:
        p = mesh.patch(name)
        faces.extend(mesh.faces_np[p.start : p.start + p.size])
    conn = [int(x) for f in faces for x in f]
    offsets = np.cumsum([len(f) for f in faces])
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">',
        "<PolyData>",
        f'<Piece NumberOfPoints="{mesh.n_points}" NumberOfPolys="{len(faces)}">',
        "<Points>",
        _data_array("Points", mesh.points_np),
        "</Points>",
        "<Polys>",
        _data_array("connectivity", np.array(conn), "Int64"),
        _data_array("offsets", offsets, "Int64"),
        "</Polys>",
        "<CellData>",
    ]
    for name, a in face_data.items():
        lines.append(_data_array(name, np.asarray(a, dtype=np.float64)))
    lines += ["</CellData>", "</Piece>", "</PolyData>", "</VTKFile>"]
    path.write_text("\n".join(lines))
    return path
