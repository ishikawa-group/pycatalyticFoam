"""メッシュ生成：セル形状からの polyMesh 構築と blockMesh。

- ``polymesh_from_cell_shapes``：OpenFOAM ``polyMesh(…, cellShapes, …)``（``polyMeshFromShapeMesh.C``）と同じ規則で
  面を並べる。内部面はセル番号順、同じセルでは隣接セル番号の昇順（上三角順）、面の向きは owner セルの面の向き。
  境界面はパッチの順、指定されなかった境界面は既定パッチ（``defaultFaces``, empty）にセル順で入る。
- ``block_mesh``：六面体ブロックの直線辺・3 点円弧と ``simpleGrading`` からメッシュを作る。
  点・セル・境界面の並びは OpenFOAM の blockMesh と同じ（``tutorials/case`` の polyMesh と一致することを試験で確認）。
"""

from __future__ import annotations

import gzip
import os
from pathlib import Path

import numpy as np

from .foamfile import FoamDict, _format_from_header, _Lexer, _Parser, read_foam_file

__all__ = ["HEX_FACES", "block_cell_zones", "block_fv_mesh", "block_mesh", "polymesh_from_cell_shapes",
           "polymesh_from_gmsh", "write_cell_zones", "write_polymesh"]

# OpenFOAM cellModel "hex" の面（外向き）
HEX_FACES = [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]
_HEX_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


_CELL_FACES = {
    4: [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
    5: [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    6: [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    8: HEX_FACES,
}


def _row_keys(rows):
    """Fixed-width byte strings for exact boundary-vertex lookups."""
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()


def polymesh_from_cell_shapes(points, cells, patches, default_patch=("defaultFaces", "empty"), *, compact=False):
    """Build OpenFOAM topology from positively oriented first-order Gmsh/VTK cells.

    Give one (N, 4/5/6/8) array or a sequence of such blocks. Cell numbers follow
    block and row order. Patch faces may have either winding and retain input order.
    The default retains the original list of int64 polygons. For in-memory FV
    construction, compact=True keeps uniform polygons in a contiguous array.
    """
    if isinstance(cells, np.ndarray) or (len(cells) and np.ndim(cells[0]) == 1):
        cells = [np.asarray(cells)]
    blocks = [np.asarray(b) for b in cells if len(b)]
    if not blocks:
        raise ValueError("at least one volume cell is required")
    counts = []
    for b in blocks:
        if b.ndim != 2 or b.shape[1] not in _CELL_FACES:
            raise ValueError("expected tetrahedra, pyramids, prisms or hexahedra")
        if not np.issubdtype(b.dtype, np.integer) or b.min() < 0 or b.max() >= len(points):
            raise ValueError("invalid cell point index")
        counts.append(len(b) * len(_CELL_FACES[b.shape[1]]))
    dtype = np.int32 if max(len(points), sum(counts)) < 2**31 else np.int64
    halves = np.full((sum(counts), 4), -1, dtype=dtype)
    owners = np.empty(sum(counts), dtype=dtype)
    pos = cell0 = 0
    for b, count in zip(blocks, counts):
        model = _CELL_FACES[b.shape[1]]
        slab = halves[pos:pos + count].reshape(len(b), len(model), 4)
        for side, local in enumerate(model):
            slab[:, side, :len(local)] = b[:, local]
        owners[pos:pos + count] = np.repeat(np.arange(cell0, cell0 + len(b)), len(model))
        pos += count
        cell0 += len(b)

    keys = np.sort(halves, axis=1)
    order = np.lexsort(keys.T[::-1])
    sorted_keys = keys[order]
    pair = np.all(sorted_keys[:-1] == sorted_keys[1:], axis=1)
    del sorted_keys
    if np.any(pair[1:] & pair[:-1]):
        raise ValueError("non-manifold face shared by more than two cells")
    first = order[:-1][pair]
    second = order[1:][pair]
    internal = np.lexsort((owners[second], owners[first]))
    neighbour = owners[second[internal]].astype(np.int64)
    if np.any(neighbour == owners[first[internal]]):
        raise ValueError("degenerate cell with duplicate faces")
    pieces = [first[internal]]
    exterior = np.ones(len(halves), dtype=bool)
    exterior[first] = exterior[second] = False
    boundary = []
    start = len(first)

    def append_patch(name, typ, ids):
        nonlocal start
        pieces.append(ids)
        boundary.append((name, {"type": typ, "startFace": start, "nFaces": len(ids)}))
        start += len(ids)

    if patches:
        ext = np.flatnonzero(exterior)
        ext_keys = _row_keys(keys[ext])
        sorter = np.argsort(ext_keys)
        for name, typ, faces in patches:
            if not len(faces):
                append_patch(name, typ, np.empty(0, dtype=np.intp))
                continue
            if isinstance(faces, np.ndarray) and faces.shape[1] == 4:
                rows = faces.astype(dtype, copy=False)
            else:
                rows = np.full((len(faces), 4), -1, dtype=dtype)
                for i, face in enumerate(faces):
                    rows[i, :len(face)] = face
            query = _row_keys(np.sort(rows, axis=1))
            idx = np.searchsorted(ext_keys, query, sorter=sorter)
            if np.any(idx == len(ext)) or np.any(ext_keys[sorter[idx]] != query):
                raise ValueError(f"patch {name}: face is not an exterior face")
            ids = ext[sorter[idx]]
            if not np.all(exterior[ids]) or len(np.unique(ids)) != len(ids):
                raise ValueError(f"patch {name}: face is already used")
            exterior[ids] = False
            append_patch(name, typ, ids)
    if exterior.any():
        append_patch(*default_patch, np.flatnonzero(exterior))
    ids = np.concatenate(pieces)
    faces = halves[ids]
    if not compact:
        faces = faces.astype(np.int64, copy=False)
    if np.any(faces[:, 3] == -1):
        if np.all(faces[:, 3] == -1):
            faces = faces[:, :3]
        else:
            faces = [row[:3] if row[3] == -1 else row for row in faces]
    if not compact and isinstance(faces, np.ndarray):
        faces = list(faces)
    return faces, owners[ids].astype(np.int64), neighbour, boundary


def polymesh_from_gmsh(model, patches):
    """Convert a meshed Gmsh model. patches maps names to (type, surface entity tags).

    Only first-order tetrahedra, hexes, prisms and pyramids are supported. Node
    tags may be sparse. All exterior surfaces must belong to exactly one patch.
    """
    tags, coords, _ = model.mesh.getNodes()
    order = np.argsort(tags)
    tags = np.asarray(tags)[order]
    points = np.asarray(coords).reshape(-1, 3)[order]

    def elements(dim, tag=-1):
        widths = {2: 3, 3: 4} if dim == 2 else {4: 4, 5: 8, 6: 6, 7: 5}
        kinds, _, nodes = model.mesh.getElements(dim, tag)
        for kind, ids in zip(kinds, nodes):
            if kind not in widths:
                raise ValueError(f"unsupported Gmsh element type {kind}; generate first-order elements")
            yield np.searchsorted(tags, ids).reshape(-1, widths[kind])

    patch_faces = []
    for name, (typ, surfaces) in patches.items():
        faces = [face for tag in surfaces for block in elements(2, tag) for face in block]
        patch_faces.append((name, typ, faces))
    data = polymesh_from_cell_shapes(points, list(elements(3)), patch_faces, ("unassigned", "patch"), compact=True)
    if len(data[-1]) != len(patches):
        raise ValueError("Gmsh exterior surfaces are missing from the patch map")
    return (points, *data)


def _line_divide(n: int, expansion: float) -> np.ndarray:
    """OpenFOAM ``lineDivide``：拡大率（最後のセル幅 / 最初のセル幅）に従う 0〜1 の分割点 (n+1,)。"""
    if abs(expansion - 1.0) > 1e-15 and n > 1:
        r = expansion ** (1.0 / (n - 1))
        i = np.arange(n + 1)
        return (1.0 - r**i) / (1.0 - r**n)
    return np.linspace(0.0, 1.0, n + 1)


def _block_cells(labels):
    """Vertex indices, with x the fastest cell index."""
    nk, nj, ni = (n - 1 for n in labels.shape)
    return np.stack([labels[k:k+nk, j:j+nj, i:i+ni].ravel()
                     for k in (0, 1) for j, i in ((0, 0), (0, 1), (1, 1), (1, 0))], axis=1)


def _block_boundary_faces(cells, ni, nj, nk):
    grid = cells.reshape(nk, nj, ni, 8)
    sides = [grid[:, :, 0], grid[:, :, -1], grid[:, 0].transpose(1, 0, 2),
             grid[:, -1].transpose(1, 0, 2), grid[0].transpose(1, 0, 2), grid[-1].transpose(1, 0, 2)]
    return [side.reshape(-1, 8)[:, face] for side, face in zip(sides, HEX_FACES)]


class _BlockMeshParser(_Parser):
    """In 'arc i j (x y z)', j is a vertex label, not a counted-list prefix."""

    def parse_item(self, scopes, previous):
        if len(previous) >= 2 and isinstance(previous[-2], str) and previous[-2] == "arc":
            pos = self.lx.pos
            kind, endpoint = self.lx.next_token()
            if kind == "number" and isinstance(endpoint, int):
                return endpoint
            self.lx.pos = pos
        return super().parse_item(scopes, previous)

    @classmethod
    def read(cls, path, fmt, scopes):
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        return cls(_Lexer(data, path), fmt, path.parent).parse_dict_body(scopes, None)

    def _directive(self, name, result, scopes):
        if name not in ("#include", "#includeIfPresent", "#sinclude"):
            return super()._directive(name, result, scopes)
        # Included dictionaries must use the same edge grammar.
        _, filename = self.lx.next_token()
        path = self.base_dir / os.path.expandvars(str(filename))
        if name != "#include" and not path.exists():
            return
        included = self.read(path, self.fmt, scopes[:-1] + [result])
        included.pop("FoamFile", None)
        result.update(included)


def _read_arcs(entries, scale):
    arcs = {}
    for pos in range(0, len(entries), 4):
        if str(entries[pos]) != "arc" or len(entries[pos:pos+4]) != 4 or np.shape(entries[pos+3]) != (3,):
            raise NotImplementedError("supported curved edge syntax: arc start end (pointOnArc)")
        i, j = int(entries[pos+1]), int(entries[pos+2])
        key = tuple(sorted((i, j)))
        if key in arcs:
            raise ValueError(f"duplicate curved edge {key}")
        arcs[key] = np.asarray(entries[pos+3], dtype=float) * scale
    return arcs


def _arc_displacement(start, mid, end, t):
    a, b = mid-start, end-start
    n = np.cross(a, b)
    if np.linalg.norm(n) <= 1e-14 * np.linalg.norm(a) * np.linalg.norm(b):
        raise ValueError("arc points must define a circle")
    centre = start + (a.dot(a)*np.cross(b, n) + b.dot(b)*np.cross(n, a)) / (2*n.dot(n))
    radial = start - centre
    tangent = np.cross(n/np.linalg.norm(n), radial)
    angle = np.arctan2((end-centre).dot(tangent), (end-centre).dot(radial)) % (2*np.pi)
    curve = centre + np.cos(t*angle)[:, None]*radial + np.sin(t*angle)[:, None]*tangent
    displacement = curve - (start + t[:, None]*b)
    displacement[(t == 0) | (t == 1)] = 0
    return displacement


def block_mesh(dict_or_path: FoamDict | str | Path, merge_tol: float = 1e-6, *, compact=False):
    """blockMeshDict から polyMesh を作る。戻り値：``points, faces, owner, neighbour, boundary``。"""
    if isinstance(dict_or_path, (str, Path)):
        header, d = read_foam_file(dict_or_path)
        if d.get("edges"):
            path = Path(dict_or_path)
            if not path.exists():
                path = Path(str(path) + ".gz")
            d = _BlockMeshParser.read(path, _format_from_header(header), [])
    else:
        d = dict_or_path
    if d.get("mergePatchPairs"):
        raise NotImplementedError("blockMesh mergePatchPairs is not supported")
    scale = float(d.get("convertToMeters", d.get("scale", 1.0)))
    verts = np.asarray(d["vertices"], dtype=np.float64).reshape(-1, 3) * scale
    arcs = _read_arcs(d.get("edges", []), scale)
    used_arcs = set()
    blocks = _parse_blocks(d["blocks"])

    all_pts: list[np.ndarray] = []
    block_info = []
    for bv, (ni, nj, nk), grading, _ in blocks:
        V = verts[list(bv)]
        lx, ly, lz = (_line_divide(n, g) for n, g in zip((ni, nj, nk), grading))
        # 三線形補間（直線の辺、方向ごとに同じ分割）
        u, v, w = np.meshgrid(lx, ly, lz, indexing="ij")  # (ni+1, nj+1, nk+1)
        u, v, w = (a.transpose(2, 1, 0).reshape(-1) for a in (u, v, w))  # i が最も速い並び
        c = [
            (1 - u) * (1 - v) * (1 - w), u * (1 - v) * (1 - w), u * v * (1 - w), (1 - u) * v * (1 - w),
            (1 - u) * (1 - v) * w, u * (1 - v) * w, u * v * w, (1 - u) * v * w,
        ]
        pts = sum(ci[:, None] * V[k][None, :] for k, ci in enumerate(c))
        if arcs:
            coords = (u, v, w)
            for i, j in ((0,1),(3,2),(4,5),(7,6),(0,3),(1,2),(4,7),(5,6),(0,4),(1,5),(2,6),(3,7)):
                key = tuple(sorted((bv[i], bv[j])))
                if key in arcs:
                    used_arcs.add(key)
                    axis = np.flatnonzero(_HEX_CORNERS[i] != _HEX_CORNERS[j])[0]
                    weight = np.prod([q if _HEX_CORNERS[i, k] else 1-q
                                      for k, q in enumerate(coords) if k != axis], axis=0)
                    pts += weight[:, None] * _arc_displacement(V[i], arcs[key], V[j], coords[axis])
        block_info.append((ni, nj, nk, sum(len(p) for p in all_pts)))
        all_pts.append(pts)
    raw = np.concatenate(all_pts, axis=0)
    if unused := arcs.keys() - used_arcs:
        raise ValueError(f"curved edge is not a block edge: {unused}")
    # 重なる点の統合（先に現れた順に番号を振る）
    span = np.ptp(verts, axis=0).max()
    tol = merge_tol * span
    keys = np.round(raw / tol).astype(np.int64)
    aligned = False
    if len(blocks) == 1 and not arcs:
        labels, counts, grading, _ = blocks[0]
        brick = verts[labels]
        edges = brick[[1, 3, 4]] - brick[0]
        # A regular axis-aligned brick needs no point-welding hash table.
        aligned = (all(g == 1 for g in grading)
                   and np.all(np.count_nonzero(edges, axis=1) == 1)
                   and np.all(np.count_nonzero(edges, axis=0) == 1)
                   and np.all(np.linalg.norm(edges, axis=1) / counts > 4 * tol)
                   and np.array_equal(brick, brick[0] + _HEX_CORNERS @ edges))
    if aligned:
        points = raw
        merge = np.arange(len(raw))
    else:
        merge = np.empty(len(raw), dtype=np.int64)
        seen = {}
        new_pts = []
        for i, kk in enumerate(map(tuple, keys)):
            hit = seen.get(kk)
            if hit is None:
                hit = _search_near(seen, kk, raw[i], new_pts, tol)
            if hit is None:
                hit = len(new_pts)
                seen[kk] = hit
                new_pts.append(raw[i])
            merge[i] = hit
        points = np.array(new_pts)

    cells = []
    block_bfaces = []
    for ni, nj, nk, off in block_info:
        shape = (nk + 1, nj + 1, ni + 1)
        labels = merge[off:off + np.prod(shape)].reshape(shape)
        block = _block_cells(labels)
        cells.append(block)
        block_bfaces.append(_block_boundary_faces(block, ni, nj, nk))
    cells = np.concatenate(cells)

    # Classify whole block sides before expanding them into mesh faces.
    sides = {}
    for b, (vertices, _, _, _) in enumerate(blocks):
        for side, local in enumerate(HEX_FACES):
            key = tuple(sorted(vertices[k] for k in local))
            sides.setdefault(key, []).append((b, side))
    patches, used = [], set()
    for name, ptype, faces in _parse_patches(d):
        parts = []
        for face in faces:
            key = tuple(sorted(face))
            if key not in sides:
                raise ValueError(f"patch {name}: block face {face} not found")
            b, side = sides[key][0]
            parts.append(block_bfaces[b][side])
            used.add(key)
        patches.append((name, ptype, np.concatenate(parts) if parts else []))
    dp = d.get("defaultPatch", FoamDict())
    default = (str(dp.get("name", "defaultFaces")), str(dp.get("type", "empty")))
    remaining = [block_bfaces[refs[0][0]][refs[0][1]] for key, refs in sides.items()
                 if key not in used and len(refs) == 1]
    if remaining:
        patches.append((*default, np.concatenate(remaining)))
    faces, owner, neighbour, boundary = polymesh_from_cell_shapes(points, cells, patches, default, compact=compact)
    return points, faces, owner, neighbour, boundary


def _search_near(seen, kk, x, pts, tol):
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = seen.get((kk[0] + dx, kk[1] + dy, kk[2] + dz))
                if h is not None and np.linalg.norm(pts[h] - x) < tol:
                    return h
    return None


def _parse_blocks(entries) -> list:
    """``hex (0 1 2 3 4 5 6 7) [zone] (nx ny nz) simpleGrading (gx gy gz)`` の並びを解釈する。

    返り値の要素は ``(頂点 8 個, (nx, ny, nz), 拡大率 3 個, ゾーン名または None)``。
    """
    blocks = []
    toks = list(entries)
    i = 0
    while i < len(toks):
        if str(toks[i]) != "hex":
            raise NotImplementedError(f"block type {toks[i]} not supported")
        bv = [int(x) for x in np.asarray(toks[i + 1]).reshape(-1)]
        i += 2
        zone = None
        if isinstance(toks[i], str) and not str(toks[i]).startswith("("):
            zone = str(toks[i])
            i += 1
        n = [int(x) for x in np.asarray(toks[i]).reshape(-1)]
        i += 1
        gtype = str(toks[i])
        g = np.asarray(toks[i + 1], dtype=np.float64).reshape(-1)
        i += 2
        if gtype != "simpleGrading" or g.size != 3:
            raise NotImplementedError("only simpleGrading with three uniform expansion ratios is supported")
        blocks.append((bv, tuple(n), tuple(g), zone))
    return blocks


def block_cell_zones(dict_or_path: FoamDict | str | Path) -> dict[str, np.ndarray]:
    """blockMeshDict のブロックに付けたゾーン名から、ゾーンごとのセル番号（昇順）を返す。

    blockMesh のセル番号はブロックの順に連続する（``block_mesh`` も同じ）ので、ブロックの分割数だけで決まる。
    同じ名前のブロックは 1 つのゾーンにまとめる。名前の無いブロックはどのゾーンにも入らない。
    """
    if isinstance(dict_or_path, (str, Path)):
        _, d = read_foam_file(dict_or_path)
    else:
        d = dict_or_path
    zones: dict[str, list[np.ndarray]] = {}
    start = 0
    for _, (ni, nj, nk), _, zone in _parse_blocks(d["blocks"]):
        n = ni * nj * nk
        if zone is not None:
            zones.setdefault(zone, []).append(np.arange(start, start + n, dtype=np.int64))
        start += n
    return {name: np.concatenate(parts) for name, parts in zones.items()}


def _parse_patches(d: FoamDict) -> list:
    out = []
    if "boundary" in d:
        b = d["boundary"]
        items = list(b.items()) if isinstance(b, dict) else [(str(b[k]), b[k + 1]) for k in range(0, len(b), 2)]
        for name, spec in items:
            out.append((str(name), str(spec["type"]), [np.asarray(f, dtype=np.int64).reshape(-1) for f in spec["faces"]]))
        return out
    toks = list(d.get("patches", []))
    for k in range(0, len(toks), 3):
        ptype, name, faces = str(toks[k]), str(toks[k + 1]), toks[k + 2]
        if isinstance(faces, np.ndarray):
            faces = [faces.reshape(-1, 4)[r] for r in range(faces.reshape(-1, 4).shape[0])]
        out.append((name, ptype, [np.asarray(f, dtype=np.int64).reshape(-1) for f in faces]))
    return out


def _face_lines(faces):
    """形が揃った面は小分けに Python の整数へ変換し、NumPy スカラーの逐次整形を避ける。"""
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] in (3, 4):
        for start in range(0, len(faces), 32768):
            rows = faces[start:start + 32768].tolist()
            if faces.shape[1] == 3:
                yield "\n".join(f"3({a} {b} {c})" for a, b, c in rows)
            else:
                yield "\n".join(f"4({a} {b} {c} {d})" for a, b, c, d in rows)
    else:
        for f in faces:
            yield f"{len(f)}(" + " ".join(map(str, f)) + ")"


def _label_list(labels):
    return "\n".join("\n".join(map(str, labels[i:i + 32768].tolist())) for i in range(0, len(labels), 32768))


def write_polymesh(case_dir: str | Path, points, faces, owner, neighbour, boundary, region: str | None = None) -> Path:
    """``constant/polyMesh``（``region`` を与えると ``constant/<region>/polyMesh``）に ASCII で書く。"""
    d = Path(case_dir) / "constant" / (f"{region}/polyMesh" if region else "polyMesh")
    d.mkdir(parents=True, exist_ok=True)
    note = (f'"nPoints:{len(points)}  nCells:{int(max(owner.max(), neighbour.max() if len(neighbour) else 0)) + 1}  '
            f'nFaces:{len(faces)}  nInternalFaces:{len(neighbour)}"')
    _write_list(d / "points", "vectorField", "points", "\n".join(f"({p[0]:.17g} {p[1]:.17g} {p[2]:.17g})" for p in points), len(points))
    _write_list(d / "faces", "faceList", "faces", "\n".join(_face_lines(faces)), len(faces))
    _write_list(d / "owner", "labelList", "owner", _label_list(owner), len(owner), note)
    _write_list(d / "neighbour", "labelList", "neighbour", _label_list(neighbour), len(neighbour), note)
    lines = []
    for name, spec in boundary:
        lines.append(f"    {name}\n    {{\n        type            {spec['type']};")
        if spec["type"] == "wall":
            lines.append("        inGroups        List<word> 1(wall);")
        lines.append(f"        nFaces          {spec['nFaces']};\n        startFace       {spec['startFace']};\n    }}")
    _write_list(d / "boundary", "polyBoundaryMesh", "boundary", "\n".join(lines), len(boundary))
    return d


def write_cell_zones(case_dir: str | Path, cell_zones: dict, region: str | None = None) -> Path:
    """``constant/[region/]polyMesh/cellZones`` を ASCII で書く（ParaView・OpenFOAM の topoSet と同じ形式）。"""
    d = Path(case_dir) / "constant" / (f"{region}/polyMesh" if region else "polyMesh")
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, cells in cell_zones.items():
        labels = np.asarray(cells.cpu() if hasattr(cells, "cpu") else cells, dtype=np.int64)
        entries.append(f"{name}\n{{\n    type cellZone;\ncellLabels      List<label> {len(labels)}\n(\n"
                       f"{_label_list(labels)}\n)\n;\n}}")
    _write_list(d / "cellZones", "regIOobject", "cellZones", "\n".join(entries), len(entries))
    return d


def _write_list(path: Path, cls: str, obj: str, body: str, n: int, note: str | None = None) -> None:
    head = ["FoamFile", "{", "    version     2.0;", "    format      ascii;", f"    class       {cls};"]
    if note:
        head.append(f"    note        {note};")
    parts = path.parent.parts
    location = "/".join(parts[len(parts) - 1 - parts[::-1].index("constant"):]) if "constant" in parts else "constant/polyMesh"
    head += [f'    location    "{location}";', f"    object      {obj};", "}", ""]
    path.write_text("\n".join(head) + f"\n{n}\n(\n{body}\n)\n")


def block_fv_mesh(dict_or_path: FoamDict | str | Path, device="cpu", dtype=None, merge_tol: float = 1e-6):
    """``block_mesh`` の結果から直接 ``FvMesh`` を作る（polyMesh をディスクに書かずに使う）。"""
    import torch

    from .mesh import FvMesh

    zones = block_cell_zones(dict_or_path)
    points, faces, owner, neighbour, boundary = block_mesh(dict_or_path, merge_tol, compact=True)
    return FvMesh(points, faces, owner, neighbour, boundary, device=device, dtype=dtype or torch.float64,
                  cell_zones=zones)
