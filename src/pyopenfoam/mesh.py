"""polyMesh の読込と有限体積法の幾何量（OpenFOAM 14 と同じ計算）。

幾何量の計算は次の OpenFOAM 14 のソースに合わせている：
- 面の面積ベクトル・中心：``face::areaAndCentre``（三角形分割、面法線方向に射影した面積で重み付け）
- セル中心・体積：``primitiveMesh::makeCellCentresAndVols``（面中心平均を頂点とする角錐分割）
- 補間重み・距離係数：``surfaceInterpolation::makeWeights`` / ``makeDeltaCoeffs`` /
  ``makeNonOrthDeltaCoeffs`` / ``makeNonOrthCorrectionVectors``
- 境界面の距離ベクトル：``fvPatch::delta()``（非結合パッチは面法線方向成分のみ）

face の並びは OpenFOAM と同じく「内部面（owner < neighbour）→ 境界パッチ順」。
``empty`` パッチの面は有限体積の境界から除く（OpenFOAM の fvPatch サイズ 0 と同じ扱い）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .foamfile import read_foam_file

__all__ = ["FvMesh", "Patch", "read_polymesh"]

_VSMALL = 1.0e-300
_ROOT_VSMALL = 1.0e-150


@dataclass
class Patch:
    """境界パッチ。``start`` は全面番号での開始位置、``face_cells`` は隣接セル番号。"""

    name: str
    type: str
    start: int
    size: int
    in_groups: list[str] = field(default_factory=list)
    face_cells: torch.Tensor | None = None  # (size,) long
    index: int = 0

    @property
    def is_empty(self) -> bool:
        return self.type == "empty"

    @property
    def is_wall(self) -> bool:
        return self.type == "wall" or "wall" in self.in_groups

    @property
    def slice(self) -> slice:
        return slice(self.start, self.start + self.size)


def _face_areas_centres(points: np.ndarray, faces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """OpenFOAM 14 ``face::areaAndCentre`` のベクトル化版。"""
    areas = np.empty((len(faces), 3))
    centres = np.empty_like(areas)
    # Bound temporary vertex/triangle arrays on million-cell grids.
    for start in range(0, len(faces), 32768):
        sl = slice(start, start + 32768)
        chunk = faces[sl]
        if isinstance(chunk, np.ndarray):
            ids = chunk
            sizes = np.full(len(ids), ids.shape[1])
        else:
            sizes = np.fromiter(map(len, chunk), dtype=np.intp, count=len(chunk))
            if sizes.min() == sizes.max():
                ids = np.asarray(chunk)
            else:
                ids = np.zeros((len(chunk), sizes.max()), dtype=np.int64)
                for k in np.unique(sizes):
                    sel = np.flatnonzero(sizes == k)
                    ids[sel, :k] = np.asarray([chunk[i] for i in sel])
        areas[sl], centres[sl] = _polygon_geometry(points[ids], sizes)
    return areas, centres


def _polygon_geometry(p, sizes):
    max_n = p.shape[1]
    # 四面体格子では全て三角形。多角形の分割・重み付けは下の三角形分岐で上書きされる。
    if max_n == 3 and np.all(sizes == 3):
        return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p.mean(1)
    mask = np.arange(max_n) < sizes[:, None]
    p_avg = (p * mask[..., None]).sum(1) / sizes[:, None]
    # 次の頂点（面ごとに巡回）
    nxt_col = (np.arange(max_n)[None, :] + 1) % sizes[:, None]
    p_next = np.take_along_axis(p, nxt_col[..., None].repeat(3, axis=2), axis=1)
    a = np.cross(p_next - p, p_avg[:, None, :] - p) * mask[..., None]
    sum_a = a.sum(1)
    mag = np.linalg.norm(sum_a, axis=1)
    sum_a_hat = sum_a / np.maximum(mag, _VSMALL)[:, None]
    an = np.einsum("fmk,fk->fm", a, sum_a_hat)
    c = p + p_next + p_avg[:, None, :]
    sum_an = an.sum(1)
    sum_anc = (an[..., None] * c).sum(1)
    centres = np.where((sum_an > _VSMALL)[:, None], sum_anc / (3.0 * np.where(sum_an > _VSMALL, sum_an, 1.0))[:, None], p_avg)
    areas = 0.5 * sum_a
    # 三角形は直接計算（OpenFOAM と同じ分岐）
    tri = sizes == 3
    if np.any(tri):
        pt = p[tri, :3]
        areas[tri] = 0.5 * np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
        centres[tri] = pt.mean(1)
    return areas, centres


def _cell_centres_volumes(n_cells, owner, neighbour, Cf, Sf):
    """OpenFOAM ``primitiveMesh::makeCellCentresAndVols``。"""
    n_int = len(neighbour)
    c_est = np.zeros((n_cells, 3))
    n_cf = np.zeros(n_cells)
    np.add.at(c_est, owner, Cf)
    np.add.at(n_cf, owner, 1.0)
    np.add.at(c_est, neighbour, Cf[:n_int])
    np.add.at(n_cf, neighbour, 1.0)
    c_est /= n_cf[:, None]
    ctrs = np.zeros((n_cells, 3))
    vols = np.zeros(n_cells)
    pyr = np.einsum("fk,fk->f", Sf, Cf - c_est[owner])
    pc = 0.75 * Cf + 0.25 * c_est[owner]
    np.add.at(ctrs, owner, pyr[:, None] * pc)
    np.add.at(vols, owner, pyr)
    pyr_n = np.einsum("fk,fk->f", Sf[:n_int], c_est[neighbour] - Cf[:n_int])
    pc_n = 0.75 * Cf[:n_int] + 0.25 * c_est[neighbour]
    np.add.at(ctrs, neighbour, pyr_n[:, None] * pc_n)
    np.add.at(vols, neighbour, pyr_n)
    ok = np.abs(vols) > _VSMALL
    ctrs[ok] /= vols[ok, None]
    ctrs[~ok] = c_est[~ok]
    return ctrs, vols / 3.0


class FvMesh:
    """有限体積メッシュ。幾何量は torch テンソル（``device``・``dtype``）で持つ。

    主な属性（F：全面数、Fi：内部面数、C：セル数）
    - ``owner (F,)``, ``neighbour (Fi,)``：long
    - ``Sf (F,3)``, ``magSf (F,)``, ``Cf (F,3)``：面積ベクトル [m²]、面中心 [m]
    - ``C (C,3)``, ``V (C,)``：セル中心 [m]、体積 [m³]
    - ``weights (F,)``：線形補間の owner 側重み（境界面は 1）
    - ``delta_coeffs (F,)``：1/|d| [1/m]（境界は面法線方向の距離）
    - ``nonorth_delta_coeffs (F,)``, ``nonorth_correction_vectors (F,3)``
    - ``patches``：``Patch`` のリスト（empty を含む）。``fv_patches`` は empty を除いたもの。
    - ``cell_zones``：ゾーン名 → セル番号（昇順の long テンソル）。材料や触媒層の範囲を表す（OpenFOAM の cellZones）。
    """

    def __init__(
        self,
        points: np.ndarray,
        faces: list[np.ndarray],
        owner: np.ndarray,
        neighbour: np.ndarray,
        boundary: list[tuple[str, dict]],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        path: Path | None = None,
        cell_zones: dict | None = None,
    ):
        self.path = path
        self.device = torch.device(device)
        self.dtype = dtype
        owner = np.asarray(owner, dtype=np.int64)
        neighbour = np.asarray(neighbour, dtype=np.int64)
        self.n_points = len(points)
        self.n_faces = len(faces)
        self.n_internal_faces = len(neighbour)
        self.n_cells = int(max(owner.max(), neighbour.max() if len(neighbour) else 0)) + 1
        self.points_np = np.asarray(points, dtype=np.float64)
        self.faces_np = faces
        self.owner_np = owner
        self.neighbour_np = neighbour

        Sf, Cf = _face_areas_centres(self.points_np, faces)
        C, V = _cell_centres_volumes(self.n_cells, owner, neighbour, Cf, Sf)
        magSf = np.maximum(np.linalg.norm(Sf, axis=1), _ROOT_VSMALL)
        n_int = self.n_internal_faces

        # 内部面の補間重み（surfaceInterpolation::makeWeights）
        sfd_own = np.abs(np.einsum("fk,fk->f", Sf[:n_int], Cf[:n_int] - C[owner[:n_int]]))
        sfd_nei = np.abs(np.einsum("fk,fk->f", Sf[:n_int], C[neighbour] - Cf[:n_int]))
        sfd_sum = sfd_own + sfd_nei
        ok = sfd_nei / 1.0e300 < sfd_sum
        d_own = np.linalg.norm(Cf[:n_int] - C[owner[:n_int]], axis=1)
        d_nei = np.linalg.norm(C[neighbour] - Cf[:n_int], axis=1)
        w_int = np.where(ok, sfd_nei / np.where(ok, sfd_sum, 1.0), d_nei / (d_own + d_nei))

        # 境界面：delta は面法線方向成分（fvPatch::delta）
        nf = Sf / magSf[:, None]
        d_b = Cf[n_int:] - C[owner[n_int:]]
        delta_b = nf[n_int:] * np.einsum("fk,fk->f", nf[n_int:], d_b)[:, None]

        delta_int = C[neighbour] - C[owner[:n_int]]
        delta = np.concatenate([delta_int, delta_b], axis=0)
        mag_delta = np.linalg.norm(delta, axis=1)
        delta_coeffs = 1.0 / mag_delta
        nonorth = 1.0 / np.maximum(np.einsum("fk,fk->f", nf, delta), 0.05 * mag_delta)
        corr = nf - delta * nonorth[:, None]
        corr[n_int:] = 0.0  # 非結合パッチは 0

        weights = np.ones(self.n_faces)
        weights[:n_int] = w_int

        t = lambda a: torch.as_tensor(a, dtype=dtype, device=self.device)
        ti = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.device)
        self.owner = ti(owner)
        self.neighbour = ti(neighbour)
        self.own_int = self.owner[:n_int]
        self.Sf = t(Sf)
        self.magSf = t(magSf)
        self.nf = t(nf)
        self.Cf = t(Cf)
        self.C = t(C)
        self.V = t(V)
        self.weights = t(weights)
        self.delta = t(delta)
        self.delta_coeffs = t(delta_coeffs)
        self.nonorth_delta_coeffs = t(nonorth)
        self.nonorth_correction_vectors = t(corr)

        self.patches: list[Patch] = []
        for i, (name, d) in enumerate(boundary):
            groups = d.get("inGroups", [])
            if isinstance(groups, str):
                inner = groups[groups.find("(") + 1 : groups.rfind(")")]
                groups = inner.split()
            elif not isinstance(groups, list):
                groups = [str(groups)]
            p = Patch(
                name=name,
                type=str(d["type"]),
                start=int(d["startFace"]),
                size=int(d["nFaces"]),
                in_groups=[str(g) for g in groups],
                index=i,
            )
            if p.type.startswith(("cyclic", "processor", "nonConformal")):
                raise NotImplementedError(f"coupled patch {p.name}: {p.type}")
            p.face_cells = self.owner[p.start : p.start + p.size]
            self.patches.append(p)
        self.fv_patches = [p for p in self.patches if not p.is_empty]
        # 有効な境界面（empty を除く）の面番号
        if self.fv_patches:
            self.fv_boundary_faces = torch.cat(
                [torch.arange(p.start, p.start + p.size, device=self.device) for p in self.fv_patches]
            )
        else:
            self.fv_boundary_faces = torch.zeros(0, dtype=torch.long, device=self.device)
        # 2D 判定：empty パッチがあれば、その法線方向は解かない（OpenFOAM の solutionD）
        self.empty_directions = self._detect_empty_directions(nf)
        self.cell_zones: dict[str, torch.Tensor] = {}
        for name, cells in (cell_zones or {}).items():
            ids = torch.as_tensor(np.asarray(cells.cpu() if isinstance(cells, torch.Tensor) else cells),
                                  dtype=torch.long, device=self.device)
            ids = torch.unique(ids)  # 昇順・重複なし
            if len(ids) and (int(ids[0]) < 0 or int(ids[-1]) >= self.n_cells):
                raise ValueError(f"cell zone {name!r} has a cell label outside 0..{self.n_cells - 1}")
            self.cell_zones[str(name)] = ids

    # ------------------------------------------------------------------
    def _detect_empty_directions(self, nf: np.ndarray) -> list[int]:
        dirs: list[int] = []
        for p in self.patches:
            if p.is_empty and p.size > 0:
                n = np.abs(nf[p.start : p.start + p.size]).mean(0)
                k = int(np.argmax(n))
                if n[k] > 0.99 and k not in dirs:
                    dirs.append(k)
        return sorted(dirs)

    @property
    def n_dims(self) -> int:
        return 3 - len(self.empty_directions)

    def patch(self, name: str) -> Patch:
        for p in self.patches:
            if p.name == name:
                return p
        raise KeyError(f"patch {name!r} not found")

    def patch_index(self, name: str) -> int:
        return self.patch(name).index

    def to(self, device=None, dtype=None) -> FvMesh:
        """別デバイス・精度に移す（幾何量を作り直す）。"""
        boundary = [
            (p.name, {"type": p.type, "startFace": p.start, "nFaces": p.size, "inGroups": p.in_groups})
            for p in self.patches
        ]
        return FvMesh(
            self.points_np,
            self.faces_np,
            self.owner_np,
            self.neighbour_np,
            boundary,
            device=device or self.device,
            dtype=dtype or self.dtype,
            path=self.path,
            cell_zones=self.cell_zones,
        )

    def zone_mask(self, *names: str) -> torch.Tensor:
        """指定したゾーンのどれかに入るセルを True にした (C,) の bool。"""
        mask = torch.zeros(self.n_cells, dtype=torch.bool, device=self.device)
        for name in names:
            if name not in self.cell_zones:
                raise KeyError(f"cell zone {name!r} not found; available: {sorted(self.cell_zones)}")
            mask[self.cell_zones[name]] = True
        return mask

    def summary(self) -> str:
        lines = [
            f"cells={self.n_cells} faces={self.n_faces} internalFaces={self.n_internal_faces} points={self.n_points}",
            f"volume={float(self.V.sum()):.6e} m3  min/max V={float(self.V.min()):.3e}/{float(self.V.max()):.3e}",
        ]
        for p in self.patches:
            lines.append(f"  patch {p.name:<16} type={p.type:<10} faces={p.size}")
        for name, cells in self.cell_zones.items():
            lines.append(f"  cellZone {name:<13} cells={len(cells)}")
        return "\n".join(lines)


def read_polymesh(case_dir: str | Path, device="cpu", dtype=torch.float64, region: str | None = None) -> FvMesh:
    """``<case>/constant/polyMesh`` を読んで ``FvMesh`` を作る。"""
    case_dir = Path(case_dir)
    mesh_dir = case_dir / "constant" / (f"{region}/polyMesh" if region else "polyMesh")
    _, points = read_foam_file(mesh_dir / "points", list_type="vector")
    hdr, faces = read_foam_file(mesh_dir / "faces", list_type="face")
    if hdr is not None and str(hdr.get("class", "")) == "faceCompactList" and not isinstance(faces, list):
        raise ValueError("unexpected faceCompactList content")
    _, owner = read_foam_file(mesh_dir / "owner", list_type="label")
    _, neighbour = read_foam_file(mesh_dir / "neighbour", list_type="label")
    _, boundary = read_foam_file(mesh_dir / "boundary", list_type="boundary")
    zones = None
    if (mesh_dir / "cellZones").exists() or (mesh_dir / "cellZones.gz").exists():
        # cellZones は boundary と同じ「名前 { … }」の並び。cellLabels は List<label>
        _, entries = read_foam_file(mesh_dir / "cellZones", list_type="boundary")
        zones = {name: np.asarray(d.get("cellLabels", []), dtype=np.int64).reshape(-1) for name, d in entries}
    return FvMesh(points, faces, owner, neighbour, boundary, device=device, dtype=dtype, path=case_dir,
                  cell_zones=zones)
