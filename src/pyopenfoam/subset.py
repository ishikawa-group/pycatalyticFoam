"""部分メッシュの切り出し（OpenFOAM ``fvMeshSubset`` / ``splitMeshRegions`` と同じ規則）。

主メッシュのセルの一部から独立した ``FvMesh`` を作り、主メッシュとの間のセル・面の写像を持つ。
燃料電池のように、主メッシュ（全体、熱）と重なり合う部分メッシュ（流体・電子・イオンの各領域）を
行き来するときに使う。

規則：
- セル番号は主メッシュの番号の昇順を保つ（単調な付け替え）。そのため内部面の並び（owner 昇順、
  同じ owner では neighbour 昇順）もそのまま保たれる。
- 主メッシュの境界面は、そのセルが部分メッシュに入っていれば元のパッチに残す（空になったパッチは除く。
  ``empty`` は残す）。
- 主メッシュの内部面のうち片側のセルだけが部分メッシュに入る面は、新しい境界面になる（「露出面」）。
  部分メッシュ側のセルが主メッシュで neighbour だった面は向きを反転する（OpenFOAM ``face::reverseFace``：
  最初の頂点を残して残りを逆順）。面の法線は常に部分メッシュの外向き。
- 露出面のパッチ名は、反対側のセルのラベル（ゾーン名など）ごとに ``<prefix>_to_<label>``
  （``splitMeshRegions`` と同じ付け方）か、1 つの名前にまとめる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .mesh import FvMesh

__all__ = ["SubMesh", "subset_mesh"]


@dataclass
class SubMesh:
    """切り出した部分メッシュと主メッシュとの写像。

    - ``mesh``：部分メッシュ（``FvMesh``）
    - ``cell_map (Cs,)``：部分メッシュのセル → 主メッシュのセル
    - ``face_map (Fs,)``：部分メッシュの面 → 主メッシュの面
    - ``flipped (Fs,)``：部分メッシュの面の向きが主メッシュの面と逆なら True（露出面の一部）
    - ``parent_cells``：主メッシュのセル数
    """

    mesh: FvMesh
    cell_map: torch.Tensor
    face_map: torch.Tensor
    flipped: torch.Tensor
    parent_cells: int

    @property
    def parent_to_sub(self) -> torch.Tensor:
        """主メッシュのセル → 部分メッシュのセル（入っていなければ -1）。(C,) long。"""
        out = torch.full((self.parent_cells,), -1, dtype=torch.long, device=self.cell_map.device)
        out[self.cell_map] = torch.arange(len(self.cell_map), device=self.cell_map.device)
        return out

    def restrict(self, parent_values: torch.Tensor) -> torch.Tensor:
        """主メッシュのセルの値を部分メッシュのセルへ写す（先頭の次元がセル）。"""
        return parent_values[self.cell_map]

    def scatter(self, sub_values: torch.Tensor, parent_values: torch.Tensor) -> torch.Tensor:
        """部分メッシュのセルの値を主メッシュのセルの値に書き込んだ新しいテンソルを返す（他のセルは元の値）。"""
        out = parent_values.clone()
        out[self.cell_map] = sub_values
        return out


def _reverse_face(f: np.ndarray) -> np.ndarray:
    return np.concatenate([f[:1], f[:0:-1]])


def subset_mesh(
    mesh: FvMesh,
    cells,
    *,
    exposed_patch: str = "oldInternalFaces",
    exposed_type: str = "patch",
    neighbour_labels=None,
    prefix: str | None = None,
    device=None,
    dtype=None,
) -> SubMesh:
    """主メッシュ ``mesh`` のセル ``cells``（bool マスク (C,) かセル番号の並び）から部分メッシュを作る。

    neighbour_labels：主メッシュのセルごとのラベル（長さ C の文字列の並び。例：材料ゾーン名）。与えると、
    露出面を反対側のセルのラベルごとに ``<prefix>_to_<label>`` という名前のパッチに分ける（ラベルの辞書順）。
    与えなければ露出面は ``exposed_patch`` の 1 つにまとめる。パッチの型はどちらも ``exposed_type``。
    部分メッシュに入るゾーン（``mesh.cell_zones``）は、入ったセルだけに絞って引き継ぐ。
    """
    n_cells = mesh.n_cells
    if isinstance(cells, torch.Tensor):
        cells = cells.detach().cpu().numpy()
    cells = np.asarray(cells)
    if cells.dtype == bool:
        if cells.shape != (n_cells,):
            raise ValueError("cell mask must have one entry per parent cell")
        inside = cells
    else:
        inside = np.zeros(n_cells, dtype=bool)
        inside[cells.astype(np.int64)] = True
    if not inside.any():
        raise ValueError("subset contains no cells")
    cell_map = np.flatnonzero(inside)
    new_cell = np.full(n_cells, -1, dtype=np.int64)
    new_cell[cell_map] = np.arange(len(cell_map))

    owner, neighbour = mesh.owner_np, mesh.neighbour_np
    ni = mesh.n_internal_faces
    own_in = inside[owner[:ni]]
    nei_in = inside[neighbour]
    internal = np.flatnonzero(own_in & nei_in)
    exposed_own = np.flatnonzero(own_in & ~nei_in)  # 向きはそのまま
    exposed_nei = np.flatnonzero(~own_in & nei_in)  # 向きを反転

    faces_np = mesh.faces_np

    def face(i):
        return np.asarray(faces_np[i])

    face_ids: list[np.ndarray] = [internal]
    sub_owner: list[np.ndarray] = [new_cell[owner[internal]]]
    flip_parts: list[np.ndarray] = [np.zeros(len(internal), dtype=bool)]
    boundary = []
    start = len(internal)

    def add_patch(name, typ, ids, own, flip):
        nonlocal start
        if len(ids) == 0:  # 部分メッシュに面が残らないパッチは作らない
            return
        face_ids.append(ids)
        sub_owner.append(own)
        flip_parts.append(flip)
        boundary.append((name, {"type": typ, "startFace": start, "nFaces": len(ids)}))
        start += len(ids)

    for p in mesh.patches:
        ids = np.arange(p.start, p.start + p.size)
        ids = ids[inside[owner[ids]]]
        add_patch(p.name, p.type, ids, new_cell[owner[ids]], np.zeros(len(ids), dtype=bool))

    ex_ids = np.concatenate([exposed_own, exposed_nei])
    ex_owner = np.concatenate([new_cell[owner[exposed_own]], new_cell[neighbour[exposed_nei]]])
    ex_other = np.concatenate([neighbour[exposed_own], owner[exposed_nei]])  # 反対側の主メッシュのセル
    ex_flip = np.concatenate([np.zeros(len(exposed_own), bool), np.ones(len(exposed_nei), bool)])
    # 露出面は部分メッシュの owner セル順、同じセルでは主メッシュの面番号順に並べる（決まった順にするため）
    order = np.lexsort((ex_ids, ex_owner))
    ex_ids, ex_owner, ex_other, ex_flip = ex_ids[order], ex_owner[order], ex_other[order], ex_flip[order]
    if neighbour_labels is None:
        add_patch(exposed_patch, exposed_type, ex_ids, ex_owner, ex_flip)
    else:
        labels = np.asarray(neighbour_labels, dtype=object)
        if labels.shape != (n_cells,):
            raise ValueError("neighbour_labels must have one entry per parent cell")
        other_labels = labels[ex_other].astype(str)
        head = prefix if prefix is not None else exposed_patch
        for lab in sorted(set(other_labels.tolist())):
            sel = other_labels == lab
            add_patch(f"{head}_to_{lab}", exposed_type, ex_ids[sel], ex_owner[sel], ex_flip[sel])

    face_map = np.concatenate(face_ids)
    flipped = np.concatenate(flip_parts)
    new_owner = np.concatenate(sub_owner)
    new_neighbour = new_cell[neighbour[internal]]

    # 面の頂点を集め、使う点だけに詰める
    if isinstance(faces_np, np.ndarray) and faces_np.ndim == 2:
        fv = faces_np[face_map].astype(np.int64, copy=True)
        if flipped.any():
            fv[flipped] = np.concatenate([fv[flipped, :1], fv[flipped, :0:-1]], axis=1)
        used = np.unique(fv)
        remap = np.full(mesh.n_points, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        sub_faces = remap[fv]
    else:
        flist = [(_reverse_face(face(i)) if fl else face(i)).astype(np.int64) for i, fl in zip(face_map, flipped)]
        used = np.unique(np.concatenate(flist))
        remap = np.full(mesh.n_points, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        sub_faces = [remap[f] for f in flist]
    points = mesh.points_np[used]

    zones = {}
    for name, ids in mesh.cell_zones.items():
        sub = new_cell[ids.cpu().numpy()]
        sub = sub[sub >= 0]
        if len(sub):
            zones[name] = sub

    dev = mesh.device if device is None else torch.device(device)
    sub_mesh = FvMesh(points, sub_faces, new_owner, new_neighbour, boundary, device=dev,
                      dtype=dtype or mesh.dtype, cell_zones=zones)
    t = lambda a: torch.as_tensor(a, device=dev)
    return SubMesh(sub_mesh, t(cell_map).long(), t(face_map).long(), t(flipped), n_cells)
