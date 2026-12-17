"""主メッシュと重なる部分メッシュ（領域）の定義と切り出し。

openFuelCell2 と同じ考え方：主メッシュ（全体）で熱を解き、部分メッシュで流れ・化学種（流体）と
電位（電子・イオン）を解く。部分メッシュは主メッシュの材料ゾーンを組み合わせて作る。
領域の種類：
- ``fluid``：ガスが流れる流路と多孔質の電極（燃料 ``fuel``、空気 ``air``）
- ``solid``：電解質、interconnect（等温では方程式を解かない）
- ``electric``：電子の導体（``phiEA``：燃料極側、``phiEC``：空気極側）とイオンの導体（``phiI``）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pyopenfoam.mesh import FvMesh
from pyopenfoam.subset import SubMesh, subset_mesh

__all__ = ["Region", "RegionSpec", "build_regions", "laplacian_scheme", "sofc_regions"]


ORTHOGONAL_TOLERANCE = 1e-9  # 非直交補正のベクトルの大きさがこれ以下なら直交の格子とみなす（平板の格子は丸めの 5e-12 程度）


def laplacian_scheme(mesh: FvMesh, mode: str = "auto") -> str:
    """ラプラシアン・面の法線勾配の補正の方式。

    ``"auto"``（既定）：直交の格子では補正を省く（``uncorrected``）。平板の格子の補正は丸め誤差（相対 1e-12 程度）
    だけなので、結果はほぼ同じで、補正の陽的な勾配の計算（電位の行列の組み立ての約 6 割）が要らなくなる。
    ``"always"``：上流（OpenFOAM v2606 の ``corrected``）と同じく常に非直交補正を計算する。
    """
    if mode == "always":
        return "corrected"
    if mode != "auto":
        raise ValueError("nonorth_correction must be 'always' or 'auto'")
    cached = getattr(mesh, "_pyofc_orthogonal", None)
    if cached is None:
        cached = bool(mesh.nonorth_correction_vectors.abs().max() <= ORTHOGONAL_TOLERANCE)
        mesh._pyofc_orthogonal = cached
    return "uncorrected" if cached else "corrected"


@dataclass(frozen=True)
class RegionSpec:
    """領域の名前・種類・材料ゾーン。``z_side`` を与えると z < 0（"anode"）か z > 0（"cathode"）のセルだけにする
    （openFuelCell2 の ``topoSetDict.phiE`` の boxToCell と同じ。interconnect を両側に分けるのに使う）。"""

    name: str
    kind: str
    zones: tuple[str, ...]
    z_side: str | None = None


@dataclass
class Region:
    spec: RegionSpec
    sub: SubMesh

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def mesh(self) -> FvMesh:
        return self.sub.mesh


def sofc_regions(zones: set[str]) -> list[RegionSpec]:
    """平板 SOFC/SOEC の領域（openFuelCell2 の run/SOFC と同じ組み合わせ）。2 次元で interconnect が無ければ省く。"""
    has_ic = "interconnect" in zones
    ic = ("interconnect",) if has_ic else ()
    specs = [
        RegionSpec("fuel", "fluid", ("achannel", "anode", "ampl", "acl")),
        RegionSpec("air", "fluid", ("cchannel", "cathode", "cmpl", "ccl")),
        RegionSpec("electrolyte", "solid", ("electrolyte",)),
    ]
    if has_ic:
        specs.append(RegionSpec("interconnect", "solid", ("interconnect",)))
    specs += [
        RegionSpec("phiEA", "electric", ic + ("anode", "ampl", "acl"), "anode"),
        RegionSpec("phiEC", "electric", ic + ("cathode", "cmpl", "ccl"), "cathode"),
        RegionSpec("phiI", "electric", ("acl", "electrolyte", "ccl")),
    ]
    return specs


def build_regions(mesh: FvMesh, specs: list[RegionSpec], device=None) -> dict[str, Region]:
    """主メッシュから領域ごとの部分メッシュを切り出す。露出面のパッチは ``<領域>_to_<反対側のゾーン>``。"""
    labels = np.empty(mesh.n_cells, dtype=object)
    labels[:] = "none"
    for name, cells in mesh.cell_zones.items():
        labels[cells.cpu().numpy()] = name
    zc = mesh.C[:, 2].cpu().numpy()
    out = {}
    for spec in specs:
        mask = mesh.zone_mask(*spec.zones).cpu().numpy()
        if spec.z_side == "anode":
            mask &= zc < 0
        elif spec.z_side == "cathode":
            mask &= zc > 0
        elif spec.z_side is not None:
            raise ValueError("z_side must be None, 'anode' or 'cathode'")
        sub = subset_mesh(mesh, mask, neighbour_labels=labels, prefix=spec.name, device=device)
        out[spec.name] = Region(spec, sub)
    return out


def cell_link(src: Region, dst: Region, cells: torch.Tensor | None = None) -> torch.Tensor:
    """``src`` の部分メッシュのセル（既定は全部）に重なる ``dst`` のセル番号（無ければ -1）。"""
    main = src.sub.cell_map if cells is None else src.sub.cell_map[cells]
    return dst.sub.parent_to_sub[main]
