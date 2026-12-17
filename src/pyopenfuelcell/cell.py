"""燃料電池・電解セルの形状（主メッシュ・領域）と、ソルバーの作成。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pyopenfoam.mesh import FvMesh
from pyopenfoam.meshgen import _label_list, _write_list, write_cell_zones, write_polymesh

from .geometry import PlanarSpec, planar_mesh
from .materials import CellProperties, properties_for
from .regions import Region, RegionSpec, build_regions, sofc_regions

__all__ = ["Electrolyzer", "FuelCell"]

_CELL_TYPES = ("SOFC", "SOFC_surface", "SOFC_CO_H2", "SOEC", "HTPEMFC", "HTPEMEC", "PEMFC", "PEMFC_surface", "PEMEC",
               "hydrogenPump")


class FuelCell:
    """主メッシュ（材料ゾーン付き）と、それに重なる領域（部分メッシュ）。``FuelCell.planar(...)`` で作る。

    ``cell_type``：燃料電池は ``"SOFC"``・``"SOFC_surface"``（面反応）・``"SOFC_CO_H2"``（CO と H2 の混合燃料）・
    ``"HTPEMFC"``・``"PEMFC"``・``"PEMFC_surface"``（空気側二相流）、電解は ``"SOEC"``・``"HTPEMEC"``・``"PEMEC"``。
    水素ポンプは ``"hydrogenPump"``。
    既定の材料と運転条件（電流の向き、入口の組成、反応、重力など）は ``materials`` を参照。
    """

    default_cell_type = "SOFC"

    def __init__(self, mesh: FvMesh, region_specs: list[RegionSpec], *, cell_type: str | None = None,
                 properties: CellProperties | None = None, spec: PlanarSpec | None = None):
        cell_type = cell_type or self.default_cell_type
        if cell_type not in _CELL_TYPES:
            raise ValueError(f"cell_type must be one of {_CELL_TYPES}")
        self.mesh = mesh
        self.cell_type = cell_type
        self.region_specs = region_specs
        self.properties = properties or properties_for(cell_type)
        self.spec = spec
        self._regions: dict[str, Region] | None = None

    @classmethod
    def planar(cls, *, cell_type: str | None = None, dimension: int = 3, device="cpu", dtype=torch.float64,
               properties: CellProperties | None = None, **dimensions) -> FuelCell:
        """平板セル。寸法 [m] と分割数は ``PlanarSpec`` のフィールド名で与える（既定は openFuelCell2 の SOFC 例題）。

        例：``FuelCell.planar(length=0.1, channel_width=2e-3, anode_thickness=500e-6, cells_length=80)``
        """
        unknown = set(dimensions) - set(PlanarSpec.__dataclass_fields__)
        if unknown:
            raise TypeError(f"unknown planar cell parameters: {sorted(unknown)}")
        if (cell_type or cls.default_cell_type) in ("PEMFC", "PEMFC_surface"):
            dimensions.setdefault("cells_electrolyte", 10)
        elif (cell_type or cls.default_cell_type) == "PEMEC":
            dimensions.setdefault("electrolyte_thickness", 30e-6)
        spec = PlanarSpec(dimension=dimension, **dimensions)
        mesh = planar_mesh(spec, device=device, dtype=dtype)
        specs = sofc_regions(set(mesh.cell_zones))
        if (cell_type or cls.default_cell_type) in ("SOFC_surface", "PEMFC_surface"):
            # 触媒層は多孔質の輸送層として残す。電位の部分メッシュは使わない。
            specs = [r for r in specs if r.kind != "electric"]
        return cls(mesh, specs, cell_type=cell_type, properties=properties, spec=spec)

    # ------------------------------------------------------------------ 領域
    @property
    def regions(self) -> dict[str, Region]:
        if self._regions is None:
            self._regions = build_regions(self.mesh, self.region_specs)
        return self._regions

    def to(self, device=None, dtype=None) -> FuelCell:
        """メッシュを別のデバイス・精度に移す（部分メッシュは作り直す）。自分自身を返す。"""
        self.mesh = self.mesh.to(device=device, dtype=dtype)
        self._regions = None
        return self

    def region(self, name: str) -> Region:
        return self.regions[name]

    @property
    def dimension(self) -> int:
        return self.mesh.n_dims

    def summary(self) -> str:
        lines = [f"{self.cell_type} cell", "main mesh:", self.mesh.summary(), "regions:"]
        for r in self.regions.values():
            patches = ", ".join(f"{p.name}({p.size})" for p in r.mesh.patches if not p.is_empty)
            lines.append(f"  {r.name:<12} {r.kind:<8} cells={r.mesh.n_cells:<7} patches: {patches}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ 書き出し
    def write(self, case_dir) -> Path:
        """主メッシュと全領域の polyMesh・cellZones を書く（OpenFOAM の多領域の形）。

        各領域の ``constant/<領域>/polyMesh/cellRegionAddressing`` に、部分メッシュのセル → 主メッシュのセルを書く
        （OpenFOAM の splitMeshRegions と同じ名前）。ParaView で開くための ``cell.foam`` も置く。
        """
        case_dir = Path(case_dir)

        def write_one(mesh, region=None):
            b = [(p.name, {"type": p.type, "startFace": p.start, "nFaces": p.size}) for p in mesh.patches]
            d = write_polymesh(case_dir, mesh.points_np, mesh.faces_np, mesh.owner_np, mesh.neighbour_np, b, region)
            write_cell_zones(case_dir, mesh.cell_zones, region)
            return d

        write_one(self.mesh)
        for r in self.regions.values():
            d = write_one(r.mesh, r.name)
            labels = r.sub.cell_map.cpu().numpy()
            _write_list(d / "cellRegionAddressing", "labelList", "cellRegionAddressing", _label_list(labels),
                        len(labels))
        (case_dir / "cell.foam").touch()
        return case_dir

    # ------------------------------------------------------------------ 表示
    def zone_ids(self) -> tuple[np.ndarray, list[str]]:
        """主メッシュのセルごとのゾーン番号と、ゾーン名の並び。"""
        names = list(self.mesh.cell_zones)
        ids = np.full(self.mesh.n_cells, -1)
        for k, name in enumerate(names):
            ids[self.mesh.cell_zones[name].cpu().numpy()] = k
        return ids, names

    def view_mesh(self, *, save=None, show=True, show_edges=True):
        """材料ゾーンで色分けした主メッシュを表示する（pyvista が必要）。"""
        from pycatalyticfoam.visualization.mesh import mesh_to_pyvista, plotter

        ids, names = self.zone_ids()
        grid = mesh_to_pyvista(self.mesh, {"zone": ids})
        p = plotter(show)
        p.add_mesh(grid, scalars="zone", show_edges=show_edges, cmap="tab10",
                   scalar_bar_args={"title": "zone: " + ", ".join(f"{k}={n}" for k, n in enumerate(names))})
        if save:
            p.screenshot(str(save))
        if show:
            p.show()
        return p

    # ------------------------------------------------------------------ ソルバー
    def solver(self, **kwargs):
        """ソルバー（``FuelCellSolver``）を作る。引数は ``FuelCellSolver`` を参照。"""
        from .solver import FuelCellSolver

        return FuelCellSolver(self, **kwargs)


class Electrolyzer(FuelCell):
    """電解セル（既定は SOEC。``cell_type="HTPEMEC"`` で高温 PEM、``cell_type="PEMEC"`` で低温 PEM の電解）。``FuelCell`` と同じで、既定の
    ``cell_type`` と材料・運転条件（``soec_properties``、上流 run/SOEC）が違う。"""

    default_cell_type = "SOEC"
