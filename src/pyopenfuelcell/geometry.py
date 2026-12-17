"""平板型セルの構造格子（主メッシュ）の生成。

openFuelCell2 の ``run/SOFC/system/blockMeshDict`` と同じ層構成・材料ゾーン・パッチを、寸法と分割数から作る。
座標（SI、m）：
- x：流れの方向（0〜``length``）。
- y：流路の幅の方向。中央に流路、両側に半分ずつリブ（``-pitch/2``〜``pitch/2``、pitch = 流路幅 + リブ幅）。
- z：積層の方向。電解質の中心が z = 0。z < 0 が燃料極（アノード）側、z > 0 が空気極（カソード）側。

層（下から）：interconnect の板、燃料流路（両側はリブ＝interconnect）、anode（支持層・拡散層）、ampl、acl（触媒層）、
electrolyte、ccl、cmpl、cathode、空気流路（両側はリブ）、interconnect の板。厚さ 0 の層は作らない。

2 次元（``dimension=2``、x–z 断面）では y 方向を 1 セルにして前後を empty にする。リブと interconnect の板は
作れないので省き、流路の外側の面は壁（``fuelWall``・``airWall``）にする。電子の領域は電極だけになり、集電体の
境界は電極が流路に接する面（電子の部分メッシュの露出面）に置く（理想的な集電）。

境界層メッシュ（``boundary_layer=True``）：流路の壁の近くに、壁から離れるほど厚くなるセルの層を入れる。対象の壁は
``boundary_layer_walls`` から選ぶ：``"electrode"``（流路と電極の界面）、``"outer"``（流路の外側の面。3 次元は
interconnect の板、2 次元は ``fuelWall``・``airWall``）、``"rib"``（3 次元の流路の両側のリブの面）。構造格子なので、
層は格子の線に沿って同じ帯・同じ層の全体に通る（z の層はリブの帯にも、y の層は流路の帯の電極・電解質にも入る）。
層の数 ``boundary_layer_layers``、厚さの比 ``boundary_layer_growth``（外側の層 / 内側の層）、第一層の厚さ
``boundary_layer_first_height``。第一層を与えなければ、一番外側の層が中央の等間隔のセルと同じ厚さになるように決める
（なめらかにつながる）。中央の等間隔の部分の分割数は ``cells_channel_height``・``cells_channel_width`` のまま。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from pyopenfoam.meshgen import block_fv_mesh

__all__ = ["Layer", "PlanarSpec", "boundary_layer_heights", "planar_block_dict", "planar_mesh",
           "write_block_mesh_dict"]

# x-min, x-max, y-min, y-max, z-min, z-max（pyopenfoam.meshgen.HEX_FACES の順）
_X0, _X1, _Y0, _Y1, _Z0, _Z1 = range(6)
_HEX = [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]


@dataclass
class Layer:
    """積層の 1 層。``zone`` は流路の帯での材料ゾーン、``rib_zone`` はリブの帯での材料ゾーン。"""

    zone: str
    thickness: float  # [m]
    cells: int
    rib_zone: str | None = None  # None なら全幅が zone
    grading: float = 1.0  # z の拡大率（上の端のセル / 下の端のセル。blockMesh の simpleGrading と同じ）


@dataclass
class PlanarSpec:
    """平板セルの寸法（SI）と分割数。既定値は openFuelCell2 の SOFC 例題と同じ。"""

    dimension: int = 3
    length: float = 40e-3  # 流れの方向の長さ [m]
    channel_width: float = 1.0e-3  # [m]
    rib_width: float = 1.0e-3  # 両側のリブの合計 [m]（片側 rib_width/2）
    interconnect_thickness: float = 1.0e-3  # 流路の外側の板 [m]
    fuel_channel_height: float = 1.0e-3
    air_channel_height: float = 1.0e-3
    anode_thickness: float = 200e-6  # 支持層・拡散層 [m]
    anode_mpl_thickness: float = 20e-6
    anode_cl_thickness: float = 20e-6
    electrolyte_thickness: float = 20e-6
    cathode_cl_thickness: float = 20e-6
    cathode_mpl_thickness: float = 20e-6
    cathode_thickness: float = 200e-6
    cells_length: int = 40
    cells_channel_width: int = 10
    cells_rib: int = 5  # 片側のリブ
    cells_interconnect: int = 5
    cells_channel_height: int = 10
    cells_electrode: int = 5  # anode・cathode
    cells_mpl: int = 5
    cells_cl: int = 5
    cells_electrolyte: int = 5
    flow: str = "co"  # "co"：燃料と空気とも x = 0 から、"counter"：空気は x = length から
    boundary_layer: bool | str = False  # True（"auto" も同じ）で流路の壁の近くに境界層メッシュを入れる
    boundary_layer_layers: int = 5
    boundary_layer_growth: float = 1.2  # 外側の層の厚さ / 内側の層の厚さ
    boundary_layer_first_height: float | None = None  # None：一番外側の層を中央のセルと同じ厚さにする
    boundary_layer_walls: tuple = ("electrode", "outer", "rib")
    extra: dict = field(default_factory=dict)

    def layers(self) -> list[Layer]:
        three_d = self.dimension == 3
        out = []
        if three_d:
            out.append(Layer("interconnect", self.interconnect_thickness, self.cells_interconnect))
        out.append(Layer("achannel", self.fuel_channel_height, self.cells_channel_height,
                         "interconnect" if three_d else None))
        out += [
            Layer("anode", self.anode_thickness, self.cells_electrode),
            Layer("ampl", self.anode_mpl_thickness, self.cells_mpl),
            Layer("acl", self.anode_cl_thickness, self.cells_cl),
            Layer("electrolyte", self.electrolyte_thickness, self.cells_electrolyte),
            Layer("ccl", self.cathode_cl_thickness, self.cells_cl),
            Layer("cmpl", self.cathode_mpl_thickness, self.cells_mpl),
            Layer("cathode", self.cathode_thickness, self.cells_electrode),
        ]
        out.append(Layer("cchannel", self.air_channel_height, self.cells_channel_height,
                         "interconnect" if three_d else None))
        if three_d:
            out.append(Layer("interconnect", self.interconnect_thickness, self.cells_interconnect))
        return [layer for layer in out if layer.thickness > 0]


_BL_WALLS = ("electrode", "outer", "rib")


def boundary_layer_heights(length: float, core_cells: int, layers: int, growth: float,
                           first_height: float | None = None, *, walls: int = 2) -> np.ndarray:
    """長さ ``length`` の区間の両端（``walls`` = 1 なら片端）に入れる境界層の各層の厚さ [m]（壁から順）。

    ``first_height`` が無ければ、一番外側の層の厚さが中央の等間隔のセル（``core_cells`` 個）の幅と同じになるように決める。
    """
    if layers < 1 or growth <= 0:
        raise ValueError("boundary_layer_layers must be >= 1 and boundary_layer_growth > 0")
    ratios = growth ** np.arange(layers)
    if first_height is None:
        first_height = length / (core_cells * ratios[-1] + walls * ratios.sum())
    h = first_height * ratios
    if walls * h.sum() >= 0.5 * length:
        raise ValueError(f"boundary layers ({walls} x {h.sum():.3g} m) leave less than half of the "
                         f"{length:.3g} m channel for the core cells")
    return h


def _split(thickness, cells, heights, lo: bool, hi: bool):
    """区間を（下の境界層、中央、上の境界層）の (厚さ, 分割数, 拡大率) に分ける。"""
    n, total = len(heights), float(heights.sum())
    expansion = float(heights[-1] / heights[0])
    core = thickness - total * (int(lo) + int(hi))
    parts = []
    if lo:
        parts.append((total, n, expansion))
    parts.append((core, cells, 1.0))
    if hi:
        parts.append((total, n, 1.0 / expansion))
    return parts


# 主メッシュの材料ゾーンが属する「側」。境界パッチの名前に使う
_SIDE = {"anode": "anode", "ampl": "anode", "acl": "anode", "electrolyte": "electrolyte",
         "ccl": "cathode", "cmpl": "cathode", "cathode": "cathode", "interconnect": "interconnect",
         "achannel": "fuel", "cchannel": "air"}


def planar_mesh(spec: PlanarSpec, device="cpu", dtype=torch.float64):
    """主メッシュ（``FvMesh``、材料ゾーン付き）を作る。"""
    return block_fv_mesh(planar_block_dict(spec), device=device, dtype=dtype)


def planar_block_dict(spec: PlanarSpec) -> dict:
    """主メッシュの blockMeshDict の中身（``vertices``・``blocks``・``boundary``。単位は m）。

    ``write_block_mesh_dict`` で OpenFOAM の blockMesh に渡せる形に書ける（C++ 版で同じ格子を作るため）。
    """
    if spec.dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if spec.flow not in ("co", "counter"):
        raise ValueError("flow must be 'co' or 'counter'")
    layers = spec.layers()
    for layer in layers:
        if layer.thickness < 0 or layer.cells < 1:
            raise ValueError(f"layer {layer.zone}: thickness must be >= 0 and cells >= 1")
    bl = spec.boundary_layer
    if bl not in (False, True, "auto"):
        raise ValueError("boundary_layer must be False, True or 'auto'")
    walls = set(spec.boundary_layer_walls) if bl else set()
    if walls - set(_BL_WALLS):
        raise ValueError(f"boundary_layer_walls must be a subset of {_BL_WALLS}")
    bl_args = (spec.boundary_layer_layers, spec.boundary_layer_growth, spec.boundary_layer_first_height)
    if walls & {"electrode", "outer"}:
        # 流路の層を（境界層、中央、境界層）に分ける。燃料の流路は下が外側の面・上が電極、空気の流路はその逆
        split = []
        for layer in layers:
            if layer.zone not in ("achannel", "cchannel"):
                split.append(layer)
                continue
            fuel = layer.zone == "achannel"
            lo = ("outer" if fuel else "electrode") in walls
            hi = ("electrode" if fuel else "outer") in walls
            h = boundary_layer_heights(layer.thickness, layer.cells, *bl_args, walls=int(lo) + int(hi))
            split += [Layer(layer.zone, t, n, layer.rib_zone, g) for t, n, g in _split(layer.thickness, layer.cells,
                                                                                       h, lo, hi)]
        layers = split
    # z の層の境界（電解質の中心を 0 にする）
    z = np.concatenate([[0.0], np.cumsum([layer.thickness for layer in layers])])
    k_el = next(i for i, layer in enumerate(layers) if layer.zone == "electrolyte")
    z -= 0.5 * (z[k_el] + z[k_el + 1])
    # y の帯：(幅, 分割数, リブか)
    # y の帯：(幅, 分割数, リブか, 拡大率)
    if spec.dimension == 3:
        half_rib = 0.5 * spec.rib_width
        if "rib" in walls:
            h = boundary_layer_heights(spec.channel_width, spec.cells_channel_width, *bl_args)
            bands = [(t, n, False, g) for t, n, g in _split(spec.channel_width, spec.cells_channel_width, h, True, True)]
        else:
            bands = [(spec.channel_width, spec.cells_channel_width, False, 1.0)]
        if half_rib > 0:
            bands = [(half_rib, spec.cells_rib, True, 1.0), *bands, (half_rib, spec.cells_rib, True, 1.0)]
    else:
        bands = [(spec.channel_width, 1, False, 1.0)]
    y = np.concatenate([[0.0], np.cumsum([b[0] for b in bands])])
    y -= 0.5 * y[-1]
    xs = np.array([0.0, spec.length])

    ny, nz = len(y), len(z)

    def vid(i, j, k):
        return (k * ny + j) * 2 + i

    vertices = [(xs[i], y[j], z[k]) for k in range(nz) for j in range(ny) for i in range(2)]
    blocks, block_zone, block_faces = [], [], []
    for k, layer in enumerate(layers):
        for j, (_, ncy, rib, gy) in enumerate(bands):
            zone = layer.rib_zone if (rib and layer.rib_zone) else layer.zone
            v = [vid(0, j, k), vid(1, j, k), vid(1, j + 1, k), vid(0, j + 1, k),
                 vid(0, j, k + 1), vid(1, j, k + 1), vid(1, j + 1, k + 1), vid(0, j + 1, k + 1)]
            blocks.extend(["hex", v, zone, (spec.cells_length, ncy, layer.cells), "simpleGrading",
                           (1, gy, layer.grading)])
            block_zone.append(zone)
            block_faces.append([[v[q] for q in face] for face in _HEX])

    patches: dict[str, tuple[str, list]] = {}

    def add(name, typ, face):
        patches.setdefault(name, (typ, []))[1].append(face)

    nb = len(bands)
    air_inlet = _X0 if spec.flow == "co" else _X1
    for b, (zone, faces) in enumerate(zip(block_zone, block_faces)):
        k, j = divmod(b, nb)
        side = _SIDE[zone]
        for s in (_X0, _X1):
            if zone == "achannel":
                add("fuelInlet" if s == _X0 else "fuelOutlet", "patch", faces[s])
            elif zone == "cchannel":
                add("airInlet" if s == air_inlet else "airOutlet", "patch", faces[s])
            else:
                add(f"{side}Sides", "patch", faces[s])
        for s, edge in ((_Y0, j == 0), (_Y1, j == nb - 1)):
            if not edge:
                continue
            if spec.dimension == 2:
                add("frontAndBack", "empty", faces[s])
            else:
                add(f"{side}Sides", "patch", faces[s])
        if k == 0:
            add("interconnect1" if spec.dimension == 3 else "fuelWall", "patch" if spec.dimension == 3 else "wall",
                faces[_Z0])
        if k == len(layers) - 1:
            add("interconnect0" if spec.dimension == 3 else "airWall", "patch" if spec.dimension == 3 else "wall",
                faces[_Z1])

    boundary = {name: {"type": typ, "faces": faces} for name, (typ, faces) in patches.items()}
    return {"vertices": vertices, "blocks": blocks, "boundary": boundary}


def write_block_mesh_dict(path, d: dict) -> None:
    """``planar_block_dict`` の結果を blockMeshDict（OpenFOAM の書式）に書く。"""
    lines = ["FoamFile", "{", "    version     2.0;", "    format      ascii;", "    class       dictionary;",
             "    object      blockMeshDict;", "}", "", "scale 1;", "", "vertices", "("]
    lines += [f"    ({' '.join(repr(float(x)) for x in v)})" for v in d["vertices"]]
    lines += [");", "", "blocks", "("]
    b = d["blocks"]
    for i in range(0, len(b), 6):
        _, verts, zone, cells, grading_type, grading = b[i:i + 6]
        lines.append(f"    hex ({' '.join(str(int(q)) for q in verts)}) {zone} ({' '.join(str(int(n)) for n in cells)}) "
                     f"{grading_type} ({' '.join(repr(float(g)) for g in grading)})")
    lines += [");", "", "edges", "(", ");", "", "boundary", "("]
    for name, patch in d["boundary"].items():
        lines += [f"    {name}", "    {", f"        type {patch['type']};", "        faces", "        ("]
        lines += [f"            ({' '.join(str(int(q)) for q in face)})" for face in patch["faces"]]
        lines += ["        );", "    }"]
    lines += [");", "", "mergePatchPairs", "(", ");", ""]
    Path(path).write_text("\n".join(lines))
