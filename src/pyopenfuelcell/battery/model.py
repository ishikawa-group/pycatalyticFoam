"""電池の領域、球内拡散、電極の平衡電位。数値は上流例題の説明用の値（SI）。"""

from __future__ import annotations

import torch

from pyopenfoam.meshgen import HEX_FACES, block_fv_mesh
from pyopenfoam.subset import subset_mesh

# OpenFOAM v2606 の fundamentalConstants.C と etc/controlDict（SI）。
F_CONST = 6.022141793e23 * 1.60218e-19
R_GAS = 6.022141793e23 * 1.38065e-23

# 負極、正極の順。両極で粒子半径・拡散係数・活物質体積率は共通。
RADIUS = 5e-6  # m
D_SOLID = 1e-14  # m²/s
FRACTION = 0.6
AREA_DENSITY = 3 * FRACTION / RADIUS  # m²/m³
C_MAX = (30000.0, 50000.0)  # mol/m³
J_REF = 1.0  # A/m²


def meshes(dimension, ny, nz, device):
    """x 方向に積層し、電子の 2 領域と電解質の連続領域を切り出す。"""
    if dimension not in (2, 3) or min(ny, nz) < 1 or (dimension == 2 and nz != 1):
        raise ValueError("dimension は 2 または 3、ny, nz は正、2 次元は nz=1")
    x = (0, 10e-6, 90e-6, 110e-6, 190e-6, 200e-6)
    vertices = [(xi, y, z) for xi in x for y, z in ((0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01))]
    blocks, walls, ends = [], [], []
    names = ("negativeCollector", "negative", "separator", "positive", "positiveCollector")
    boundary = {}
    for i, (zone, nx) in enumerate(zip(names, (1, 12, 3, 12, 1))):
        v = [4 * i + j for j in (0, 4, 5, 1, 3, 7, 6, 2)]
        blocks.extend(["hex", v, zone, (nx, ny, nz), "simpleGrading", (1, 1, 1)])
        faces = [[v[q] for q in face] for face in HEX_FACES]
        if i == 0:
            boundary["negative"] = {"type": "patch", "faces": [faces[0]]}
        if i == 4:
            boundary["positive"] = {"type": "patch", "faces": [faces[1]]}
        walls.extend(faces[2:4])
        ends.extend(faces[4:])
    if dimension == 2:
        boundary["frontAndBack"] = {"type": "empty", "faces": ends}
    else:
        walls.extend(ends)
    boundary["walls"] = {"type": "wall", "faces": walls}
    main = block_fv_mesh({"vertices": vertices, "blocks": blocks, "boundary": boundary}, device=device)
    zones = main.cell_zones
    solids = [
        subset_mesh(main, torch.cat([zones[name], zones[name + "Collector"]])).mesh
        for name in ("negative", "positive")
    ]
    salt = subset_mesh(main, torch.cat([zones[name] for name in names[1:4]])).mesh
    return main, solids, salt


class Particles:
    """球殻の体積を用いる陰的 Euler 法。線形なので前時刻と表面流束への応答を分離する。"""

    def __init__(self, n, dt, device):
        dr = RADIUS / n
        r = torch.arange(n + 1, dtype=torch.float64, device=device) * dr
        volume = r.pow(3).diff() / 3  # 4π は両辺で相殺
        self.weights = volume / volume.sum()
        conductance = D_SOLID * r[1:-1].square() / dr
        off = torch.diag(conductance, 1)
        matrix = torch.diag(volume / dt + off.sum(0) + off.sum(1)) - off - off.T
        rhs = torch.diag(volume / dt)
        flux = torch.zeros_like(volume)
        flux[-1] = -(RADIUS**2) / F_CONST
        response = torch.linalg.solve(matrix, torch.cat([rhs, flux[:, None]], 1))
        self.euler = response[:, :-1].T.contiguous()
        self.response = response[:, -1]
        # 最外殻中心から表面までの半セル分も拡散で補う。
        self.surface_response = self.response[-1] - dr / (2 * D_SOLID * F_CONST)


class OpenCircuit:
    """上流の U(θ) の折れ線補間。Newton 法用に区間の傾きも返す。"""

    def __init__(self, like):
        self.theta = like.new_tensor([0.01, 0.2, 0.5, 0.8, 0.99])
        self.volts = like.new_tensor([[0.8, 0.2, 0.13, 0.09, 0.06], [4.5, 4.2, 3.9, 3.6, 3.0]])
        self.slopes = self.volts.diff() / self.theta.diff()

    def __call__(self, theta):
        # 両極を 1 行ずつに並べる。表の外は端の値で一定。
        x = theta.view(2, -1)
        index = torch.bucketize(x, self.theta[1:-1])
        slope = self.slopes.gather(1, index)
        value = self.volts.gather(1, index) + slope * (x.clamp(0.01, 0.99) - self.theta[index])
        return value.flatten(), (slope * ((x >= 0.01) & (x <= 0.99))).flatten()
