"""上流 run/CHT/openFuelCell の向流熱交換器。長さは m、温度は K、圧力は Pa。

高温側の空気は温度のみで密度が決まり、低温側の水素は完全気体。どちらも単成分・層流。
電極や電気化学反応を持たず、両流路の SIMPLEC と固体を含む主格子の温度だけを解く。
"""

from __future__ import annotations

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.meshgen import HEX_FACES, block_fv_mesh
from pyopenfoam.schemes import upwind_weights

from .flow import FluidRegion
from .gas import GasMixture
from .materials import CellProperties
from .regions import RegionSpec, build_regions
from .thermal import ThermalModel

__all__ = ["HeatExchanger"]


class _PolynomialAir:
    """constant/hot/thermophysicalProperties の icoPolynomial・hPolynomial・polynomial。"""

    @staticmethod
    def density(p, T, Y):
        """密度 [kg/m³]。圧力補正による変化はゼロ。"""
        return 4.0097 + T * (-0.016954 + T * (3.3057e-5 + T * (-3.0042e-8 + T * 1.0286e-11)))

    @staticmethod
    def cp_mass(T, Y):
        """定圧比熱 [J/(kg K)]。"""
        return 948.76 + T * (0.39171 + T * (-0.00095999 + T * (1.393e-6 - T * 6.2029e-10)))

    @staticmethod
    def viscosity(T, Y):
        """粘度 [Pa s]。"""
        return 1.5061e-6 + T * (6.16e-8 - T * 1.819e-11)

    @staticmethod
    def conductivity(T, Y):
        """熱伝導率 [W/(m K)]。"""
        return 0.0025219 + T * (8.506e-5 - T * 1.312e-8)

    @staticmethod
    def mole_fractions(Y):
        return torch.ones_like(Y)


def _mesh(dimension, cells_length, device, dtype):
    """blockMeshDict の層と幅方向の帯。2 次元は中央の帯だけを残し、前後を empty にする。"""
    if dimension not in (2, 3) or cells_length < 1:
        raise ValueError("dimension must be 2 or 3 and cells_length must be positive")
    # 下から上へ。中央の隔壁は厚さ 0.5 mm、中心付近のセル厚さは 4 µm。
    z = (-2.25, -1.25, -0.25, -0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.25, 1.25, 2.25)
    nz = (5, 10, 5, 5, 5, 5, 5, 5, 5, 10, 5)
    y, ny = ((-1, -0.5, 0.5, 1), (5, 10, 5)) if dimension == 3 else ((-0.5, 0.5), (1,))
    vertices = [(x * 1e-3, b * 1e-3, h * 1e-3) for h in z for b in y for x in (0, 40)]
    ends = {"hot": ("hotInlet", "hotOutlet"), "cold": ("coldOutlet", "coldInlet")}
    blocks, boundary = [], {}
    for k, height in enumerate(nz):
        side = "coldSides" if 2 <= k <= 4 else "hotSides" if 6 <= k <= 8 else "sides"
        for j, width in enumerate(ny):
            zone = {1: "cold", 9: "hot"}.get(k, "solid") if j == len(ny) // 2 else "solid"
            a = 2 * (k * len(y) + j)
            lower = [a, a + 1, a + 3, a + 2]
            v = lower + [i + 2 * len(y) for i in lower]
            blocks.extend(["hex", v, zone, (cells_length, width, height), "simpleGrading", (1, 1, 1)])
            lateral = side if dimension == 3 else "frontAndBack"
            patches = (*ends.get(zone, (side, side)), lateral if j == 0 else None,
                       lateral if j == len(ny) - 1 else None, "bottom" if k == 0 else None,
                       "top" if k == len(nz) - 1 else None)
            for name, face in zip(patches, HEX_FACES):
                if name:
                    typ = "empty" if name == "frontAndBack" else "patch"
                    entry = boundary.setdefault(name, {"type": typ, "faces": []})
                    entry["faces"].append([v[q] for q in face])
    return block_fv_mesh({"vertices": vertices, "blocks": blocks, "boundary": boundary},
                         device=device, dtype=dtype)


class HeatExchanger:
    """向流熱交換器。例：``HeatExchanger.planar(dimension=2).solver().run(240)``。"""

    def __init__(self, mesh, cells_length):
        self.mesh = mesh
        self.cells_length = cells_length
        specs = [RegionSpec(name, "fluid", (name,)) for name in ("hot", "cold")]
        self.regions = build_regions(mesh, [*specs, RegionSpec("solid", "solid", ("solid",))])
        self.properties = CellProperties(
            temperature=434.15,
            species={"hot": ["air"], "cold": ["H2"]},
            inlets={"hot": {"velocity": 2.36, "mass_fractions": {"air": 1.0}},
                    "cold": {"velocity": 2.36, "mass_fractions": {"H2": 1.0}}},
            outlet_pressure={"hot": 1e5, "cold": 1e5},
            thermal={"inlet_temperature": {"hot": 973.15, "cold": 293.15},
                     "solid": {"solid": {"k": 20.0, "rho": 2700.0, "Cp": 1980.0}},
                     "relax": False},
        )

    @classmethod
    def planar(cls, *, dimension: int = 3, cells_length: int = 40, device="cpu", dtype=torch.float64):
        """長さ 40 mm、断面 1 mm 角の 2 流路。既定の 3 次元は 52,000 セル。"""
        return cls(_mesh(dimension, cells_length, device, dtype), cells_length)

    def solver(self, *, thermal: bool = True, upstream_partitions: int | None = None,
               nonorth_correction: str = "auto"):
        """等温比較は thermal=False。主格子内部を初期温度に保ち、入口の温度は各側の値を使う。

        既定では現在の質量流束で逆流を判定し、全内部面で比熱を線形補間する。
        上流比較用の upstream_partitions=1（直列）または 4（x 方向の 4 分割）では、
        出口の初期の逆流判定を保持し、分割境界の両側でそれぞれ相手のセルの比熱を使う。
        nonorth_correction は ``FuelCell`` の solver と同じ（``"always"`` で上流と同じく常に非直交補正を計算する）。
        """
        if upstream_partitions not in (None, 1, 4):
            raise ValueError("upstream_partitions must be None, 1 or 4")
        return _HeatExchangerSolver(self, thermal, upstream_partitions, nonorth_correction)


class _CHTThermalModel(ThermalModel):
    """主格子の温度。CHT 固有の対流の離散化だけを差し替える。"""

    def __init__(self, solver, upstream_partitions, nonorth_correction="auto"):
        super().__init__(solver, nonorth_correction=nonorth_correction)
        self._cuts = None
        if upstream_partitions == 4:
            m = self.mesh
            # 上流 simple (4 1 1) の分割面。固体内では流量ゼロ。
            x = m.Cf[:m.n_internal_faces, 0]
            cut = torch.zeros_like(x, dtype=torch.bool)
            for position in (0.01, 0.02, 0.03):
                cut |= (x - position).abs() < 1e-10
            if solver.cell.cells_length % 4:
                raise ValueError("upstream_partitions=4 requires cells_length divisible by 4")
            self._cuts = torch.where(cut)[0]

    def _convection(self, phi, T):
        """linearUpwind。風上セルから面中心までの一次の補正を陽的に加える。"""
        m = self.mesh
        ni = m.n_internal_faces
        eq = fvm.div(phi, T, upwind_weights(m, phi))
        up = torch.where(phi[:ni] > 0, m.own_int, m.neighbour)
        # v2606 は linearUpwind の次の語 Gauss を勾配の名前と読む。既定の weightedFlux で
        # 熱流束が連続になる面温度を使う。重みは両セルの k / (面までの距離) に比例する。
        w = m.weights[:ni]
        a = w * self.k[m.own_int]
        grad = fvc.grad(T, a / (a + (1.0 - w) * self.k[m.neighbour])).internal
        dT = ((m.Cf[:ni] - m.C[up]) * grad[up]).sum(-1)
        correction = phi[:ni] * dT
        eq.source.index_add_(0, m.own_int, -correction)
        eq.source.index_add_(0, m.neighbour, correction)
        div = fvc.div_flux(m, phi)
        if self._cuts is not None:
            self._processor_flux(eq, phi, div, up, dT)
        return eq + fvm.SuSp(-div, T)

    def _processor_flux(self, eq, phi, div, up, dT):
        """上流 fluid.C の分割面。流出を正とすると両行に同じ差 ṁ(cp_N − cp_P)/2 を足す。"""
        m, f = self.mesh, self._cuts
        o, n = m.own_int[f], m.neighbour[f]
        cp = torch.ones_like(m.V)
        for fl in self.solver.fluids.values():
            cp[fl.region.sub.cell_map] = fl.gas.cp_mass(fl.T, fl.Y)
        delta = phi[f] * (cp[n] - cp[o]) / (cp[n] + cp[o])
        owner, neighbour = delta * (up[f] == o), delta * (up[f] == n)
        eq.diag.index_add_(0, o, owner)
        eq.diag.index_add_(0, n, neighbour)
        eq.upper[f] += neighbour
        eq.lower[f] += owner
        for cells in (o, n):
            eq.source.index_add_(0, cells, -delta * dT[f])
            div.index_add_(0, cells, delta / m.V[cells])


class _HeatExchangerSolver:
    def __init__(self, cell, thermal, upstream_partitions, nonorth_correction="auto"):
        self.cell = cell
        props = cell.properties
        self.T0 = props.temperature
        self.electric, self.reactions = {}, {}
        self.fluids = {}
        h2 = GasMixture.from_names(["H2"], device=cell.mesh.device, dtype=cell.mesh.dtype)
        h2.R = 6.022141793e23 * 1.38065e-23  # v2606 の NA と k の積 [J/(mol K)]
        for name, gas in (("hot", _PolynomialAir()), ("cold", h2)):
            fl = FluidRegion(name, cell.regions[name], props.species[name], {}, props.inlets[name],
                             inlet_patch=name + "Inlet", outlet_patch=name + "Outlet",
                             p_out=props.outlet_pressure[name], T=self.T0,
                             T_inlet=props.thermal["inlet_temperature"][name], gas=gas,
                             frozen_outlet=upstream_partitions is not None,
                             relax_U_boundary=True, U_scheme=("limitedLinearV", 1.0),
                             nonorth_correction=nonorth_correction)
            # createFields.H は各領域の初期 p から p_rgh を作る。出口固定値は代入で変わらない。
            fl.p.internal.fill_(101325.0)
            fl.p.correct_boundary_conditions()
            fl._initial_pressure = 101325.0
            fl.phi.zero_()  # 初回の圧力補正までは alphaRhoPhi = 0
            fl.correct()
            self.fluids[name] = fl
        self.thermal = _CHTThermalModel(self, upstream_partitions, nonorth_correction) if thermal else None
        self.history = []

    def coupling_step(self):
        """流れを 1 回、熱を 1 回解く。上流の残り 11 回の電位反復では流れも温度も変わらない。"""
        for fl in self.fluids.values():
            fl.correct()
            source = torch.zeros_like(fl.T)
            fl.solve(source[:, None], source)
        if self.thermal is not None:
            self.thermal.solve()
        record = self.report()
        self.history.append(record)
        return record

    def report(self):
        """出口温度 [K] と流れ方向の速度 [m/s] は面積加重平均、質量流量 [kg/s] は流出が正。"""
        result = dict(self.thermal.last) if self.thermal else {}
        for name, fl in self.fluids.items():
            patch = fl.mesh.patch(fl.outlet_patch)
            area = fl.mesh.magSf[patch.slice]
            result[f"T_{name}_out"] = float((area * fl.T[patch.face_cells]).sum() / area.sum())
            result[f"U_{name}_out"] = fl.outlet_mean_velocity()
            result[f"mdot_{name}_out"] = fl.patch_mass_flow(fl.outlet_patch)
        return result

    def run(self, n_steps: int = 240):
        """擬似定常の反復を進め、各ステップの結果を返す。"""
        for _ in range(n_steps):
            self.coupling_step()
        return self.history
