"""計算結果へのアクセスと反応工学的な解析（転化率・選択率・圧力損失・物質収支）。

転化率・選択率は入口・出口パッチのモル流量から求める：
    F_i = Σ_faces φ_f Y_i,f / MW_i   [kmol/s]（φ は外向き正の質量流束）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pyopenfoam.vtk import write_patch_vtp, write_vtu

from . import balance, visualization
from .convergence import Convergence

__all__ = ["Result"]


class Result:
    plot = visualization.plot
    plot_coverage = visualization.plot_coverage
    plot_streamlines = visualization.plot_streamlines
    plot_vectors = visualization.plot_vectors
    plot_slice = visualization.plot_slice
    plot_profile = visualization.plot_profile
    plot_history = visualization.plot_history
    plot_rate = visualization.plot_rate
    animate = visualization.animate

    def __init__(self, solver):
        self.solver = solver
        self.mesh = solver.mesh
        # 場は従来どおり solver の現在値。判定は次の run で上書きしない。
        self.convergence = getattr(solver, "convergence", Convergence())

    @property
    def converged(self) -> bool:
        return self.convergence.converged

    @property
    def checks(self):
        return self.convergence.checks

    def __str__(self):
        return str(self.convergence)

    # ---------------------------------------------------------------- 場
    @property
    def time(self) -> float:
        return self.solver.time

    @property
    def velocity(self) -> torch.Tensor:
        return self.solver.U.internal

    @property
    def pressure(self) -> torch.Tensor:
        return self.solver.p.internal

    @property
    def temperature(self) -> torch.Tensor:
        return self.solver.T.internal

    @property
    def density(self) -> torch.Tensor:
        return self.solver.rho.cells

    def mass_fraction(self, name: str) -> torch.Tensor:
        return self.solver.Y[self.solver.species.index(name)].internal

    def mole_fraction(self, name: str) -> torch.Tensor:
        Y = torch.stack([y.internal for y in self.solver.Y], dim=1)
        X, _ = self.solver.gas.mole_fractions_from_mass(Y)
        return X[:, self.solver.species.index(name)]

    def coverage(self, name: str, patch: str | None = None) -> torch.Tensor:
        """被覆率（触媒パッチの面ごと）。patch を省略すると最初の触媒パッチ。"""
        s = self.solver
        patch = patch or s.pm.catalytic_walls[0]
        return s.theta[s.site_species.index(name)].patch_field(patch).value

    # ---------------------------------------------------------------- 流量
    def _patches_by_flow(self):
        s = self.solver
        m = self.mesh
        inlets, outlets = [], []
        for p in m.fv_patches:
            if p.is_wall or p.type in {"wedge", "symmetryPlane", "symmetry"} or p.size == 0:
                continue
            f = float(s.phi[p.slice].sum())
            (inlets if f < 0 else outlets).append(p.name)
        return inlets, outlets

    def molar_flow(self, name: str, patches: list[str]) -> float:
        """パッチを通る化学種のモル流量 [kmol/s]（外向き正）。"""
        s = self.solver
        i = s.species.index(name)
        total = 0.0
        for pn in patches:
            p = self.mesh.patch(pn)
            Yb = s.Y[i].patch_field(pn).value
            total += float((s.phi[p.slice] * Yb).sum()) / float(s.mw[i])
        return total

    def conversion(self, name: str, inlets: list[str] | None = None, outlets: list[str] | None = None) -> float:
        """転化率 = (F_in − F_out) / F_in。"""
        ins, outs = self._patches_by_flow()
        f_in = -self.molar_flow(name, inlets or ins)
        f_out = self.molar_flow(name, outlets or outs)
        return (f_in - f_out) / f_in if f_in != 0 else float("nan")

    def selectivity(self, product: str, reactant: str, basis: str | None = None,
                    inlets: list[str] | None = None, outlets: list[str] | None = None) -> float:
        """選択率 = 生成物の正味生成量 / 反応物の正味消費量（basis="carbon" 等なら元素数で重み付け）。"""
        ins, outs = self._patches_by_flow()
        ins, outs = inlets or ins, outlets or outs
        prod = self.molar_flow(product, outs) + self.molar_flow(product, ins)
        cons = -(self.molar_flow(reactant, outs) + self.molar_flow(reactant, ins))
        if basis is not None:
            nb_p = _count_element(product, basis)
            nb_r = _count_element(reactant, basis)
            prod *= nb_p
            cons *= nb_r
        return prod / cons if cons != 0 else float("nan")

    def pressure_drop(self, inlets: list[str] | None = None, outlets: list[str] | None = None) -> float:
        """面積平均の入口圧 − 出口圧 [Pa]。"""
        ins, outs = self._patches_by_flow()
        return self._area_avg_p(inlets or ins) - self._area_avg_p(outlets or outs)

    def _area_avg_p(self, patches):
        s = self.solver
        num = den = 0.0
        for pn in patches:
            p = self.mesh.patch(pn)
            a = self.mesh.magSf[p.slice]
            num += float((s.p.patch_field(pn).value * a).sum())
            den += float(a.sum())
        return num / den

    def mass_balance(self) -> dict:
        """境界の質量流量（kg/s、外向き正）と、その和（定常なら 0、表面反応では気相質量が変わり得る）。"""
        s = self.solver
        out = {}
        for p in self.mesh.fv_patches:
            if p.size:
                out[p.name] = float(s.phi[p.slice].sum())
        out["net"] = sum(out.values())
        return out

    def element_balance(self, diffusion: bool = True) -> dict:
        """元素ごとの境界の流量 [kmol/s] と収支（``balance.element_balance``）。定常なら imbalance は 0。"""
        return balance.element_balance(self.solver, diffusion)

    def energy_balance(self, diffusion: bool = True) -> dict:
        """エンタルピーの境界の流量 [W] と収支（``balance.energy_balance``）。エネルギー式が on のときだけ。"""
        return balance.energy_balance(self.solver, diffusion)

    def inventory(self) -> dict:
        """気相の質量 [kg]・元素 [kmol]・エンタルピー [J] の在庫（``balance.inventory``）。"""
        return balance.inventory(self.solver)

    def max_temperature(self) -> float:
        return float(self.solver.T.internal.max())

    # ---------------------------------------------------------------- 出力
    def write_vtk(self, directory: str | Path) -> Path:
        s = self.solver
        d = Path(directory)
        data = {"U": s.U.internal.cpu().numpy(), "p": s.p.internal.cpu().numpy(), "T": s.T.internal.cpu().numpy(),
                "rho": s.rho.cells.cpu().numpy()}
        for name, y in zip(s.species, s.Y):
            data[name] = y.internal.cpu().numpy()
        path = write_vtu(d / f"cells_{s.time_name()}.vtu", self.mesh, data)
        if s.pm.catalytic_walls and s.theta:
            fd = {}
            for name, th in zip(s.site_species, s.theta):
                fd[name] = np.concatenate([th.patch_field(w).value.cpu().numpy() for w in s.pm.catalytic_walls])
            write_patch_vtp(d / f"catalyst_{s.time_name()}.vtp", self.mesh, s.pm.catalytic_walls, fd)
        return path

    def to_dataframe(self):
        """セルごとの座標・体積・U・p・T・質量分率の表（pandas.DataFrame）。"""
        try:
            import pandas as pd  # 任意依存
        except ImportError as e:  # pragma: no cover
            raise ImportError("to_dataframe() needs pandas: pip install 'pycatalyticfoam[analysis]'") from e

        s = self.solver
        cols = {"x": s.mesh.C[:, 0], "y": s.mesh.C[:, 1], "z": s.mesh.C[:, 2], "V": s.mesh.V,
                "Ux": s.U.internal[:, 0], "Uy": s.U.internal[:, 1], "Uz": s.U.internal[:, 2],
                "p": s.p.internal, "T": s.T.internal, "rho": s.rho.cells}
        for name, y in zip(s.species, s.Y):
            cols[name] = y.internal
        return pd.DataFrame({k: v.detach().cpu().numpy() for k, v in cols.items()})


_ELEMENT_NAMES = {"carbon": "C", "hydrogen": "H", "oxygen": "O", "nitrogen": "N"}


def _count_element(species: str, element: str) -> int:
    """化学式（例 "CH4"、"CO2"）に含まれる元素の数。element は記号（"C"）または名前（"carbon"）。"""
    import re

    symbol = _ELEMENT_NAMES.get(element.lower(), element)
    return sum(int(n) if n else 1 for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", species) if el == symbol)
