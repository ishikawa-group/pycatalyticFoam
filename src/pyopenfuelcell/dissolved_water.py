"""膜・触媒層の溶存水。openFuelCell2 の standardDWModel と lambdaSigma。

λ は固定電荷 1 個あたりの水分子数。輸送の駆動力は水の濃度勾配とイオン電流。
流体からの収着量は呼び出し側で同量を対応する相から差し引く。
"""

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field
from pyopenfoam.linesolve import LduBiCGStab
from pyopenfoam.schemes import upwind_weights

from .thermal import reconstruct


def saturation_pressure(T):
    """Arden Buck 式、温度 [K] → 飽和水蒸気圧 [Pa]。"""
    t = T - 273.15
    return 611.21 * torch.exp(t * (18.678 - t / 234.5) / (257.14 + t))


def equilibrium_lambda(activity):
    """水の活量から求めた平衡含水率。a > 3 の値は上流どおり 15.8。"""
    a = activity
    return torch.where(a <= 1, 0.043 + a * (17.81 + a * (-39.85 + 36 * a)),
                       torch.where(a > 3, 15.8, 14 + 1.4 * (a - 1)))


def diffusivity(w, T):
    """Nafion 中の水の拡散係数 [m²/s]。"""
    T = torch.as_tensor(T, device=w.device, dtype=w.dtype)
    return torch.exp(-2436 / T) * w * torch.where(
        w <= 3, 3.1e-7 * torch.expm1(0.28 * w), 4.17e-8 * (161 * torch.exp(-w) + 1))


def conductivity(w, T):
    """膜のプロトン伝導率 [S/m]。触媒層の実効値は別途体積分率を掛ける。"""
    T = torch.as_tensor(T, device=w.device, dtype=w.dtype)
    return torch.where(w >= 1, 0.514 * w - 0.326, 0.1879 * w) * torch.exp(1268 * (1 / 303 - 1 / T))


class DissolvedWater:
    """定常の移流拡散方程式。上流同様に全セルで前回値と体積平均収着量への参照項を加える。"""

    def __init__(self, mesh, *, initial=1.0, rho_on_ew=1964.0, drag=0.12, feedback=2e-4, sn="uncorrected"):
        self.mesh = mesh
        # ラプラシアンの非直交補正。上流 phiI/fvSchemes は laplacian(diff,lambda) Gauss linear corrected。
        self.sn = sn
        self.water = make_field("lambda", mesh, initial, {})
        self.rho_on_ew = rho_on_ew  # 固定電荷のモル濃度 [mol/m³]
        self.drag = drag
        self.feedback = feedback
        self.activity = torch.zeros_like(mesh.V)
        self.source = torch.zeros_like(mesh.V)
        self._linear = None

    @property
    def hydration(self):
        return self.water.internal

    def sorption(self, cells, activity, rate=1.3):
        """触媒層での収着 [mol/(m³ s)]。正が膜への移動、rate は [1/s]。"""
        self.activity[cells] = activity
        self.source[cells] = rate * self.rho_on_ew * (equilibrium_lambda(activity) - self.hydration[cells])

    def solve(self, current_flux, T, faraday):
        """面の電流 [A] から電流密度を再構成し、再び面へ線形補間して電気浸透流束を作る。"""
        self.solve_density(reconstruct(self.mesh, current_flux), T, faraday)

    def solve_density(self, i, T, faraday):
        """セルの電流密度 i [A/m²] から含水率を更新する。"""
        m = self.mesh
        owner = m.owner[m.n_internal_faces:]
        flux = (fvc.interpolate_cells(m, i, i[owner]) * m.Sf).sum(-1) * (self.drag / faraday)
        D = self.rho_on_ew * diffusivity(self.hydration, T)
        diff = fvc.interpolate_cells(m, D, D[owner])
        eq = (fvm.div(flux, self.water, upwind_weights(m, flux))
              - fvm.laplacian(diff, self.water, self.sn)) == self.source
        correction = (self.source @ m.V) / m.V.sum() * self.feedback
        eq.source += eq.diag * (self.hydration + correction)
        eq.diag *= 2
        # 全セルの参照項で対角優位になるので Jacobi 前処理で十分。
        if self._linear is None:
            self._linear = LduBiCGStab(eq.addressing, preconditioner="jacobi")
        d = eq._add_to_internal(eq.diag, eq.internal_coeffs, None)
        b = eq._add_to_internal(eq.source, eq.boundary_coeffs, None)
        self._linear.update(d, eq.lower, eq.upper)
        w, info = self._linear.solve(b, self.hydration, tol=1e-12)
        if not info.converged or not bool((w > 0).all()):
            raise RuntimeError(f"溶存水の解が不正です（最小 λ={float(w.min())}, {info}）")
        self.water.internal = w
        self.water.correct_boundary_conditions()
