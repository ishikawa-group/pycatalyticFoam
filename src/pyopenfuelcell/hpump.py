"""水素ポンプの膜と触媒層（openFuelCell2 の lambdaSigma、standardDWModel）。

どちらの半反応にも H2O が無いので electroChemicalReaction::correctWater は呼ばれず、
活量と吸脱着源 dmdt はともに 0。電気浸透と拡散だけを解く。気相と水を交換する系には使わない。
"""

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field
from pyopenfoam.linesolve import LduBiCGStab
from pyopenfoam.schemes import upwind_weights

from .thermal import reconstruct


def lambda_sigma(w, temperature):
    """膜のプロトン導電率 [S/m]。w はスルホン酸基あたりの水分子数、温度は K。"""
    return torch.where(w >= 1, 0.514 * w - 0.326, 0.1879 * w) * torch.exp(1268 * (1 / 303 - 1 / temperature))


def diffusivity(w, temperature):
    """溶存水の拡散係数 Dwm [m²/s]（standardDWModel::DNaf）。"""
    return torch.exp(-2436 / temperature) * w * torch.where(
        w <= 3, 3.1e-7 * (torch.exp(0.28 * w) - 1), 4.17e-8 * (161 * torch.exp(-w) + 1))


class DissolvedWater:
    """イオン領域で電位を解くたびに含水量を更新する。σ と Dwm は更新前の含水量から求める。"""

    def __init__(self, region, temperature, *, initial, nd, rho_on_ew, porosity, por_naf, parallel=False):
        m = region.mesh
        if initial <= 0 or rho_on_ew <= 0 or not 0 <= porosity < 1 or not 0 < por_naf <= 1:
            raise ValueError("invalid membrane water properties")
        self.water = make_field("lambda", m, float(initial), {})
        self.cell_map = region.sub.cell_map
        self.nd = nd
        self.rho_on_ew = rho_on_ew  # 固定イオン濃度 [mol/m³]
        self.factor = torch.ones_like(self.water.internal)
        for zone in ("acl", "ccl"):
            self.factor[m.cell_zones[zone]] = ((1 - porosity) * por_naf) ** 1.5
        self.T = torch.full_like(self.factor, float(temperature))
        self.D = diffusivity(self.water.internal, self.T)
        self.cut = None
        if parallel:
            # simple (4 1 1)。setReference 時点の対角成分にはプロセッサ境界面がまだ入らない。
            x = m.points_np[:, 0]
            rank = torch.floor(4 * (m.C[:, 0] - x.min()) / (x.max() - x.min()))
            self.cut = torch.where(rank[m.own_int] != rank[m.neighbour])[0]
        self._linear = None

    def conductivity(self):
        return self.factor * lambda_sigma(self.water.internal, self.T)

    def correct(self, ion, thermal):
        if thermal is not None:
            self.T = thermal.T.internal[self.cell_map]
        self.D = diffusivity(self.water.internal, self.T)
        ion.update_conductivity(self.conductivity())

    def solve(self, ion, faraday):
        """∇·(λ nd i/F − (ρ/EW) Dwm ∇λ) = 0。λ と再構成した i の両方が境界で勾配 0。
        境界で i の法線成分もセル値を使うため、電位の面電流が 0 でも水の流束は残りうる。
        """
        m = ion.mesh
        w = self.water
        current = reconstruct(m, ion.last_flux)
        face_i = fvc.interpolate_cells(m, current, current[m.owner[m.n_internal_faces:]])
        drag = (face_i * m.Sf).sum(-1) * (self.nd / faraday)
        diff = self.D * self.rho_on_ew
        diff_f = fvc.interpolate_cells(m, diff, diff[m.owner[m.n_internal_faces:]])
        eq = fvm.div(drag, w, upwind_weights(m, drag)) - fvm.laplacian(diff_f, w, ion._sn)
        # 上流は全セルで setReference(cell, λ_old, true)。dmdt の体積平均も 0。
        reference = eq.diag
        if self.cut is not None:
            f = self.cut
            reference = reference.index_add(0, m.own_int[f], eq.lower[f])
            reference = reference.index_add(0, m.neighbour[f], eq.upper[f])
        eq.source = eq.source + reference * w.internal
        eq.diag = eq.diag + reference
        if self._linear is None:
            self._linear = LduBiCGStab(eq.addressing, preconditioner="jacobi")
        d = eq._add_to_internal(eq.diag, eq.internal_coeffs, None)
        b = eq._add_to_internal(eq.source, eq.boundary_coeffs, None)
        self._linear.update(d, eq.lower, eq.upper)
        value, perf = self._linear.solve(b, w.internal, tol=1e-13, max_iter=100)
        if not perf.converged:
            raise RuntimeError(f"lambda: {perf}")
        if not bool((value > 0).all()):
            raise RuntimeError("non-positive membrane water content")
        w.internal = value
        w.correct_boundary_conditions()
