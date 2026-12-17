"""run/PEMEC の酸素側。気泡の内部エネルギーを解き、連続相の液水を主メッシュに写す。"""

import numpy as np
import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field

from .flow import limited_linear_weights, relax_diagonal_dominance
from .two_phase import CP, RHO, K, TwoPhaseAir, _faces


class WaterContinuousAir(TwoPhaseAir):
    """相分率の輸送・面運動量は気相が第 1 相、液相が第 2 相のまま。"""

    continuous_water = True
    liquid_cp = CP
    liquid_conductivity = K
    drop = 1e-4  # 液滴径 [m]
    bubble = 5e-4  # 1 bar での気泡径 [m]
    inlet_alpha = 0.

    def __init__(self, *args, upstream_pem=None, **kw):
        super().__init__(*args, **kw)
        self.phi.zero_()
        self.liquid_mass_flux = RHO * self.water_flux
        self._p_abs.fill_(1e5)
        self._p_abs_b.fill_(1e5)
        self.p.internal = self._p_abs - RHO * self.gh
        self.p.correct_boundary_conditions()
        self.inlet_T = kw["T"]
        self._previous_kinetic = None
        self._ordered_smooth = None
        if upstream_pem is not None:
            from ._soec import _partition

            self._ordered_smooth = _OrderedSmooth(*_partition(upstream_pem, self.mesh, "air"))

    def _time_scale(self):
        if self._ordered_smooth is None:
            return super()._time_scale()
        # maxCo=0.5、maxAlphaCo=5。相対流束の上限は効かない。
        m = self.mesh
        q = torch.maximum(self.gas_flux.abs(), self.water_flux.abs())
        total = torch.zeros_like(m.V).index_add_(0, m.owner, q)
        total.index_add_(0, m.neighbour, q[:m.n_internal_faces])
        raw = (total / m.V).clamp_min(1.)
        if not bool(torch.isfinite(raw).all()):
            raise RuntimeError("相流束が有限ではありません")
        self.rdt = torch.maximum(self._ordered_smooth(raw), 0.5 * self.rdt)

    def _transport_alpha(self):
        # phase2.correctInflowOutflow は補数の更新前。逆流の向きが変わると、混合流束から
        # 今回の気相流束を引いた値と、前の液相分率で計算する出口の液相流束が異なる。
        liquid = 1 - self.gas_fraction.patch_field(self.outlet_patch).value
        flux = super()._transport_alpha()
        out = self.mesh.patch(self.outlet_patch).slice
        self.liquid_mass_flux[out] = RHO * (liquid * self.water_flux[out])
        return flux

    def correct(self, **kw):
        super().correct(**kw)
        # diffusivityModelList::correct は D_ij=0 のゾーンを飛ばす。気相消失時には
        # 先に領域全体に書いた binaryFSG が残る（面で α ρ を掛けるのは補間後）。
        binary = self._fsg_inverse(self.T, self.p_thermo)[:, 0, 1].reciprocal()
        self.D = torch.where((self.alpha == 0)[:, None], binary[:, None], self.D)

    def _internal_energy(self, T, Y):
        """気相の顕内部エネルギー [J/kg]。JANAF の生成エンタルピーを引く。"""
        gas = self.gas
        ref = torch.full_like(T, 298.15)
        h = (gas.h_over_RT(T) * T[:, None] - gas.h_over_RT(ref) * ref[:, None]) * gas.R / gas.W
        return (Y * h).sum(-1) - gas.R * T / gas.mean_W(Y)

    def _cv(self, T, Y):
        return self.gas.cp_mass(T, Y) - self.gas.R / self.gas.mean_W(Y)

    def _species(self, source):
        m = self.mesh
        y = self.Ya[0]
        outlet = y.patch_field(self.outlet_patch)
        if hasattr(outlet, "update_flux"):
            outlet.update_flux(self.gas_flux[m.patch(self.outlet_patch).slice])
        y.correct_boundary_conditions()
        super()._species(source)

    def patch_species_diffusion(self, patch, k):
        """気相の拡散流量 [kg/s]。単相の式に境界の気相体積分率を掛ける。"""
        m = self.mesh
        p = m.patch(patch)
        if p.is_empty or not p.size or (patch == self.inlet_patch and self.inlet_species == "totalFlux"):
            return 0.
        start = p.start - m.n_internal_faces
        rho = self.rho_b[start:start + p.size]
        alpha = self.gas_fraction.patch_field(patch).value
        gradient = self.Ya[k].patch_field(patch).value - self.Ya[k].internal[p.face_cells]
        flux = -alpha * rho * self.D[p.face_cells, k] * gradient * m.delta_coeffs[p.slice]
        return float(flux @ m.magSf[p.slice])

    def _energy(self, old_alpha):
        """AnisothermalPhaseModel::heEqn。局所時間項を連続の式で補正し、界面熱を陰的に加える。"""
        m, q = self.mesh, self.phi
        gas = self.gas
        t0 = self.T
        # Yi を解いた後も e と密度は前の値。O2 を閉じるのは次の correctThermo。
        e0 = self._internal_energy(t0, self.Y)
        ein = float(self._internal_energy(t0.new_full((1,), self.inlet_T), self.y_in[None])[0])
        e = make_field("e.air", m, e0, {
            self.inlet_patch: {"type": "fixedValue", "value": ein},
            self.outlet_patch: {"type": "inletOutlet", "value": ein, "inletValue": ein}})
        outlet = m.patch(self.outlet_patch)
        e.patch_field(self.outlet_patch).update_flux(self.gas_flux[outlet.slice])
        e.correct_boundary_conditions()
        w = limited_linear_weights(m, q, e0, fvc.grad(e, None).internal, 1.)
        old_rho = self.rho if self._previous_rho is None else self._previous_rho
        mass = self.alpha * self.rho * self.rdt
        old_mass = old_alpha * old_rho * self.rdt
        err = mass - old_mass + fvc.div_flux(m, q)
        kinetic = 0.5 * self.U.internal.square().sum(-1)
        old_k = kinetic if self._previous_kinetic is None else self._previous_kinetic
        self._previous_kinetic = kinetic
        # K の境界も速度から作る。逆流では接線速度が消えるので隣接セルの K と異なる。
        kb = 0.5 * self.U.boundary_face_values().square().sum(-1)
        gk = fvc.surface_integrate(m, m.Sf * fvc.interpolate_cells(m, kinetic, kb)[:, None])
        wk = limited_linear_weights(m, q, kinetic, gk, 1.)
        kf = fvc.interpolate_cells(m, kinetic, kb, wk)
        dk = (mass - err) * kinetic - old_mass * old_k + fvc.div_flux(m, q * kf)
        alpha_f = fvc.interpolate_cells(m, self.alpha * self.porosity, self.gas_fraction.boundary_face_values())
        cv = self._cv(t0, self.Y)
        diff = alpha_f * _faces(m, gas.conductivity(t0, self.Y) / cv)
        exchange = self.hg * self.hw / (self.hg + self.hw) / cv
        evap = self.evaporation.clamp_min(0)
        injected = self._internal_energy(self.interface_T, self.Y) + 0.5 * self.water_velocity.internal.square().sum(-1)
        source = (old_mass * e0 - dk + self.alpha * self.rho * (self.U.internal @ self.g)
                  + self.hg * (self.interface_T - t0) + exchange * e0 + evap * (injected - kinetic))
        eq = (fvm.div(q, e, w) + fvm.SuSp(-err, e) - fvm.laplacian(diff, e, self._sn)
              + fvm.Sp(mass + exchange + evap, e)) == source
        relax_diagonal_dominance(eq)
        self._solve_species(eq)
        self._close()
        # 組成を更新してから内部エネルギーを温度に戻す。等温指定でも気泡の温度は未知量。
        for _ in range(3):
            self.T = self.T + (e.internal - self._internal_energy(self.T, self.Y)) / self._cv(self.T, self.Y)
        self.T_b = self.T[m.owner[m.n_internal_faces:]].clone()
        pin = m.patch(self.inlet_patch)
        self.T_b[pin.start - m.n_internal_faces:pin.start - m.n_internal_faces + pin.size] = self.inlet_T

        # mixedEnergy は e を解く前に T.air の inletOutlet を評価する。圧力補正後の
        # 流束や温度で判定し直さず、次回の出口密度にもこの面温度を使う。
        start = outlet.start - m.n_internal_faces
        self.T_b[start:start + outlet.size] = torch.where(
            self.gas_flux[outlet.slice] < 0, self.outlet_backflow_T, t0[outlet.face_cells])

        # 液温は主メッシュから写す。膜と集電板に接する壁だけは copiedFixedValue。
        for patch in self.water_temperature.boundary:
            if patch.patch.name in ("air_to_electrolyte", "air_to_interconnect"):
                patch.value = self.T[patch.patch.face_cells]
        self.water_temperature.patch_field(self.outlet_patch).update_flux(self.water_flux[outlet.slice])

    def map_heat(self, thermal):
        """液相の重力仕事と、選択時は界面の熱交換を主メッシュへ戻す。"""
        cells = self.region.sub.cell_map
        thermal.Q[cells] += (1 - self.alpha) * RHO * (self.water_velocity.internal @ self.g)
        if thermal.solver.interface_heat:
            condense = (-self.evaporation).clamp_min(0)
            kinetic = 0.5 * (self.U.internal.square() - self.water_velocity.internal.square()).sum(-1)
            thermal.Q[cells] += ((self.hw + condense * CP) * (self.interface_T - self.liquid_T)
                                 + condense * kinetic)
            thermal.dQdT[cells] -= self.hw + self.hg * self.hw / (self.hg + self.hw) + condense * CP


class _OrderedSmooth:
    """比較用の fvc::smooth。許容幅があるため、先に到達した値が後の更新を止めることがある。

    分割前の格子から各ランク内の面順と分割面の対を作る。FaceCellWave と同じく、最初に
    変化した順を辞書で保つ。通常 API は TwoPhaseAir のデバイス上の同時更新を使う。
    """

    def __init__(self, ref, idx, rank):
        o, n = ref.owner_np[:ref.n_internal_faces], ref.neighbour_np
        internal = rank[o] == rank[n]
        # 同じプロセッサ内の面、分割面の順。後者は相手ランク順に両側から並べる。
        inside = np.flatnonzero(internal)
        cut = np.flatnonzero(~internal)
        owners = np.r_[o[cut], n[cut]]
        order = np.argsort(rank[np.r_[n[cut], o[cut]]], kind="stable")
        self.start = len(inside)
        peer = np.argsort(order)[(order + len(cut)) % len(order)] + self.start
        self.peers = peer.tolist()
        self.owner = idx[np.r_[o[inside], owners[order]]].tolist()
        self.nei = idx[n[inside]].tolist()
        # primitiveMesh のセル面リストは owner 側を詰めてから neighbour 側を足す。
        self.faces = [[] for _ in range(len(idx))]
        for face, owner in enumerate(self.owner):
            self.faces[owner].append(face)
        for face, nei in enumerate(self.nei):
            self.faces[nei].append(face)

    def __call__(self, initial):
        v = initial.tolist()
        values = [0.] * len(self.owner)
        changed = {}
        for f, b in enumerate(self.nei):
            x, y = v[self.owner[f]], v[b]
            if x > 1.05 * y or y > 1.05 * x:
                values[f] = max(x, y)
                changed[f] = None
        for f in range(self.start, len(values)):
            values[f] = v[self.owner[f]]
            changed[f] = None
        while changed:
            # 分割面の値を交換し、面からセルへ、次に変更セルから面へ伝える。
            for f, other in enumerate(self.peers, self.start):
                if other in changed and values[other] > 1.01 * values[f]:
                    values[f] = values[other]
                    changed[f] = None
            cells = {}
            for f in changed:
                a = self.owner[f]
                if values[f] > (1.01 * 1.05) * v[a]:
                    v[a] = values[f] / 1.05
                    cells[a] = None
                if f < self.start:
                    b = self.nei[f]
                    if values[f] > (1.01 * 1.05) * v[b]:
                        v[b] = values[f] / 1.05
                        cells[b] = None
            changed = {}
            for c in cells:
                for f in self.faces[c]:
                    if v[c] > 1.01 * values[f]:
                        values[f] = v[c]
                        changed[f] = None
        return initial.new_tensor(v)
