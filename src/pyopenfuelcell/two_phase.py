"""低温 PEM の酸素側。気液の面運動量、共有圧力、局所時間刻みの相分率、相間移動。

流体の phi は気相質量流束 [kg/s]。gas_flux, water_flux は相分率を
掛ける前の各相の体積流束 [m³/s]。化学種を解く時刻と圧力を補正する時刻が異なる。
"""

import math

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import SymmetryPatchField, make_field
from pyopenfoam.schemes import upwind_weights

from .dissolved_water import saturation_pressure
from .flow import (
    FluidRegion,
    _dev2_T,
    limited_linear_v_weights,
    limited_linear_weights,
    relax_diagonal_dominance,
)
from .pem import liquid_enthalpy
from .thermal import reconstruct

RHO = 1000.0  # 液水 [kg/m³]
MU = 3.645e-3  # [Pa s]
CP = 4181.0  # [J/(kg K)]
K = 0.66  # [W/(m K)]
DROP = 1.5e-4  # 液滴径 [m]
RESIDUAL = 1e-6


def _faces(m, x):
    return fvc.interpolate_cells(m, x, x[m.owner[m.n_internal_faces:]])


def _van_leer(q, a):
    """van Leer の面流束。内部面では上流側の勾配から r を求める。"""
    m = a.mesh
    o, n = m.own_int, m.neighbour
    g = fvc.grad(a, None).internal
    f = q[:len(o)]
    dx = m.C[n] - m.C[o]
    slope = (g[torch.where(f > 0, o, n)] * dx).sum(-1)
    diff = a.internal[n] - a.internal[o]
    r = (2 * slope / torch.where(diff != 0, diff, 1) - 1).clamp_min(0)
    w = upwind_weights(m, q)
    w[:len(o)] += (m.weights[:len(o)] - w[:len(o)]) * (2 * r / (1 + r))
    return q * fvc.interpolate(a, w)


def _drag(re, mu, d):
    cd_re = torch.where(re < 1000, 24 * (1 + 0.15 * re.pow(0.687)), 0.44 * re)
    return 0.75 * cd_re * mu / d**2


class _PressureOutlet(SymmetryPatchField):
    """pressureInletOutletVelocity。逆流面だけ接線速度を 0、法線速度は常に勾配 0。"""

    type_name = "pressureInletOutletVelocity"

    def update_flux(self, phi_patch):
        self.inflow = (phi_patch < 0)[:, None]
        # directionMixed の暗黙係数は射影行列の対角成分の平方根。
        self.mask = self.inflow * (1 - self.normal.square()).abs().sqrt()

    def _face_value(self, v):
        return torch.where(self.inflow, (v * self.normal).sum(-1, keepdim=True) * self.normal, v)


class TwoPhaseAir(FluidRegion):
    """気相を連続相とする PEMFC・PEMFC_surface の Euler–Euler モデル。PEMEC も第 1 相は気相。

    既定では液温と圧力から各ステップの e を求める。材料の空気域に
    ``store_liquid_energy=True`` を指定すると上流と同じく e 自体を引き継ぐ。
    """

    continuous_water = False
    drop = DROP
    bubble = 1e-3  # 1 bar での気泡径 [m]
    inlet_alpha = 1.

    def __init__(self, name, region, species, porous, inlet, *, inlet_nitrogen=None,
                 store_liquid_energy=False, **kw):
        super().__init__(name, region, species, porous, inlet, **kw)
        m = self.mesh
        if self.g is None:
            self.g = m.C.new_zeros(3)
            self.gh, self.ghf = m.C @ self.g, m.Cf @ self.g
            self._p_abs = self.p.internal.clone()
            self._p_abs_b = self.p.boundary_face_values().clone()
        self.p_out = kw["p_out"]
        self.outlet_backflow_T = kw["T"]  # T.air の inletOutlet は初期温度を指定
        self.inlet_mix = None
        if inlet_nitrogen is not None:
            y = self.y_in.clone()
            y[2] = inlet_nitrogen
            self.inlet_mix = y / y.sum()
        self.porosity = torch.ones_like(m.V)
        self.capillary = torch.zeros_like(m.V)
        for zone, data in porous.items():
            cells = m.cell_zones[zone]
            self.porosity[cells] = data["porosity"]
            theta = 1.745329252 if zone == "ccl" else 2.111848395
            self.capillary[cells] = 0.0625 * math.cos(theta) * math.sqrt(data["porosity"] * data["darcy"])
        self.gas_fraction = make_field("alpha.air", m, self.inlet_alpha, {
            self.inlet_patch: {"type": "fixedValue", "value": self.inlet_alpha},
            self.outlet_patch: {"type": "inletOutlet", "value": self.inlet_alpha, "inletValue": self.inlet_alpha}})
        self.water_velocity = self.U.copy("U.water")
        self.water_temperature = make_field("T.water", m, kw["T"], {
            self.inlet_patch: {"type": "fixedValue", "value": kw["T"]},
            "air_to_electrolyte": {"type": "fixedValue", "value": kw["T"]},
            **{p.name: {"type": "fixedValue", "value": kw["T"]} for p in m.patches
               if self.continuous_water and p.name == "air_to_interconnect"},
            self.outlet_patch: {"type": "inletOutlet", "inletValue": kw["T"], "value": kw["T"]}})
        self.interface_T = self.T.clone()
        self.store_liquid_energy = store_liquid_energy
        self._liquid_e = None
        self.gas_flux = fvc.flux(self.U)
        self._zero_empty(self.gas_flux)
        self.water_flux = self.gas_flux.clone()
        for field, flux in ((self.U, self.gas_flux), (self.water_velocity, self.water_flux)):
            patch = m.patch(self.outlet_patch)
            outlet = _PressureOutlet(patch, m, 3)
            outlet.update_flux(flux[patch.slice])
            outlet.evaluate(field.internal)
            field.boundary[m.patch_index(self.outlet_patch)] = outlet
        self.mixture_flux = self.gas_flux.clone()
        self.liquid_source = torch.zeros_like(m.V)
        self.evaporation = torch.zeros_like(m.V)
        self.gas_div = torch.zeros_like(m.V)
        self.water_div = torch.zeros_like(m.V)
        self.rdt = torch.ones_like(m.V)
        self._previous_rho = None
        # 各セルに接する最大 6 個の隣接セル。局所時間刻みの平滑化に使う。
        import numpy as np

        o, n = m.owner_np[:m.n_internal_faces], m.neighbour_np
        rows, cols = np.r_[o, n], np.r_[n, o]
        counts = np.bincount(rows, minlength=m.n_cells)
        neighbours = np.broadcast_to(np.arange(m.n_cells)[:, None], (m.n_cells, counts.max())).copy()
        idx = np.argsort(rows)
        neighbours[rows[idx], np.arange(len(idx)) - np.repeat(np.cumsum(counts) - counts, counts)] = cols[idx]
        self._neighbours = torch.as_tensor(neighbours, device=m.device)
        self._missing = self._neighbours == torch.arange(m.n_cells, device=m.device)[:, None]

    @property
    def alpha(self):
        return self.gas_fraction.internal

    @property
    def liquid_T(self):
        return self.water_temperature.internal

    def _time_scale(self):
        """両相と相対速度の Courant 数の上限は 5。隣接セルへ刻みの制限を伝える。"""
        m = self.mesh

        # phaseSystem::setRDeltaT は流れと相対流束の Courant 数をセルごとに別々に制限する。
        def rate(q):
            total = torch.zeros_like(m.V).index_add_(0, m.owner, q)
            total.index_add_(0, m.neighbour, q[:m.n_internal_faces])
            return total / (10 * m.V)

        phase = torch.maximum(self.gas_flux.abs(), self.water_flux.abs())
        if self.continuous_water:
            # maxCo=0.5。相対流束は大きい方の相流束の高々 2 倍なので maxAlphaCo=5 は効かない。
            r = rate(10 * phase).clamp_min(1.)
        else:
            r = torch.maximum(rate(phase), rate((self.gas_flux - self.water_flux).abs())).clamp_min(1.)
        # 最大伝播距離はセル数未満。非有限値の無限ループを避ける。
        if not bool(torch.isfinite(r).all()):
            raise RuntimeError("相流束が有限ではありません")
        while True:
            old = r
            for _ in range(10):
                # smoothData::update と同じく、1.05 倍に対して 1 % 以内の増加なら伝播しない。
                largest = r[self._neighbours].amax(1)
                r = torch.where(largest > (1.01 * 1.05) * r, largest / 1.05, r)
            if torch.equal(old, r):
                break
        self.rdt = torch.maximum(r, 0.5 * self.rdt)

    def _transport_alpha(self):
        m, a = self.mesh, self.gas_fraction
        a.patch_field(self.outlet_patch).update_flux(self.gas_flux[m.patch(self.outlet_patch).slice])
        a.correct_boundary_conditions()
        rel = self.gas_flux - self.water_flux
        slip = rel + _van_leer(-rel, a)
        q = self.mixture_flux
        target = _van_leer(q, a) + _van_leer(slip, a)
        target[m.n_internal_faces:] = (self.gas_flux * fvc.interpolate(a))[m.n_internal_faces:]
        bounds = (self.inlet_patch, self.outlet_patch)
        if self.surface_patch is not None:
            side = self.surface_patch
            bounds += (side.name,)
            target[side.faces] = -side.total / self.rho_b[side.b]
        dg = (1 - self.alpha) * self.gas_div - self.alpha * self.water_div
        pos = dg.clamp_min(0) / (1 - self.alpha).clamp_min(1e-4)
        sp = dg.clamp_max(0) / self.alpha.clamp_min(1e-4) - pos
        su = self.alpha * fvc.div_flux(m, q) + pos
        # 3 分割の陽解法。上下限を超過する補正流束を、面を共有する両セルで同じ比率に制限。
        flux = torch.zeros_like(q)
        o, n = m.own_int, m.neighbour
        for k in (1, 2, 3):
            base = q * fvc.interpolate(a, upwind_weights(m, q))
            base[len(n):] = target[len(n):]
            delta = target[:len(n)] - base[:len(n)]
            d = 3 * self.rdt - k * sp
            b = (3 * self.rdt - (k - 1) * sp) * self.alpha + su - fvc.div_flux(m, base)
            # MULES の局所上限・下限は自セルを除く隣接セルと値指定の境界からとる。
            adjacent = self.alpha[self._neighbours]
            lower = torch.where(self._missing, 1., adjacent).amin(1)
            upper = torch.where(self._missing, 0., adjacent).amax(1)
            for patch in bounds:
                ids = m.patch(patch).face_cells
                lower[ids] = torch.minimum(lower[ids], a.patch_field(patch).value)
                upper[ids] = torch.maximum(upper[ids], a.patch_field(patch).value)
            loss = (b - d * lower) * m.V
            gain = (d * upper - b) * m.V
            pos, neg = delta.clamp_min(0), (-delta).clamp_min(0)
            limiter = torch.ones_like(delta)
            for iteration in range(3):
                outgoing = torch.zeros_like(b).index_add_(0, o, pos * limiter).index_add_(0, n, neg * limiter)
                incoming = torch.zeros_like(b).index_add_(0, o, neg * limiter).index_add_(0, n, pos * limiter)
                if iteration == 0:
                    out_total, in_total = outgoing + 1e-40, incoming + 1e-40
                lo = ((loss + incoming) / out_total).clamp(0, 1)
                hi = ((gain + outgoing) / in_total).clamp(0, 1)
                scale = torch.where(delta > 0, torch.minimum(lo[o], hi[n]), torch.minimum(hi[o], lo[n]))
                limiter = torch.minimum(limiter, scale)
            correction = torch.zeros_like(q)
            correction[:len(n)] = delta * limiter
            a.internal = ((b - fvc.div_flux(m, correction)) / d).clamp(0, 1)
            a.correct_boundary_conditions()
            flux += (base + correction) / 3
        self.phi = flux * fvc.interpolate_cells(m, self.rho, self.rho_b)
        self.liquid_mass_flux = RHO * (q - flux)
        return flux

    def _heat_coefficients(self, k, cv):
        """Ranz–Marshall と球内熱伝導の線形混合。内部エネルギー形式の Pr には Cv を使う。"""
        a, b = self.alpha, 1 - self.alpha
        x = self.re_water.sqrt() * (self.mu * cv / k).pow(1 / 3)
        y = self.re_air.sqrt() * (MU * CP / K)**(1 / 3)
        area_water = 6 * b.clamp_min(1e-4) / self.drop**2
        area_air = 6 * a.clamp_min(1e-4) / self.gas_d**2
        self.hg = a * area_water * k * (2 + 0.6 * x) + b * area_air * K * 10
        self.hw = a * area_water * k * 10 + b * area_air * K * (2 + 0.6 * y)
        return x

    def _coefficients(self):
        """両相の相対速度、熱伝達と Frossling・球内拡散の線形混合。"""
        a, b = self.alpha, 1 - self.alpha
        gas_d = self.bubble * (1e5 / self.p_thermo).pow(1 / 3)
        slip = (self.U.internal - self.water_velocity.internal).norm(dim=1)
        self.re_water = slip * self.drop * self.rho / self.mu
        self.re_air = slip * gas_d * RHO / MU
        self.gas_d = gas_d
        k = self.gas.conductivity(self.T, self.Y)
        cp = self.gas.cp_mass(self.T, self.Y)
        self._k_over_cp = k / cp
        x = self._heat_coefficients(k, cp - self.gas.R / self.gas.mean_W(self.Y))
        coefficient = a * 6 * b * (2 + 0.552 * x) / self.drop**2 + b * 60 * a / gas_d**2
        # D は純水蒸気での熱拡散率 (Le=1)。気相混合物の拡散係数とは別。
        j = self.gas.index("H2O")
        steam = torch.zeros_like(self.Y)
        steam[:, j] = 1.
        D = self.gas.conductivity(self.T, steam) / (
            self.gas.cp_mass(self.T, steam) * self.gas.density(self.p_thermo, self.T, steam))
        self.transfer = self.rho * coefficient * D
        self.ratio = self.gas.W[j] / self.gas.mean_W(self.Y) / self.p_thermo

    def update_diffusivity(self):
        super().update_diffusivity()
        self.D *= torch.where(self.fsg_mask > 0, self.alpha.pow(1.5), 1.)[:, None]

    def correct(self, *, interface_iterations=None):
        super().correct()
        if self.inlet_mix is not None:
            pin = self.mesh.patch(self.inlet_patch)
            start = pin.start - self.mesh.n_internal_faces
            faces = slice(start, start + pin.size)
            self.Y_b[faces] = self.inlet_mix
            self.rho_b[faces] = self.gas.density(self._p_abs_b[faces], self.T_b[faces], self.Y_b[faces])
        self._coefficients()
        # 面反応では流体の correctThermo が 1 回だけ呼ばれ、nInterfaceCorrectors は 1。
        if interface_iterations is None:
            interface_iterations = 1 if self.surface_patch is not None else 6
        self.correct_interface(interface_iterations)

    def correct_interface(self, iterations=1):
        """潜熱を含む界面の熱収支。連成時は各反復で Newton 法を 1 回進める。"""
        for _ in range(iterations):
            t = self.interface_T
            p = saturation_pressure(t)
            c = t - 273.15
            dp = p * (257.14 * (18.678 - c / 234.5) / (257.14 + c) - c / 234.5) / (257.14 + c)
            j = self.gas.index("H2O")
            latent = self.gas.h_over_RT(t)[:, j] * self.gas.R * t / self.gas.W[j] - liquid_enthalpy(t)
            heat = self.transfer * latent
            residual = self.hg * (t - self.T) + self.hw * (t - self.liquid_T) + heat * (self.ratio * p - self.Y[:, j])
            self.interface_T = t - residual / (self.hg + self.hw + heat * self.ratio * dp)

    def _species(self, source):
        m = self.mesh
        rho_f = fvc.interpolate_cells(m, self.alpha * self.rho, self.gas_fraction.boundary_face_values() * self.rho_b)
        self._coefficients()
        self.saturated = self.ratio * saturation_pressure(self.interface_T)
        for k, y in enumerate(self.Ya):
            if self.Y_scheme[0] == "limitedLinear":
                w = limited_linear_weights(m, self.phi, y.internal, fvc.grad(y, None).internal, self.Y_scheme[1])
            else:
                w = m.weights if self.Y_scheme[0] == "linear" else upwind_weights(m, self.phi)
            S = source[:, k]
            sink = -S.clamp_max(0) / (y.internal + 1e-15)
            gain = S.clamp_min(0)
            if self.species[k] == "H2O":
                sink = sink + self.transfer
                gain = gain + self.transfer * self.saturated
            if self.continuous_water:
                # Yi 自体は steadyState。残留相の ddt だけが localEuler で、消失時も前回値を保つ。
                residual = RESIDUAL * self.rdt * self.rho
                sink = sink + residual
                gain = gain + residual * y.internal
            diff = _faces(m, self.D[:, k])
            eq = (fvm.div(self.phi, y, w) - fvm.laplacian(rho_f * diff, y, self._sn) + fvm.Sp(sink, y)) == gain
            if self.inlet_species == "totalFlux":
                self._total_flux_inlet(eq, y, k, rho_f, diff)
            relax_diagonal_dominance(eq, self.relax_Y[self.species[k]])
            self._solve_species(eq)
            y.internal = y.internal.clamp(1e-15, 1.)
            y.correct_boundary_conditions()
        self.evaporation = self.transfer * (self.saturated - self.Ya[self.gas.index("H2O")].internal)

    def _momentum(self, U, flux, a, mu, exchange, other, liquid):
        """面運動量の空間項。Darcy 抵抗は μ/α、粘性応力は αμ を用いる。"""
        m = self.mesh
        grad = fvc.grad(U, None)
        w = limited_linear_v_weights(m, flux, U.internal, grad.internal, 1.)
        effective = a * mu
        tau = _dev2_T(grad.internal) * effective[:, None, None]
        tb = _dev2_T(grad.boundary_face_values()) * effective[m.owner[m.n_internal_faces:], None, None]
        div = fvc.surface_integrate(m, torch.einsum("fi,fij->fj", m.Sf, fvc.interpolate_cells(m, tau, tb)))
        eq = (fvm.div(flux, U, w) - fvm.Sp(fvc.div_flux(m, flux), U)
              - fvm.laplacian(_faces(m, effective), U, self._sn) - div)
        drag = self.darcy * mu / a.clamp_min(RESIDUAL)
        eq.diag += (3 * drag + exchange) * m.V
        eq.source += m.V[:, None] * (2 * drag[:, None] * U.internal + exchange[:, None] * other.internal)
        if liquid:
            dp = self.capillary * (1.42 - 4.24 * a + 3.78 * a.square())
            eq.source -= (m.V * a * dp)[:, None] * fvc.grad(self.gas_fraction, None).internal
        relax_diagonal_dominance(eq, self.relax_U)
        return eq

    def _pressure(self, gas_eq, water_eq, gas_volume, old_alpha, mass_source):
        """pUf/pEqn。混合体積流束を圧力で補正し、抗力の連立式から相対速度を戻す。"""
        m = self.mesh
        ni = m.n_internal_faces
        outlet = m.patch(self.outlet_patch).slice
        p = self.p
        a = fvc.interpolate(self.gas_fraction)
        b = 1 - a
        blend = ((a - 0.3) / 0.4).clamp(0, 1)
        drag = (blend * b.clamp_min(RESIDUAL) * _faces(m, _drag(self.re_water, self.mu, self.drop))
                + (1 - blend) * a.clamp_min(RESIDUAL) * _faces(m, _drag(self.re_air, MU, self.gas_d)))
        rdt = _faces(m, self.rdt)
        old_rho = self.rho if self._previous_rho is None else self._previous_rho
        ag = _faces(m, old_alpha.clamp_min(RESIDUAL) * old_rho) * rdt
        aw = _faces(m, (1 - old_alpha).clamp_min(RESIDUAL)) * RHO * rdt
        rg = (ag + _faces(m, gas_eq.A()) + drag).reciprocal()
        rw = (aw + _faces(m, water_eq.A()) + drag).reciprocal()
        pg = a.clamp_min(RESIDUAL) * rg
        pw = b.clamp_min(RESIDUAL) * rw
        pressure_coeff = a * pg + b * pw
        old_g, old_w = self.gas_flux, self.water_flux
        psi = self.rho / self.p_thermo
        volume_div = fvc.div_flux(m, gas_volume)
        if not self.continuous_water:
            # pUf/pEqn.H の圧縮性項。PEMFC・PEMFC_surface の ddtSchemes では ddt(α,ρ) と ddt(p_rgh) は
            # steadyState だが、ρ を外に出した ddt(alpha.air) だけは localEuler。3 回の副反復を通じた変化を使う。
            # PEMEC は ddt(α,ρ) も localEuler で、両者の差 α₀(ρ−ρ₀)/Δt を下の storage として入れる。
            volume_div = volume_div + (self.alpha - old_alpha) * self.rdt
        gas_div = mass_source + self.evaporation - fvc.div_flux(m, self.phi)
        self.water_div = (self.liquid_source - self.evaporation) / RHO
        for _ in range(self.n_correctors):
            mix = self.alpha * self.rho + (1 - self.alpha) * RHO
            hydro = mix * self.gh
            p.internal = self._p_abs - hydro
            p.patch_field(self.outlet_patch).value = self.p_out - mix[m.owner[outlet]] * self.ghf[outlet]
            p.correct_boundary_conditions()
            previous = p.internal.clone()
            buoyancy = self.ghf.new_zeros(m.n_faces)
            buoyancy[:ni] = (self.ghf[:ni] * (mix[m.neighbour] - mix[m.own_int])
                             * m.delta_coeffs[:ni] * m.magSf[:ni])
            relative = (_faces(m, self.rho) - RHO) * (m.Sf @ self.g)
            hg = rg * (ag * old_g + (_faces(m, gas_eq.H()) * m.Sf).sum(-1)) - pg * (buoyancy - b * relative)
            hw = rw * (aw * old_w + (_faces(m, water_eq.H()) * m.Sf).sum(-1)) - pw * (buoyancy + a * relative)
            pred = a * (hg + rg * drag * self.water_flux) + b * (hw + rw * drag * self.gas_flux)
            # fixedFluxPressure の面では既知の流束をそのまま発散に入れる。
            imposed = pred.clone()
            imposed[ni:] = (a * old_g + b * old_w)[ni:]
            imposed[outlet] = pred[outlet]
            self.gas_div = gas_div / self.rho + volume_div
            eq = (-fvm.laplacian(pressure_coeff, p, self._sn) + fvc.div_flux(m, imposed)
                  == self.gas_div + self.water_div)
            if self.continuous_water:
                # fvc::ddt(α,ρ) − ρ ddt(α) と気体の圧縮性による圧力変化（localEuler）。
                storage = self.rdt * old_alpha * (self.rho - old_rho) / self.rho
                compress = self.rdt * self.alpha * psi / self.rho
                eq.diag += m.V * compress
                eq.source += m.V * (compress * previous - storage)
            self._solve_pressure(eq)
            if self.continuous_water:
                self.gas_div -= storage + compress * (p.internal - previous)
            self.mixture_flux = imposed + eq.flux()
            gradient = (self.mixture_flux - pred) / pressure_coeff
            ug = hg + pg * gradient
            uw = hw + pw * gradient
            slip = (uw + rw * drag * ug - ug - rg * drag * uw) / (1 - rg * rw * drag.square())
            self.gas_flux = self.mixture_flux - b * slip
            self.water_flux = self.mixture_flux + a * slip
            for field, flux, old in ((self.U, self.gas_flux, old_g), (self.water_velocity, self.water_flux, old_w)):
                flux[ni:outlet.start] = old[ni:outlet.start]
                flux[outlet.stop:] = old[outlet.stop:]
                field.internal = reconstruct(m, flux)
                field.patch_field(self.outlet_patch).update_flux(flux[outlet])
                field.correct_boundary_conditions()
            self._p_abs = (p.internal + hydro).clamp_min(self.p_min)
            self.rho = self.rho + psi * (self._p_abs - hydro - previous)
        self._p_abs_b = self._p_abs[m.owner[ni:]].clone()
        self._p_abs_b[outlet.start - ni:outlet.stop - ni] = self.p_out
        p.internal = self._p_abs - (self.alpha * self.rho + (1 - self.alpha) * RHO) * self.gh
        p.correct_boundary_conditions()

    def _energy(self, old_alpha=None):
        """液相の内部エネルギー。等温指定でも上流は液相と界面の温度を解く。"""
        m = self.mesh
        t = self.water_temperature
        q = self.liquid_mass_flux
        # YEqns の直後は不活性種と μ、κ/Cp は更新前。heThermo::kappa はその時点の
        # 活性種と前の不活性種を混ぜた Cp を掛け直す。相間物質移動の係数は変えない。
        mixed = torch.stack([*(y.internal for y in self.Ya), self.Y[:, -1]], dim=1)
        mixed = mixed / mixed.sum(-1, keepdim=True)
        cp = self.gas.cp_mass(self.T, mixed)
        self._heat_coefficients(self._k_over_cp * cp, cp - self.gas.R / self.gas.mean_W(mixed))
        # copiedFixedValue は膜に面する液水の温度を、同じ面の気相温度に固定する。
        wall = t.patch_field("air_to_electrolyte")
        wall.value = self.T[wall.patch.face_cells].clone()
        t.patch_field(self.outlet_patch).update_flux(self.water_flux[m.patch(self.outlet_patch).slice])
        t.correct_boundary_conditions()
        # sensibleInternalEnergy。圧力が一様でないと、T と e は移流の制限係数も拡散も異なる。
        e = t.copy("e.water")
        # ほぼ一様な場では温度との換算の丸めでも limitedLinear の重みが変わる。
        e.internal = (CP * (t.internal - 298.15) - self.p_thermo / RHO
                      if self._liquid_e is None else self._liquid_e)
        for pf in e.boundary:
            if pf.patch.is_empty:
                continue
            start = pf.patch.start - m.n_internal_faces
            pv = self._p_abs_b[start:start + pf.patch.size] / RHO
            pf.value = CP * (pf.value - 298.15) - pv
            if pf.patch.name == self.outlet_patch:
                pf.inlet_value = CP * (pf.inlet_value - 298.15) - pv
        w = limited_linear_weights(m, q, e.internal, fvc.grad(e, None).internal, 1.)
        # heEqn の陽的な運動エネルギー輸送。境界の K も速度の境界値から求める。
        kinetic = 0.5 * self.water_velocity.internal.square().sum(-1)
        kb = 0.5 * self.water_velocity.boundary_face_values().square().sum(-1)
        gk = fvc.surface_integrate(m, m.Sf * fvc.interpolate_cells(m, kinetic, kb)[:, None])
        wk = limited_linear_weights(m, q, kinetic, gk, 1.)
        kf = fvc.interpolate_cells(m, kinetic, kb, wk)
        cont = fvc.div_flux(m, q)
        # heEqn の porosity は内部セルのみ上書きし、境界では初期値 1 のまま。
        k = fvc.interpolate_cells(m, (1 - self.alpha) * self.porosity,
                                  1 - self.gas_fraction.boundary_face_values()) * (K / CP)
        eff = self.hw * self.hg / (self.hw + self.hg)
        condense = (-self.evaporation).clamp_min(0)
        transferred = (CP * (self.interface_T - 298.15) - self.p_thermo / RHO
                       + 0.5 * self.U.internal.square().sum(-1) - kinetic)
        source = (self.hw * (self.interface_T - t.internal) + eff / CP * e.internal
                  + (1 - self.alpha) * RHO * (self.water_velocity.internal @ self.g)
                  + condense * transferred + cont * kinetic - fvc.div_flux(m, q * kf))
        eq = (fvm.div(q, e, w) + fvm.SuSp(-cont, e) - fvm.laplacian(k, e, self._sn)
              + fvm.Sp(eff / CP + condense, e)) == source
        relax_diagonal_dominance(eq)
        self._solve_species(eq)
        self._liquid_e = e.internal if self.store_liquid_energy else None
        t.internal = (e.internal + self.p_thermo / RHO) / CP + 298.15

    def map_heat(self, thermal):
        """連続相へ戻す界面熱と蒸発によるエネルギー移動。潜熱は界面温度に含まれる。"""
        m = self.region.sub.cell_map
        thermal.Q[m] += self.alpha * self.rho * (self.U.internal @ self.g)
        # 72e4415 の基底と派生で cellMap の const が異なり、主メッシュには空の行列が返る。
        if not thermal.solver.interface_heat:
            return
        evap = self.evaporation.clamp_min(0)
        gas = self.gas
        t = self.interface_T
        ref = torch.full_like(t, 298.15)
        h = ((gas.h_over_RT(t) * t[:, None] - gas.h_over_RT(ref) * ref[:, None]) * gas.R / gas.W
             * self.Y).sum(-1)
        energy = h - gas.R * t / gas.mean_W(self.Y)
        kinetic = 0.5 * (self.water_velocity.internal.square() - self.U.internal.square()).sum(-1)
        cp = gas.cp_mass(self.T, self.Y)
        thermal.Q[m] += self.hg * (t - self.T) + evap * (energy + kinetic - cp * self.T)
        thermal.dQdT[m] -= self.hg + self.hg * self.hw / (self.hg + self.hw) + evap * cp

    def solve(self, species_source, mass_source):
        if self.surface_patch is None:
            self._time_scale()
        old_alpha = self.alpha
        gas_volume = self._transport_alpha()
        self._species(species_source)
        gas_eq = self._momentum(self.U, self.phi, self.alpha, self.mu, self.evaporation.clamp_min(0),
                                self.water_velocity, False)
        water_eq = self._momentum(self.water_velocity, self.liquid_mass_flux, 1 - self.alpha, MU,
                                  (-self.evaporation).clamp_min(0), self.U, True)
        self._energy(old_alpha)
        old_pressure = self.p_thermo
        self._pressure(gas_eq, water_eq, gas_volume, old_alpha, mass_source)
        # e = Cp (T - Tref) - p/ρ が圧力補正前後で同じになるよう液温を戻す。
        if self._liquid_e is None:
            self.water_temperature.internal += (self.p_thermo - old_pressure) / (RHO * CP)
        else:
            self.water_temperature.internal = (self._liquid_e + self.p_thermo / RHO) / CP + 298.15
        self.water_temperature.correct_boundary_conditions()
        self._close()
        return self.last
