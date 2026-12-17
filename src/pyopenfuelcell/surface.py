"""平板 SOFC の面反応（上流 surfaceElectroChemicalModel、surfaceReaction、surfaceCoupling）。

燃料側の面順で反応を解く。電極間で面積を掛けた電流 [A] を写し、両極の化学種と
質量の流量 [kg/s]、電解質での発熱 [W] を同じ電流から計算する。単相、静止した整合格子用。
"""

from __future__ import annotations

import torch

from pyopenfoam.fields import PatchField


def surface_current(area, E, asr, j0a, j0c, ka, kc, *, voltage=None, current_density=None):
    """対称 Butler–Volmer の逆関数と抵抗を直列にした面電流密度 [A/m²] と端子電圧 [V]。

    j0 は濃度補正後の交換電流密度、k = 2RT/(nF)。電圧一定なら面ごとの Newton 法。
    定電流なら電圧も更新する。電圧の区間は有効な面に一様に電流を流した場合の両端で、
    面積平均電流の微分から予測した電圧が区間を外れたら二分する。
    """
    if (voltage is None) == (current_density is None):
        raise ValueError("specify voltage or current_density")
    minimum_asr = float(asr.min()) if torch.is_tensor(asr) else asr
    if minimum_asr <= 0 or bool(((j0a < 0) | (j0c < 0)).any()):
        raise ValueError("ASR must be positive and exchange currents nonnegative")
    active = (j0a > 0) & (j0c > 0)
    total = area.sum()
    weight = torch.where(active, area / total, 0.0)
    if not bool(active.any()):
        if current_density:
            raise ValueError("no active reaction area")
        v = float((E * area).sum() / total) if voltage is None else voltage
        return torch.zeros_like(E), v
    a = torch.where(active, 2 * j0a, 1.0)
    c = torch.where(active, 2 * j0c, 1.0)

    def loss(j):
        return asr * j + ka * torch.asinh(j / a) + kc * torch.asinh(j / c)

    v = voltage
    if v is None:
        trial = E - loss(current_density / weight.sum())
        lo = trial.masked_fill(~active, torch.inf).min()
        hi = trial.masked_fill(~active, -torch.inf).max()
        v = (lo + hi) / 2
    for _ in range(80):
        # 正負いずれも、0 から始めれば単調に解へ近づく（損失の微分は |j| とともに減少）。
        dv = torch.where(active, E - v, 0.0)
        j = torch.zeros_like(E)
        for _ in range(80):
            slope = asr + ka / torch.hypot(j, a) + kc / torch.hypot(j, c)
            residual = dv - loss(j)
            if float(residual.abs().max()) <= min(1e-10, 0.5e-6 * minimum_asr):
                break
            j = j + residual / slope
        else:
            raise RuntimeError("surface current did not converge")
        if voltage is not None:
            return j, voltage
        error = (j * weight).sum() - current_density
        if abs(float(error)) <= 1e-6:
            return j, float(v)
        lo = torch.where(error > 0, v, lo)
        hi = torch.where(error > 0, hi, v)
        trial = v + error / (weight / slope).sum()
        v = torch.where((lo < trial) & (trial < hi), trial, (lo + hi) / 2)
    raise RuntimeError("surface voltage did not converge")


class _MassFraction(PatchField):
    """surfaceReactionMassFraction。面の対流と拡散を足すと指定した外向き流量 −ṁ_i になる。"""

    type_name = "surfaceReactionMassFraction"

    def __init__(self, patch, mesh):
        super().__init__(patch, mesh, 1)
        self.fraction = self.offset = torch.zeros_like(self.value)

    def set_flux(self, total, production, conductance):
        # G = ρD A/δ、Y_b = (G Y_P + ṁ_i + J_DGM)/(G + ṁ)。流出時は fraction が負にもなる。
        self.fraction = total / (conductance + total)
        self.offset = production / (conductance + total)

    def evaluate(self, internal):
        self.value = (1 - self.fraction) * self.patch_internal(internal) + self.offset

    def value_internal_coeffs(self, w):
        return 1 - self.fraction

    def value_boundary_coeffs(self, w):
        return self.offset

    def gradient_internal_coeffs(self):
        return -self.fraction * self.delta_coeffs

    def gradient_boundary_coeffs(self):
        return self.offset * self.delta_coeffs


class _Electrode:
    """片側の反応境界。生成を正とする。速度は法線成分だけを持つ。"""

    def __init__(self, fl, data):
        mesh = fl.mesh
        self.data = data
        self.name = f"{fl.name}_to_electrolyte"
        pi = mesh.patch_index(self.name)
        patch = mesh.patches[pi]
        self.faces = sl = patch.slice
        self.b = slice(sl.start - mesh.n_internal_faces, sl.stop - mesh.n_internal_faces)
        self.cells = patch.face_cells
        self.area = mesh.magSf[sl]
        self.main = fl.region.sub.face_map[sl]
        self.nu = torch.zeros_like(fl.gas.W)
        for sp, nu in data["stoich"].items():
            self.nu[fl.gas.index(sp)] = nu
        self.masses = self.nu * fl.gas.W
        self.current = torch.zeros_like(self.area)
        self.dgm = fl.dgm_active and bool(fl.dgm_mask[self.cells].all())
        if data["electrons"] <= 0 or data["j0"] < 0 or any(r <= 0 for _, r in data["reactants"].values()):
            raise ValueError("invalid surface kinetics")
        for y in fl.Ya:
            y.boundary[pi] = _MassFraction(patch, mesh)
            y.boundary[pi].evaluate(y.internal)
        fl.surface_patch = self

    def exchange(self, fl):
        j0 = torch.full_like(self.area, self.data["j0"])
        for sp, (power, ref) in self.data["reactants"].items():
            k = fl.gas.index(sp)
            j0 *= (fl.rho_b[self.b] * fl.Y_b[self.b, k] / (fl.gas.W[k] * ref)) ** power
        return j0

    def correct_diffusion(self, fl):
        """反応面の DGM と Fick の差。化学種の式と混合境界で同じ補正を使う。"""
        if not self.dgm:
            return
        m, b, cells = fl.mesh, self.b, self.cells
        dc = m.delta_coeffs[self.faces, None]
        xf = fl.gas.mole_fractions(fl.Y_b[b])
        gx = (xf - fl.X[cells]) * dc
        gx -= xf * gx.sum(-1, keepdim=True)
        p = fl.p_thermo[cells]  # 直交・重力なし、法線圧力勾配は 0
        flux = fl._dgm_mass_flux(xf, gx, fl.T_b[b], p, torch.zeros_like(p), fl.eps_tau[cells], fl.d_pore[cells])
        base = -fl.rho_b[b, None] * fl.D[cells] * dc * (fl.Y_b[b] - fl.Y[cells])
        base[:, -1] = -base[:, :-1].sum(-1)
        fl.dgm_correction[self.faces] = (flux - base) * self.area[:, None]

    def update_species(self, fl):
        for k, y in enumerate(fl.Ya):
            pf = y.patch_field(self.name)
            production = self.production[:, k]
            if self.dgm:
                production = production + fl.dgm_correction[self.faces, k]
            G = fl.rho_b[self.b] * fl.D[self.cells, k] * self.area * pf.delta_coeffs
            if hasattr(fl, "gas_fraction"):
                G = G * fl.gas_fraction.patch_field(self.name).value
            pf.set_flux(self.total, production, G)
            pf.evaluate(y.internal)

    def impose(self, fl, nF):
        self.production = self.current[:, None] * self.masses / nF
        self.total = self.production.sum(-1)
        self.update_species(fl)
        # 上流の圧力補正は、反応更新前の組成で求めた ψ を保持する。
        # Y_b は化学種を解く直前の _close で更新する。
        speed = -self.total / (fl.rho_b[self.b] * self.area)
        fl.U.patch_field(self.name).value = fl.mesh.nf[self.faces] * speed[:, None]
        fl.phi[self.faces] = -self.total


def _match_faces(mesh, fuel, air, thickness):
    """中心を平行移動して対応を決める。並び順によらず面積と一対一対応を確認する。"""
    a, c = mesh.Cf[fuel.main], mesh.Cf[air.main]
    if len(a) == 0 or len(a) != len(c):
        raise ValueError("surface patches must have the same nonzero size")

    def keys(x):
        return [tuple(row) for row in (x[:, :2] * 1e10).round().long().tolist()]

    index = {k: i for i, k in enumerate(keys(c))}
    ids = [index.get(k, -1) for k in keys(a)]
    if min(ids) < 0 or len(set(ids)) != len(a):
        raise ValueError("surface patches are not one-to-one")
    ids = torch.tensor(ids, device=mesh.device)
    offset = a.new_tensor([0, 0, thickness])
    if not torch.allclose(a + offset, c[ids], atol=1e-8, rtol=0) or not torch.allclose(
            fuel.area, air.area[ids], atol=0, rtol=1e-6):
        raise ValueError("surface patches must be translated and conformal")
    return ids


class SurfaceReaction:
    """面での電気化学。j [A/m²]・E [V]・heat [W] は燃料側の面順、heat_source [W/m³] は主セル順。"""

    def __init__(self, solver, upstream=None, *, liquid_product=0.0):
        self.upstream = upstream
        cell = solver.cell
        self.data = d = cell.properties.surface
        if not d or solver.reactions or d["electrons"] <= 0 or d["asr"] <= 0:
            raise ValueError("SOFC_surface requires surface kinetics and positive electrons and ASR")
        self.electrodes = {name: _Electrode(fl, d[name]) for name, fl in solver.fluids.items()}
        a, c = self.electrodes["fuel"], self.electrodes["air"]
        mass = torch.cat((a.masses, c.masses))
        if not bool(mass.abs().sum() > 0) or bool((mass.sum() + liquid_product).abs() > 1e-5 * mass.abs().sum()):
            raise ValueError("surface stoichiometry must conserve mass")
        m = cell.mesh
        thickness = cell.spec.electrolyte_thickness if cell.spec else 2e-5
        self.to_air = _match_faces(m, a, c, thickness)
        self.main_faces = torch.cat([a.main, c.main])
        # 気相と電解質の境界は主メッシュで同一の内部面。気相と逆側のセルにだけ入れる。
        gas_cells = solver.fluids["fuel"].region.sub.cell_map[a.cells]
        self.heat_cells = torch.where(m.owner[a.main] == gas_cells, m.neighbour[a.main], m.owner[a.main])
        if bool((cell.region("electrolyte").sub.parent_to_sub[self.heat_cells] < 0).any()):
            raise ValueError("heat deposition requires adjacent electrolyte cells")
        self.heat_source = torch.zeros_like(m.V)
        self.area = a.area
        self.j = self.E = self.heat = torch.zeros_like(a.area)
        self.voltage = float("nan")

    def gas_thermodynamics(self, solver, *, harmonic=False):
        m = solver.cell.mesh
        a, c = self.electrodes["fuel"], self.electrodes["air"]
        fuel, air = solver.fluids["fuel"], solver.fluids["air"]
        R = fuel.gas.R
        if solver.thermal is None:
            Ta = Tc = torch.full_like(a.area, solver.T0)
        else:
            T = solver.thermal.T.internal
            f = self.main_faces
            w = m.weights[f]
            if harmonic:
                # run/PEMFC_surface の主格子では interpolate(T) の既定が harmonic。
                Ta, Tc = (1 / ((1 - w) / T[m.owner[f]] + w / T[m.neighbour[f]])).chunk(2)
            else:
                Ta, Tc = (w * T[m.owner[f]] + (1 - w) * T[m.neighbour[f]]).chunk(2)
            Tc = Tc[self.to_air]
        # 上流と同じく両極の熱力学量は燃料側の界面温度で求め、速度式は各極の温度を使う。
        dH, dG = torch.zeros_like(Ta), torch.zeros_like(Ta)
        for fl, side in ((fuel, a), (air, c)):
            X = fl.gas.mole_fractions(fl.Y_b[side.b])
            p = fl.p_thermo[side.cells] if fl._p_abs_b is None else fl._p_abs_b[side.b]
            if side is c:
                X, p = X[self.to_air], p[self.to_air]
            h = (R * Ta)[:, None] * fl.gas.h_over_RT(Ta)
            s = fl.gas.entropy(p, Ta) - R * torch.log(X.clamp_min(1e-15))
            dH += (side.nu * h).sum(-1)
            dG += (side.nu * (h - Ta[:, None] * s)).sum(-1)
        return Ta, Tc, dH, dG

    def evaluate(self, solver):
        m = solver.cell.mesh
        a, c = self.electrodes["fuel"], self.electrodes["air"]
        fuel, air = solver.fluids["fuel"], solver.fluids["air"]
        R, F = fuel.gas.R, fuel.gas.F
        nF = self.data["electrons"] * F
        Ta, Tc, dH, dG = self.gas_thermodynamics(solver)
        self.E = -dG / nF
        ka = 2 * R * Ta / (a.data["electrons"] * F)
        kc = 2 * R * Tc / (c.data["electrons"] * F)
        self.j, self.voltage = surface_current(
            a.area, self.E, self.data["asr"], a.exchange(fuel), c.exchange(air)[self.to_air], ka, kc,
            voltage=solver.voltage, current_density=solver.current_density)
        a.current = self.j * a.area
        c.current[self.to_air] = a.current
        self.heat = a.current * (-dH / nF - self.voltage)
        self.heat_source.zero_().index_add_(0, self.heat_cells, self.heat / m.V[self.heat_cells])
        for name, side in self.electrodes.items():
            side.impose(solver.fluids[name], nF)
            if not solver.solve_flow:
                solver.fluids[name]._close()

    def correct(self, solver):
        for name, fl in solver.fluids.items():
            fl.correct()
            self.electrodes[name].correct_diffusion(fl)
        self.evaluate(solver)

    def step(self, solver):
        solver.update_reactions()
        if solver.solve_flow:
            for name, fl in solver.fluids.items():
                if self.upstream is not None and not solver.history:
                    # 上流の初回の limitedLinear は反応境界の値を与えてから補間する。
                    from ._soec import InitialConvection

                    fl._initial_convection = InitialConvection(self.upstream, fl.Ya[0], name)
                fl.solve(*solver.species_sources(name))
                # finalize：流れを解いた後も面電流は固定し、更新した物性で境界値を再計算する。
                fl.correct()
                side = self.electrodes[name]
                side.correct_diffusion(fl)
                side.impose(fl, self.data["electrons"] * fl.gas.F)
                fl._close()
        rec = solver.report()
        if solver.thermal is not None:
            rec.update(solver.thermal.solve())
        solver.history.append(rec)
        return rec

    def currents(self):
        return {"anode": float(self.electrodes["fuel"].current.sum()),
                "cathode": float(self.electrodes["air"].current.sum())}

    def report(self):
        I = self.electrodes["fuel"].current.sum()
        return {"voltage": self.voltage, "current_density": float(I / self.area.sum()),
                "collector_current": float(I), "heat": float(self.heat.sum())}
