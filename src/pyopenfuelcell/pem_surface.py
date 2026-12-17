"""低温 PEMFC の面反応。熱と膜水は電解質領域へ、質量は流体の境界へ渡す。"""

import torch

from pyopenfoam.fields import FixedValuePatchField

from .membrane_water import MembraneWater
from .pem import initialize_fluids, liquid_enthalpy, liquid_entropy
from .surface import SurfaceReaction, surface_current
from .two_phase import RHO

WATER = 18.01534e-3  # 液水 [kg/mol]。上流は収着する水蒸気にもこの値を使う。


def _impose(fl, side):
    """相ごとの生成 [kg/s] から外向きの速度・体積流束と気相の混合境界を同時に設定する。"""
    f = side.faces
    fl.phi[f] = -side.total
    volume = -side.total / fl.rho_b[side.b]
    if fl.name == "air":
        liquid = -side.liquid / RHO
        total = volume.abs() + liquid.abs()
        # 相が無いときも給水できるよう、境界の相分率には絶対体積流量の比を使う。
        alpha = torch.where(total > 0, volume.abs() / total.clamp_min(1e-100), fl.alpha[side.cells])
        fl.gas_fraction.patch_field(side.name).value = alpha
        fl.mixture_flux[f] = volume + liquid
        fl.water_flux[f] = liquid.sign() * total
        fl.water_velocity.patch_field(side.name).value = fl.mesh.nf[f] * (fl.water_flux[f] / side.area)[:, None]
        volume = volume.sign() * total
        fl.gas_flux[f] = volume
        if hasattr(fl, "liquid_mass_flux"):
            fl.liquid_mass_flux[f] = -side.liquid
    fl.U.patch_field(side.name).value = fl.mesh.nf[f] * (volume / side.area)[:, None]
    side.update_species(fl)


class PemSurface(SurfaceReaction):
    """上流 pemSurfaceElectroChemicalModel。電流と抵抗は燃料側の面順、収着は両極の面順。"""

    def __init__(self, solver, upstream, nonorth_correction):
        initialize_fluids(solver, None)
        super().__init__(solver, upstream, liquid_product=WATER)
        region = solver.cell.region("electrolyte")
        self.to_fuel = self.to_air.argsort()
        self.membrane = MembraneWater(region, self.electrodes, self.data["membrane"], nonorth_correction)
        air = solver.fluids["air"]
        # 0.orig の混合境界はセルの初期正規化の対象外。O2・H2O は入口と同じ指定値。
        for k, y in enumerate(air.Ya):
            y.patch_field(self.electrodes["air"].name).value.fill_(air.y_in[k])
        i = air.mesh.patch_index(self.electrodes["air"].name)
        air.gas_fraction.boundary[i] = FixedValuePatchField(air.mesh.patches[i], air.mesh, 1, {"value": 1.})

    def evaluate(self, solver):
        m, membrane = solver.cell.mesh, self.membrane
        a, c = self.electrodes["fuel"], self.electrodes["air"]
        fuel, air = solver.fluids["fuel"], solver.fluids["air"]
        R, F = fuel.gas.R, fuel.gas.F
        Ta, Tc, dH, dG = self.gas_thermodynamics(solver, harmonic=True)
        h = WATER * liquid_enthalpy(Ta)
        dH += h
        dG += h - Ta * WATER * liquid_entropy(Ta)
        self.E = -dG / (2 * F)
        membrane.correct(solver.T0 if solver.thermal is None else solver.thermal.T.internal[membrane.main])
        j0c = c.exchange(air) * air.alpha[c.cells].pow(1.5)
        self.j, self.voltage = surface_current(
            self.area, self.E, self.data["asr"] + membrane.resistance, a.exchange(fuel), j0c[self.to_air],
            R * Ta / F, R * Tc / F, voltage=solver.voltage, current_density=solver.current_density)
        if bool((self.j < 0).any()):
            raise ValueError("PEMFC_surface requires fuel-cell current direction")
        a.current = self.j * a.area
        c.current[self.to_air] = a.current
        temperatures = {"fuel": Ta, "air": Tc[self.to_fuel]}
        membrane.solve(self.j, solver.fluids, self.electrodes, temperatures)
        self.heat = a.current * (-dH / (2 * F) - self.voltage)
        self.heat_source.zero_().index_add_(0, self.heat_cells, self.heat / m.V[self.heat_cells])
        self.sorption_heat = {}
        for name, side in self.electrodes.items():
            fl = solver.fluids[name]
            gas, liquid = membrane.gas_out[name], membrane.liquid_out[name]
            k = fl.gas.index("H2O")
            side.production = side.current[:, None] * side.masses / (2 * F)
            side.production[:, k] = gas * WATER
            side.total = side.production.sum(-1)
            if name == "air":
                side.liquid = (side.current / (2 * F) + liquid) * WATER
            _impose(fl, side)
            T = temperatures[name]
            vapour = R * T * fl.gas.h_over_RT(T)[:, k] / fl.gas.W[k]
            power = gas * WATER * (liquid_enthalpy(T) - vapour) - (gas + liquid) * membrane.data["sorption_heat"]
            self.sorption_heat[name] = power
            cells = membrane.main[membrane.boundaries[name].patch.face_cells]
            self.heat_source.index_add_(0, cells, power[membrane.order[name]] / m.V[cells])
            if not solver.solve_flow:
                fl._close()

    def step(self, solver):
        # 上流 setRDeltaT は今回の反応境界を与える前の相流束を使う。
        if solver.solve_flow:
            solver.fluids["air"]._time_scale()
        solver.update_reactions()
        if solver.solve_flow:
            for name, fl in solver.fluids.items():
                if self.upstream is not None and not solver.history and name == "fuel":
                    from ._soec import InitialConvection

                    fl._initial_convection = InitialConvection(self.upstream, fl.Ya[0], name)
                fl.solve(*solver.species_sources(name))
                # finalize は各相の物性を更新する。気液の界面温度と膜は進めない。
                fl._update_rho()
                fl.update_diffusivity()
                _impose(fl, self.electrodes[name])
                fl._close()
            solver.fluids["air"]._previous_rho = solver.fluids["air"].rho
        rec = solver.report()
        if solver.thermal is not None:
            rec.update(solver.thermal.solve())
        solver.history.append(rec)
        return rec

    def report(self):
        rec = super().report()
        membrane = self.membrane
        if not hasattr(membrane, "balance"):
            return rec
        rec.update(membrane_water=float(membrane.inventory), water_balance=float(membrane.balance),
                   membrane_resistance=float((membrane.resistance @ self.area) / self.area.sum()),
                   sorption_heat=float(sum(q.sum() for q in self.sorption_heat.values())))
        return rec
