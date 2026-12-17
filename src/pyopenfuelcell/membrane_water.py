"""面反応 PEMFC の膜。固定電荷あたりの水分子数 λ の定常保存式を電解質領域だけで解く。"""

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field
from pyopenfoam.linesolve import LduBiCGStab
from pyopenfoam.schemes import upwind_weights

from .dissolved_water import conductivity, diffusivity, equilibrium_lambda, saturation_pressure
from .flow import relax_diagonal_dominance
from .regions import laplacian_scheme
from .surface import _MassFraction


class _WaterContent(_MassFraction):
    """収着と拡散・電気浸透を釣り合わせる混合境界。未知数は λ。"""

    type_name = "membraneWaterContent"


class MembraneWater:
    """平板の全セルを燃料側の面に対応付け、各列の電流を保存する。横方向にも水は拡散する。"""

    def __init__(self, region, electrodes, data, nonorth_correction):
        self.data = data
        self.mesh = m = region.mesh
        self.main = region.sub.cell_map
        self.sn = laplacian_scheme(m, nonorth_correction)
        self.rho_on_ew = data["rho_on_ew"]
        if min(self.rho_on_ew, data["initial"], data["diffusion_scale"], data["liquid_lambda"]) <= 0 or min(
                data["drag"], data["gas_rate"], data["liquid_rate"]) < 0:
            raise ValueError("invalid PEM membrane parameters")
        self.water = make_field("lambda", m, data["initial"], {})
        self._linear = None
        self.boundaries = {}
        self.order = {}
        self.to_fluid = {}
        # 流体と膜のパッチには共通の主メッシュ面番号がある。配列順は一致しなくてよい。
        for name, side in electrodes.items():
            i = m.patch_index("electrolyte_to_acl" if name == "fuel" else "electrolyte_to_ccl")
            patch = m.patches[i]
            ids = region.sub.face_map[patch.slice]
            order = side.main.argsort()[ids.argsort().argsort()]
            if not torch.equal(side.main[order], ids):
                raise ValueError("nonconformal membrane interface")
            self.order[name] = order  # 膜の面順 → 流体の面番号
            self.to_fluid[name] = order.argsort()
            self.boundaries[name] = self.water.boundary[i] = _WaterContent(patch, m)
        self.area = electrodes["fuel"].area
        fuel_cells = self.boundaries["fuel"].patch.face_cells[self.to_fluid["fuel"]]
        xy = torch.round(m.C[:, :2] * 1e10).long()
        keys, inv = torch.unique(xy, dim=0, return_inverse=True)
        if len(keys) != len(fuel_cells) or len(inv[fuel_cells].unique()) != len(keys):
            raise ValueError("membrane requires straight through-plane columns")
        self.columns = inv[fuel_cells].argsort()[inv]
        self.gas_out, self.liquid_out = {}, {}

    @property
    def hydration(self):
        return self.water.internal

    def correct(self, T):
        """抵抗 [Ω m²] は各セルの厚さを伝導率で割った和。物性は解く直前の λ による。"""
        self.sigma = conductivity(self.hydration, T)
        self.D = self.data["diffusion_scale"] * diffusivity(self.hydration, T)
        self.resistance = torch.zeros_like(self.area).index_add_(0, self.columns, self.mesh.V / self.sigma) / self.area

    def solve(self, j, fluids, electrodes, temperatures):
        """正の電流は燃料から空気へ。各相への正味流出量 [mol/s] は流体側の面順で返す。"""
        m, d = self.mesh, self.data
        rho = self.rho_on_ew
        self.current = j[self.columns[m.owner]] * m.Sf[:, 2]
        self.drag = self.current * (d["drag"] / fluids["fuel"].gas.F)
        D = rho * self.D
        diff = fvc.interpolate_cells(m, D, D[m.owner[m.n_internal_faces:]])
        exchange = {}
        for name, bc in self.boundaries.items():
            side, fl = electrodes[name], fluids[name]
            order = self.order[name]
            water = fl.gas.mole_fractions(fl.Y_b[side.b])[:, fl.gas.index("H2O")]
            pressure = fl.p_thermo[side.cells] if fl._p_abs_b is None else fl._p_abs_b[side.b]
            activity = water * pressure / saturation_pressure(temperatures[name])
            eq_g = equilibrium_lambda(activity.clamp(0, 1))
            wet = 1 - fl.alpha[side.cells] if name == "air" else torch.zeros_like(water)
            kg = rho * side.area * d["gas_rate"] * (1 - wet)
            kl = rho * side.area * d["liquid_rate"] * wet
            exchange[name] = kg, kl, eq_g
            f = bc.patch.slice
            G = diff[f] * m.magSf[f] * bc.delta_coeffs
            # drag λ_b − G (λ_b − λ_P) = kg (λ_b − λ_g) + kl (λ_b − λ_l)
            bc.set_flux((kg + kl)[order] - self.drag[f], (kg * eq_g + kl * d["liquid_lambda"])[order], G)
        self.water.correct_boundary_conditions()
        eq = (fvm.div(self.drag, self.water, upwind_weights(m, self.drag))
              - fvm.laplacian(diff, self.water, self.sn))
        old_diag = eq.diag
        if d["relax"]:
            # fvSolution の lambda 1 でも、流出側で対角優位化による項が残る。
            relax_diagonal_dominance(eq)
        if self._linear is None:
            self._linear = LduBiCGStab(eq.addressing, m.C)
        diagonal = eq._add_to_internal(eq.diag, eq.internal_coeffs, None)
        rhs = eq._add_to_internal(eq.source, eq.boundary_coeffs, None)
        self._linear.update(diagonal, eq.lower, eq.upper)
        w, info = self._linear.solve(rhs, self.hydration, tol=1e-12)
        if not info.converged or not bool((w > 0).all()):
            raise RuntimeError(f"膜の含水率が不正です（最小 λ={float(w.min())}, {info}）")
        self.relaxation = (eq.diag - old_diag) @ (w - self.hydration)
        self.water.internal = w
        self.water.correct_boundary_conditions()
        self.inventory = rho * (w @ m.V)
        for name, bc in self.boundaries.items():
            kg, kl, eq_g = exchange[name]
            value = bc.value[self.to_fluid[name]]
            self.gas_out[name] = kg * (value - eq_g)
            self.liquid_out[name] = kl * (value - d["liquid_lambda"])
        self.balance = sum((self.gas_out[k] + self.liquid_out[k]).sum() for k in self.boundaries)
