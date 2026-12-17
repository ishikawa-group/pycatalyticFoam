"""低温 PEM の液水が関わる電極反応と膜の連成（run/PEMFC・PEMEC）。"""

import torch

from .dissolved_water import DissolvedWater, conductivity, saturation_pressure
from .electrochemistry import ElectrodeReaction
from .potential import _harmonic_face_values


def liquid_enthalpy(T):
    """液水の絶対エンタルピー [J/kg]。上流 thermophysicalProperties.water の hPolynomial。"""
    return -1.5833e7 + 4181 * (T - 298.15)


def liquid_entropy(T):
    """液水のエントロピー [J/(kg K)]。"""
    return 3887 + 4181 * torch.log(T / 298.15)


class LiquidCathode(ElectrodeReaction):
    """酸素還元とその逆反応。上流 standardNernst と同じく水の活量は 1、モル質量は気相の表から取る。"""

    def equilibrium(self, gas, p, T, X):
        k = gas.index("O2")
        oxygen = gas.gibbs(p, T)[:, k] + gas.R * T * X[:, k].clamp_min(self.x_min).log()
        w = self.liquid_T
        water = gas.W[gas.index("H2O")] * (liquid_enthalpy(w) - w * liquid_entropy(w))
        return self.stoich["H2O"] * (water - 0.5 * oxygen) / (self.n_e * gas.F)

    def heat(self, gas, p, T, Y=None):
        k = gas.index("O2")
        oxygen = gas.entropy(p, T)[:, k]
        if Y is not None:
            oxygen -= gas.R * gas.mole_fractions(Y)[:, k].clamp_min(self.x_min).log()
        ds = liquid_entropy(self.liquid_T) * gas.W[gas.index("H2O")] - 0.5 * oxygen
        current = self.j * self.stoich["H2O"]
        slope = -current * ds / (2 * gas.F)
        return -current * self.eta + T * slope, slope


def initialize_fluids(solver, case):
    """両方の低温 PEMFC に共通の初期圧力・流束・物理定数。"""
    for name, fl in solver.fluids.items():
        # v2606 の物理定数と初期圧力。燃料の拡散係数だけは初回も p_rgh を使う。
        fl.gas.R = 6.022141793e23 * 1.38065e-23
        fl.gas.F = 6.022141793e23 * 1.60218e-19
        if name == "fuel":
            fl.phi.zero_()
            fl._initial_pressure = 101325.0
            fl._diffusion_pressure = solver.p_out[name]
            if fl._p_abs is not None:
                fl._p_abs.fill_(101325.0)
            else:
                fl.p.internal.fill_(101325.0)
            if case is not None:
                from ._soec import InitialConvection

                fl._initial_convection = InitialConvection(case, fl.Ya[0], name)
        fl._update_rho()
        if name == "fuel" and fl.g is not None:
            # createFields.H は初回の拡散係数を評価した後、運動量の前に p から p_rgh を作る。
            fl.p.internal = fl.p_thermo - fl.rho * fl.gh
            fl.p.correct_boundary_conditions()


class Membrane(DissolvedWater):
    """電気・流体メッシュと溶存水の間の写像。上流で収着を更新するのは H2O が反応式にある極だけ。"""

    def __init__(self, solver, case, anode_sorption):
        ion = solver.electric["phiI"]
        pemec = solver.cell.cell_type == "PEMEC"
        super().__init__(ion.mesh, sn=ion._sn, initial=20. if pemec else 1., feedback=1e-4 if pemec else 2e-4)
        ion.variable_sigma = True
        self.anode_sorption = anode_sorption
        self.factor = torch.ones_like(self.hydration)
        for zone in ("acl", "ccl"):
            self.factor[self.mesh.cell_zones[zone]] = ((1 - 0.3) * 0.3) ** 1.5
        initialize_fluids(solver, case)
        self.update_conductivity(solver)

    def update_conductivity(self, solver):
        ion = solver.electric["phiI"]
        if solver.thermal is None:
            self.T = torch.full_like(self.hydration, solver.T0)
        else:
            self.T = solver.thermal.T.internal[ion.region.sub.cell_map]
        ion.sigma = self.factor * conductivity(self.hydration, self.T)
        ion.sigma_f = _harmonic_face_values(self.mesh, ion.sigma)

    def correct(self, solver):
        self.update_conductivity(solver)
        for name, rx in solver.reactions.items():
            if name == "anode" and not self.anode_sorption:
                continue
            fl = solver.fluids[rx.fluid]
            cells, _, ids = solver._links[name]
            a = fl.X[cells, fl.gas.index("H2O")] * fl.p_thermo[cells] / saturation_pressure(fl.T[cells])
            if name == "cathode":
                rx.liquid_T = fl.liquid_T[cells]
                a += 2 * (1 - fl.alpha[cells])
            self.sorption(ids, a)

    def update_liquid_source(self, solver):
        """空気極の生成水から膜に入る量を引く。電気連成ごとに更新し、初回の値を圧力補正に使う。"""
        fl = solver.fluids["air"]
        cells, _, ids = solver._links["cathode"]
        rx = solver.reactions["cathode"]
        production = rx.stoich["H2O"] * rx.j / (2 * fl.gas.F)
        W = fl.gas.W[fl.gas.index("H2O")]
        fl.liquid_source[cells] = production * W - self.source[ids] * W

    def route(self, solver, name, S):
        """空気極では水を全て液相へ渡す。燃料極の収着は水蒸気から差し引く。"""
        fl = solver.fluids[name]
        k = fl.gas.index("H2O")
        if name == "air":
            S[:, k] = 0
        else:
            cells, _, ids = solver._links["anode"]
            S[cells, k] -= self.source[ids] * fl.gas.W[k]
