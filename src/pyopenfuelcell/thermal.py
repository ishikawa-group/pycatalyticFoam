"""熱の連成：主メッシュ（セル全体）の温度の式（openFuelCell2 ``fuelCellSystem::solveThermal``）。

各擬似時間ステップで、電気化学・流れの連成のあとに 1 回解く（上流と同じ順）：

    ∇·(ρc_pφ T) − (∇·ρc_pφ) T − ∇·(k ∇T) = Q + (∂Q/∂T)(T − T_old)

- ρc_pφ [W/K]：流体の領域の質量流束 × 面の c_p（内部面は c_p の線形補間、境界面は境界の値）を主メッシュの面へ写す。
  対流の補間は limitedLinear 1（上流 ``div(rhoCpPhi,T) Gauss limitedLinear 1``）。
- k [W/(m K)]：流体のセルは気体の熱伝導率（修正 Eucken 式）、多孔質は k_s (1 − ε) + κ ε、固体（電解質・
  インターコネクト）は材料の値。面は調和平均（上流 ``laplacian(k,T) Gauss harmonic corrected``）。
- Q [W/m3]：触媒層の反応熱 j (sign(n) η − T ΔS/(|n| F))（``ElectrodeReaction.heat``）と、電子・イオンの各領域の
  Joule 熱 i·i/σ（i は面の電流から再構成したセルの電流密度）。∂Q/∂T は反応熱の分だけ（上流と同じ線形化）。
  ``reaction_entropy="partial"``（既定）は ΔS に部分モルエントロピー（−R ln x_i を含む）を使い、Nernst の式と整合させて
  総発熱を I (−ΔH/(2F) − V) にする。``"upstream"`` は上流と同じ純物質のエントロピー（総発熱が活量の項の分だけ過大）。
- ``joule_heat="faces"`` は直交格子で面電流と各セルの抵抗から Joule 熱を求める（水素ポンプの既定）。
  ``"upstream"`` は上流と同じく、セルに再構成した電流密度の二乗を使う（他の例題の既定）。
- 境界：燃料・空気の入口は固定値、ほかは断熱（勾配 0）。入口の面の熱伝導率は 0（上流の主メッシュの k は入口で固定値
  1e-15）で、入口からは流れが持ち込む熱 ρc_pφ T_in だけが入る（熱伝導の大きい水素の燃料では、入口を固定温度の壁として
  扱うと発熱の半分ほどが入口から抜ける）。擬似定常（上流の例題の ``ddt steadyState``）。
  上流の緩和係数 1 と同じく、解く前に対角優位にする（``relax_diagonal_dominance``）。
- ``secant=True``：上流 ``thermalSecant``（run/SOEC）。セルごとに前のステップとの差分 −ΔQ/ΔT（≥ 0）を
  陰的な係数として足して、発熱の温度依存による振動を抑える（収束すれば解は変わらない）。

解いた温度は流体の領域のセルへ写す。流体の入口の面の温度は ``fluid_inlet_temperature``：``"main"``（既定）は主メッシュの
入口と同じ値、``"upstream"`` は上流 run/SOFC と同じく流体の初期温度（973.15 K）のまま（上流は主メッシュの入口
873.15 K と流体の入口 973.15 K が食い違い、入口の質量流量は 973.15 K の密度で決まる）。
"""

from __future__ import annotations

import warnings

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field

from .flow import limited_linear_weights, relax_diagonal_dominance
from .potential import _harmonic_face_values
from .regions import laplacian_scheme

__all__ = ["ThermalModel", "reconstruct", "relax_diagonal_dominance"]


def reconstruct(mesh, flux: torch.Tensor) -> torch.Tensor:
    """面の流束 [A] からセルのベクトル（OpenFOAM ``fvc::reconstruct``）：
    (Σ_f Ŝ_f S_fᵀ)⁻¹ Σ_f Ŝ_f flux_f（empty の面は除く。2 次元では empty の向きに単位を足して逆行列を作る）。"""
    keep = torch.ones(mesh.n_faces, dtype=torch.bool, device=mesh.device)
    for p in mesh.patches:
        if p.is_empty and p.size:
            keep[p.slice] = False
    S = mesh.Sf
    Shat = S / mesh.magSf[:, None]
    T = torch.einsum("fi,fj->fij", Shat, S) * keep[:, None, None]
    b = Shat * (flux * keep)[:, None]
    C = mesh.n_cells
    A = torch.zeros(C, 3, 3, dtype=S.dtype, device=S.device)
    v = torch.zeros(C, 3, dtype=S.dtype, device=S.device)
    A.index_add_(0, mesh.owner, T)
    v.index_add_(0, mesh.owner, b)
    ni = mesh.n_internal_faces
    A.index_add_(0, mesh.neighbour, T[:ni])
    v.index_add_(0, mesh.neighbour, b[:ni])
    for d in getattr(mesh, "empty_directions", ()):
        A[:, d, d] = A[:, d, d] + 1.0
    return torch.linalg.solve(A, v.unsqueeze(-1)).squeeze(-1)


def _face_joule(er):
    """直交格子で各面の電流 [A] の二乗に、セル中心から面までの抵抗 [Ω] を掛けて加算する。
    σ の調和補間と同じ直列抵抗を使う。電流が触媒層内で急変しても電気仕事と整合する。
    """
    m = er.mesh
    power = er.last_flux.square() / m.magSf
    own = ((m.Cf - m.C[m.owner]) * m.nf).sum(-1)
    n = m.n_internal_faces
    nei = ((m.C[m.neighbour] - m.Cf[:n]) * m.nf[:n]).sum(-1)
    q = torch.zeros_like(er.sigma)
    q.index_add_(0, m.owner, power * own)
    q.index_add_(0, m.neighbour, power[:n] * nei)
    return q / (er.sigma * m.V)


class ThermalModel:
    """主メッシュの温度。``FuelCellSolver(thermal=True)`` が作る。"""

    def __init__(self, solver, *, fluid_inlet_temperature: str = "main", reaction_entropy: str = "partial",
                 secant: bool | None = None, secant_min_dT: float = 0.1, T_solver: dict | None = None,
                 nonorth_correction: str = "auto", joule_heat: str = "upstream"):
        if fluid_inlet_temperature not in ("main", "upstream"):
            raise ValueError("fluid_inlet_temperature must be 'main' or 'upstream'")
        if reaction_entropy not in ("partial", "upstream"):
            raise ValueError("reaction_entropy must be 'partial' or 'upstream'")
        if joule_heat not in ("upstream", "faces"):
            raise ValueError("joule_heat must be 'upstream' or 'faces'")
        self.joule_heat = joule_heat
        self.reaction_entropy = reaction_entropy
        self.solver = solver
        self._sn = laplacian_scheme(solver.cell.mesh, nonorth_correction)
        cell = solver.cell
        props = cell.properties
        th = props.thermal
        if not th:
            raise ValueError("cell properties have no thermal data (CellProperties.thermal)")
        mesh = cell.mesh
        self.mesh = mesh
        dev, dt = mesh.device, mesh.dtype
        self.secant = bool(th.get("secant", False) if secant is None else secant)
        self.secant_min_dT = float(secant_min_dT)
        self.T_solver = T_solver or {"solver": "bicgstab", "tolerance": 1e-12, "maxIter": 2000}
        self._krylov = None
        self._policy = None

        # 入口の温度（主メッシュの固定値）と流体の入口の面の温度
        self.inlet_T = {name: float(th["inlet_temperature"].get(name, solver.T0)) for name in solver.fluids}
        bcs = {fl.inlet_patch: {"type": "fixedValue", "value": self.inlet_T[name]}
               for name, fl in solver.fluids.items()}
        # 温度を固定する壁（上流 run/HTPEM* の interconnect0・1）。主メッシュに無いパッチ（2 次元など）は無視する
        names = {pt.name for pt in mesh.patches}
        for patch, Tw in th.get("fixed_temperature", {}).items():
            if patch in names:
                bcs[patch] = {"type": "fixedValue", "value": float(Tw)}
        self.T = make_field("T", mesh, solver.T0, bcs)
        self.relax = bool(th.get("relax", True))
        inlets = [mesh.patch(fl.inlet_patch) for fl in solver.fluids.values()]
        self._inlet_faces = torch.cat([torch.arange(p.start, p.start + p.size, device=dev) for p in inlets])
        fluid_T = th.get("fluid_temperature", {})
        self.fluid_inlet_T = {name: (self.inlet_T[name] if fluid_inlet_temperature == "main"
                                     else float(fluid_T.get(name, solver.T0))) for name in solver.fluids}

        # 固体のセルの熱伝導率と、流体のセルの多孔質の係数
        C = mesh.n_cells
        self.k_solid = torch.full((C,), float("nan"), dtype=dt, device=dev)
        for zone, v in th.get("solid", {}).items():
            if zone in mesh.cell_zones:
                self.k_solid[mesh.cell_zones[zone]] = float(v["k"])
        self._porous = {}
        covered = ~torch.isnan(self.k_solid)
        for name, fl in solver.fluids.items():
            sub = fl.region.sub
            eps = torch.zeros(fl.mesh.n_cells, dtype=dt, device=dev)
            ks = torch.zeros(fl.mesh.n_cells, dtype=dt, device=dev)
            for zone, v in th.get("porous", {}).get(name, {}).items():
                cells = fl.mesh.cell_zones[zone]
                eps[cells] = float(props.porous[name][zone]["porosity"])
                ks[cells] = float(v["k"])
            solid_frac = torch.where(ks > 0, 1.0 - eps, torch.zeros_like(eps))
            self._porous[name] = (solid_frac, ks)
            covered[sub.cell_map] = True
        if not bool(covered.all()):
            raise ValueError("thermal: some cells are neither fluid nor solid with conductivity")
        self.Q = torch.zeros(C, dtype=dt, device=dev)
        self.dQdT = torch.zeros(C, dtype=dt, device=dev)
        self.k = self.k_solid.clone()
        self.rhoCpPhi = torch.zeros(mesh.n_faces, dtype=dt, device=dev)
        self.initial_convection = None
        self._T_sec = self._q_sec = None
        self._c_sec = torch.zeros(C, dtype=dt, device=dev)
        self.last = {}
        self.map_to_fluids()

    # ------------------------------------------------------------------ 写像
    def map_to_fluids(self):
        """主メッシュの温度を流体の領域へ。入口は指定温度、二相の逆流面以外は勾配 0。"""
        T = self.T.internal
        for name, fl in self.solver.fluids.items():
            sub = fl.region.sub
            m = fl.mesh
            if getattr(fl, "continuous_water", False):
                # C++ は次のステップの先頭で写す。書き出し時点の液温を比較用に残す。
                fl.solved_liquid_T = fl.liquid_T
                fl.water_temperature.internal = T[sub.cell_map].clone()
                fl.water_temperature.correct_boundary_conditions()
                continue
            fl.T = T[sub.cell_map].clone()
            ni = m.n_internal_faces
            Tb = fl.T[m.owner[ni:]].clone()
            pin = m.patch(fl.inlet_patch)
            Tb[pin.start - ni: pin.start - ni + pin.size] = self.fluid_inlet_T[name]
            if hasattr(fl, "outlet_backflow_T"):
                # 主メッシュの T は出口で勾配 0 だが、空気域に写す T.air は phi.air の向きで切り替える。
                out = m.patch(fl.outlet_patch)
                sl = slice(out.start - ni, out.start - ni + out.size)
                Tb[sl] = torch.where(fl.gas_flux[out.slice] < 0, fl.outlet_backflow_T, Tb[sl])
            fl.T_b = Tb

    def map_to_cell(self):
        """各領域から主メッシュへ：熱伝導率、ρc_pφ、発熱 Q と ∂Q/∂T（上流 ``mapToCell``）。"""
        s = self.solver
        self.Q.zero_()
        self.dQdT.zero_()
        self.rhoCpPhi.zero_()
        k = self.k_solid.clone()
        for name, fl in s.fluids.items():
            sub = fl.region.sub
            m = fl.mesh
            ni = m.n_internal_faces
            if getattr(fl, "continuous_water", False):
                solid_frac, ks = self._porous[name]
                k[sub.cell_map] = ks * solid_frac + fl.liquid_conductivity * (1 - fl.alpha) * (1 - solid_frac)
                sign = torch.where(sub.flipped, -1.0, 1.0).to(k.dtype)
                self.rhoCpPhi.index_add_(0, sub.face_map, sign * fl.liquid_cp * fl.liquid_mass_flux)
                continue
            Yb = torch.where(fl.Y_b.sum(-1, keepdim=True) > 0, fl.Y_b, fl.Y[m.owner[ni:]])
            if fl.wgs_heat is not None:
                # 上流の Qdot は化学反応熱も含む。dQdotdT は電極反応だけ。
                self.Q.index_add_(0, sub.cell_map[fl.wgs_cells], fl.wgs_heat)
            kappa = fl.gas.conductivity(fl.T, fl.Y)
            if getattr(s, "membrane", None) is not None and name == "air":
                kappa = kappa * fl.alpha
            solid_frac, ks = self._porous[name]
            k[sub.cell_map] = ks * solid_frac + kappa * (1.0 - solid_frac)
            cp = fl.gas.cp_mass(fl.T, fl.Y)
            cp_b = fl.gas.cp_mass(fl.T_b, Yb)
            cp_f = fvc.interpolate_cells(m, cp, cp_b)
            sign = torch.where(sub.flipped, -1.0, 1.0).to(cp_f.dtype)
            self.rhoCpPhi.index_add_(0, sub.face_map, sign * cp_f * fl.phi)
        surface = getattr(s, "surface", None)  # 熱交換器（CHT）のソルバーには面反応が無い
        if surface is not None:
            # 気相の境界から電解質の内部へは対流させない（上流 fluid::mapToCell）。
            self.rhoCpPhi[surface.main_faces] = 0.0
            self.Q.copy_(surface.heat_source)
        for rname, rx in s.reactions.items():
            if rx.j is None:
                continue
            cells, _, _ = s._links[rname]
            fl = s.fluids[rx.fluid]
            Y = fl.Y[cells] if self.reaction_entropy == "partial" else None
            q, dq = rx.heat(fl.gas, fl.p_thermo[cells], fl.T[cells], Y)
            main = fl.region.sub.cell_map[cells]
            self.Q.index_add_(0, main, q)
            self.dQdT.index_add_(0, main, dq)
        for er in s.electric.values():
            if er.last_flux is None:
                continue
            if self.joule_heat == "faces":
                self.Q.index_add_(0, er.region.sub.cell_map, _face_joule(er))
                continue
            i = reconstruct(er.mesh, er.last_flux)
            self.Q.index_add_(0, er.region.sub.cell_map, (i * i).sum(-1) / er.sigma)
        if getattr(s, "membrane", None) is not None:
            s.fluids["air"].map_heat(self)
        self.k = k

    # ------------------------------------------------------------------ 解く
    def _convection(self, phi, T):
        """比熱を掛けた流束による対流と、その発散の補正。"""
        mesh = self.mesh
        if self.initial_convection is not None:
            convection = self.initial_convection.div(phi, T)
            self.initial_convection = None
        else:
            gT = fvc.grad(T, None).internal
            w = limited_linear_weights(mesh, phi, T.internal, gT, 1.0)
            convection = fvm.div(phi, T, w)
        return convection + fvm.SuSp(-fvc.div_flux(mesh, phi), T)

    def solve(self) -> dict:
        """発熱などを主メッシュへ写して温度を 1 回解き、流体の領域へ写す。"""
        self.map_to_cell()
        mesh = self.mesh
        T = self.T
        T_old = T.internal.clone()
        phi = self.rhoCpPhi
        convection = self._convection(phi, T)
        k_f = _harmonic_face_values(mesh, self.k)
        k_f[self._inlet_faces] = 0.0  # 上流 0.orig/k：入口は固定値 1e-15（入口からは熱伝導させない）
        eq = (convection - fvm.laplacian(k_f, T, self._sn)
              + fvm.SuSp(-self.dQdT, T)) == self.Q - self.dQdT * T_old
        if self.secant:
            coeff = self._secant_coefficient(T_old)
            eq = eq + fvm.Sp(coeff, T)
            eq.source = eq.source + coeff * mesh.V * T_old
        if self.relax:
            relax_diagonal_dominance(eq)
        perf = self._solve(eq)
        T.correct_boundary_conditions()
        self.map_to_fluids()
        Ti = T.internal
        self.last = {"T_min": float(Ti.min()), "T_mean": float(Ti.mean()), "T_max": float(Ti.max()),
                     "T_residual": perf.initial_residual}
        return self.last

    def _secant_coefficient(self, T_old):
        """温度を解く直前の Q と T を記録し、既存の陰的な項を除いた係数 [W/(m³ K)] を返す。"""
        q = self.Q
        if self._T_sec is not None:
            dT = T_old - self._T_sec
            ok = dT.abs() > self.secant_min_dT
            c = torch.clamp(-(q - self._q_sec) / torch.where(ok, dT, torch.ones_like(dT)), min=0.0)
            self._c_sec = torch.where(ok, c, self._c_sec)
        self._T_sec, self._q_sec = T_old.clone(), q.clone()
        return torch.clamp(self._c_sec - torch.clamp(-self.dQdT, min=0.0), min=0.0)

    def _solve(self, eq):
        from pyopenfoam.linesolve import LduBiCGStab, RefactorPolicy, solve_reusing

        if str(self.T_solver.get("solver")) != "bicgstab":
            return eq.solve(self.T_solver, correct_boundary=False)[0]
        if self._krylov is None:
            self._krylov = LduBiCGStab(eq.addressing, self.mesh.C,
                                       preconditioner=str(self.T_solver.get("preconditioner", "auto")))
            self._policy = RefactorPolicy()
        if self._krylov.preconditioner != "separable" and "preconditioner" not in self.T_solver:
            return eq.solve({"solver": "direct"}, correct_boundary=False)[0]
        d = eq._add_to_internal(eq.diag, eq.internal_coeffs, None)
        b = eq._add_to_internal(eq.source, eq.boundary_coeffs, None)
        # 前処理（断面の固有値分解）は係数の変化が小さいあいだ使い回す（``RefactorPolicy``）。20 万セルの格子では
        # 真の残差の丸めの下限が 1e-10 程度になるので、許容差の 1000 倍まで受け入れる（上流の T の許容差は 1e-10）
        tol = float(self.T_solver.get("tolerance", 1e-12))
        x, perf, ok = solve_reusing(self._krylov, self._policy, (d, eq.lower, eq.upper), b, self.T.internal, tol=tol,
                                    max_iter=int(self.T_solver.get("maxIter", 2000)),
                                    accept=float(self.T_solver.get("accept", 1000.0)))
        if not ok:
            warnings.warn(f"temperature BiCGStab did not converge ({perf}); using the direct solver", stacklevel=2)
            return eq.solve({"solver": "direct"}, correct_boundary=False)[0]
        self.T.internal = x
        return perf
