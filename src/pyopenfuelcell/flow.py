"""流体の領域（燃料・空気）の流れと化学種：openFuelCell2 ``singlePhaseSystem`` と同じ式と手順。

openFuelCell2 の SOFC 例題は ``ddt steadyState``（擬似定常）なので、1 回の解法は次の SIMPLEC になる。
1. 運動量の式を組み立てる（解かない。``momentumPredictor no``）：
   div(φ, U) − SuSp(div φ, U) − ∇·(μ∇U) − ∇·(μ dev2(∇Uᵀ)) + Darcy = 0。
   Darcy の抵抗（上流 ``DarcyForchheimer``、等方、Forchheimer 項 0）は、対角に 3 μ d V、陽的な湧き出しに
   2 μ d V U を入れる（収束すれば μ d U）。速度は見かけ速度で、時間項・対流項に空隙率は掛からない。
   式を緩和係数 0.7 で緩和する。
2. 圧力補正を 3 回（``consistent`` の SIMPLEC、pcEqn.H）：
   φ_HbyA = (ρ)_f HbyA_f·S + (ρ (rAtU − rAU))_f ∂p/∂n |S|、
   div(φ_HbyA) − ∇·((ρ rAtU)_f ∇p) = ṁ（電極反応で増える気相の質量 [kg/(m3 s)]）、
   φ = φ_HbyA + 圧力の式の流束、p = max(p, p_min)、U = HbyA − rAtU ∇p、ρ = ψ p。
3. 化学種（残り（inert）以外、燃料は H2、空気は O2）：
   div(φ, Y) − ∇·((ρ)_f (D)_f ∇Y) + div(J_DGM) = max(S, 0) + S⁻/(max(Y, 0) + SMALL) Y
   （消費は陰的、生成は陽的）。緩和係数は燃料 0.9999、空気 0.999。残りの化学種は 1 − ΣY で閉じる。
   拡散係数：流路は Fuller–Schettler–Giddings（FSG）の二成分系、多孔質は Dusty Gas Model の対角
   1/D_i = 1/D_K,i + Σ_j X_j/D_ij / Σ_j X_j（D は ε/τ を掛けた実効値）。多孔質の面には Dusty Gas Model の
   連立の流束と Fick の流束の差 J_DGM を陽的な補正として足す（上流 ``dustyGasTransport``、``formulation general``）。

物性は ``gas.GasMixture``（JANAF、完全気体、Sutherland）。対流の補間は U が GammaV 0.2、Y が limitedLinear 1
（上流の fvSchemes）。

入口の境界条件：上流は化学種を固定値にしているので、入口の面で Fick の拡散による流入が起こる（等温・定電位 0.7 V の
参照解で H2 の対流の供給 0.80 A 相当に対し拡散で 0.65 A 相当が入り、反応電流 1.18 A は供給の 148%）。
既定の ``inlet_species="totalFlux"`` は入口の面の化学種の流束を対流の供給 ṁ Y_in に固定する（Danckwerts 型。
拡散で余分に入らない。上流の不具合の修正）。``"fixedValue"`` が上流と同じ扱い（C++ 版との比較用）。
"""

from __future__ import annotations

import math
import warnings

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field
from pyopenfoam.linesolve import RefactorPolicy
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.schemes import limited_linear_limiter, upwind_weights

from .gas import GasMixture
from .regions import laplacian_scheme

__all__ = ["FSG_DIFFUSION_VOLUMES", "FSG_MOLECULAR_WEIGHTS", "FluidRegion"]

_SMALL = 1.0e-15
# Fuller–Schettler–Giddings の拡散体積と分子量 [g/mol]（上流 fsgDiffusionVolumes・fsgMolecularWeights の表）
FSG_DIFFUSION_VOLUMES = {"H2": 6.12, "H2O": 13.1, "O2": 16.3, "N2": 18.5, "CO": 18.0, "CO2": 26.7, "CH4": 25.14,
                         "Ar": 16.2, "He": 2.67}
FSG_MOLECULAR_WEIGHTS = {"H2": 2.01594, "H2O": 18.01534, "O2": 31.9988, "N2": 28.0134, "CO": 28.01055,
                         "CO2": 44.00995, "CH4": 16.043, "Ar": 39.948, "He": 4.0026}


def _vsum(x):
    return x.sum(-1)


def gamma_v_weights(mesh, phi, U_cells, gradU_cells, k: float) -> torch.Tensor:
    """OpenFOAM ``GammaV k`` の補間の重み（全面）。NVD の Gamma 制限を、ベクトルでは面の差の方向に射影して使う
    （``GammaLimiter<NVDVTVDV>``）。境界面の重みは 1。"""
    ni = mesh.n_internal_faces
    own, nei = mesh.own_int, mesh.neighbour
    f = phi[:ni]
    dU = U_cells[nei] - U_cells[own]
    gradf = (dU * dU).sum(-1)
    d = mesh.C[nei] - mesh.C[own]
    gP = torch.einsum("fi,fij->fj", d, gradU_cells[own])
    gN = torch.einsum("fi,fij->fj", d, gradU_cells[nei])
    gradcf = torch.where(f > 0, (dU * gP).sum(-1), (dU * gN).sum(-1))
    big = torch.abs(gradf) >= 1000.0 * torch.abs(gradcf)
    sgn = lambda x: torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    safe = torch.where(big, torch.ones_like(gradcf), gradcf)
    phict = torch.where(big, 1.0 - 0.5 * 1000.0 * sgn(gradcf) * sgn(gradf), 1.0 - 0.5 * gradf / safe)
    k_ = max(0.5 * k, 1.0e-15)
    lim = torch.clamp(phict / k_, 0.0, 1.0)
    w = torch.ones(mesh.n_faces, dtype=mesh.dtype, device=mesh.device)
    w_up = upwind_weights(mesh, phi)
    w[:ni] = lim * mesh.weights[:ni] + (1.0 - lim) * w_up[:ni]
    return w


def limited_linear_v_weights(mesh, phi, U_cells, gradU_cells, k: float) -> torch.Tensor:
    """OpenFOAM ``limitedLinearV k`` の補間の重み（全面）：``LimitedLinear<NVDVTVDV>``。r をベクトルの面の差の方向に
    射影して求め（``NVDVTVDV::r``）、制限関数 max(min(2r/k, 1), 0) を全成分に使う。境界面の重みは 1。"""
    ni = mesh.n_internal_faces
    own, nei = mesh.own_int, mesh.neighbour
    f = phi[:ni]
    dU = U_cells[nei] - U_cells[own]
    gradf = (dU * dU).sum(-1)
    d = mesh.C[nei] - mesh.C[own]
    gP = torch.einsum("fi,fij->fj", d, gradU_cells[own])
    gN = torch.einsum("fi,fij->fj", d, gradU_cells[nei])
    gradcf = torch.where(f > 0, (dU * gP).sum(-1), (dU * gN).sum(-1))
    big = torch.abs(gradcf) >= 1000.0 * torch.abs(gradf)
    sgn = lambda x: torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))  # OpenFOAM の sign(0) = +1
    safe = torch.where(big, torch.ones_like(gradf), gradf)
    r = torch.where(big, 2.0 * 1000.0 * sgn(gradcf) * sgn(gradf) - 1.0, 2.0 * (gradcf / safe) - 1.0)
    lim = torch.clamp((2.0 / max(k, 1.0e-15)) * r, 0.0, 1.0)
    w = torch.ones(mesh.n_faces, dtype=mesh.dtype, device=mesh.device)
    w_up = upwind_weights(mesh, phi)
    w[:ni] = lim * mesh.weights[:ni] + (1.0 - lim) * w_up[:ni]
    return w


def limited_linear_weights(mesh, phi, cells, grad_cells, k: float) -> torch.Tensor:
    ni = mesh.n_internal_faces
    lim = limited_linear_limiter(mesh, phi, cells, grad_cells, k, False)
    w = torch.ones(mesh.n_faces, dtype=mesh.dtype, device=mesh.device)
    w_up = upwind_weights(mesh, phi)
    w[:ni] = lim * mesh.weights[:ni] + (1.0 - lim) * w_up[:ni]
    return w


def _dev2_T(g: torch.Tensor) -> torch.Tensor:
    """dev2(Aᵀ) = Aᵀ − (2/3) tr(A) I（g は (N,3,3)）。"""
    gt = g.transpose(-1, -2)
    tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=g.dtype, device=g.device)
    return gt - (2.0 / 3.0) * tr[..., None, None] * eye


def relax_interior(eq: FvMatrix, alpha: float | None) -> None:
    """内部の係数だけで対角優位にして緩和する（pyopenfoam 0.1.0 より前の ``FvMatrix.relax``）。alpha が 1 以上なら何もしない。

    通常の計算の既定。境界の係数も含める ``relax_diagonal_dominance``（v2606 の fvMatrix::relax）では、
    SOFC の DGM と連成した O2 の収支が 2 周期で振動する。"""
    if alpha is None or alpha >= 1.0:
        return
    psi = eq.psi.internal
    D = eq.diag
    sum_off = torch.zeros_like(D)
    sum_off = sum_off.index_add(0, eq.mesh.own_int, torch.abs(eq.upper))
    sum_off = sum_off.index_add(0, eq.mesh.neighbour, torch.abs(eq.lower))
    D_new = torch.maximum(torch.abs(D), sum_off) / alpha
    if psi.dim() == 1:
        eq.source = eq.source + (D_new - D) * psi
    else:
        eq.source = eq.source + (D_new - D)[:, None] * psi
    eq.diag = D_new


def relax_diagonal_dominance(eq: FvMatrix, alpha: float = 1.0) -> None:
    """OpenFOAM v2606 fvMatrix::relax。境界の対角項も含めて対角優位にし、緩和する。

    物理境界では成分の絶対値の最大を足し、緩和後に最小成分を引く。実際の境界係数は
    A・H の評価や求解で加わる。係数 1 でも対角優位化は必要（特に主メッシュの T）。
    """
    if alpha <= 0:
        return
    mesh = eq.mesh
    D0 = eq.diag
    sum_off = torch.zeros_like(D0)
    sum_off = sum_off.index_add(0, mesh.own_int, eq.upper.abs()).index_add(0, mesh.neighbour, eq.lower.abs())
    ic_abs = torch.zeros_like(D0)
    ic = torch.zeros_like(D0)
    for patch, c in zip(mesh.patches, eq.internal_coeffs):
        if patch.is_empty or patch.size == 0:
            continue
        mag = c.abs() if c.ndim == 1 else c.abs().amax(dim=1)
        ic_abs = ic_abs.index_add(0, patch.face_cells, mag)
        ic = ic.index_add(0, patch.face_cells, c if c.ndim == 1 else c.amin(dim=1))
    eq.diag = torch.maximum((D0 + ic_abs).abs(), sum_off) / alpha - ic
    change = eq.diag - D0
    eq.source = eq.source + (change if eq.psi.ncmpt == 1 else change[:, None]) * eq.psi.internal


def _mole_input(gas: GasMixture, fractions: dict) -> torch.Tensor:
    """指定の無い成分は 0。モル分率の検査は規格化で入力ミスが隠れないよう変換前に行う。"""
    unknown = set(fractions) - set(gas.names)
    if unknown:
        raise ValueError(f"unknown species in mole_fractions: {unknown}")
    values = [float(fractions.get(s, 0.0)) for s in gas.names]
    if not all(0 <= x <= 1 for x in values) or abs(sum(values) - 1.0) > 1e-6:
        raise ValueError("mole_fractions must be nonnegative and sum to one")
    return gas.mass_fractions(gas.W.new_tensor(values))


def _reactant_flow(gas: GasMixture, inlet: dict, collector_current: float | None) -> tuple[int, float]:
    """利用率から化学種の番号と必要な対流の供給量 [kg/s] を求める。W は kg/mol。"""
    current = inlet.get("current", collector_current)
    if current is None or not math.isfinite(current):
        raise ValueError("utilization requires current_density or an explicit inlet current [A]")
    if "species" not in inlet or "electron_number" not in inlet:
        raise ValueError("utilization requires species and electron_number")
    u = float(inlet["utilization"])
    z = float(inlet["electron_number"])
    fraction = float(inlet.get("current_fraction", 1.0))
    if not (0 < u <= 1 and 0 < z < math.inf and 0 < fraction <= 1):
        raise ValueError("require 0 < utilization <= 1, electron_number > 0 and 0 < current_fraction <= 1")
    k = gas.index(inlet["species"])
    return k, abs(current) * fraction * float(gas.W[k]) / (gas.F * z * u)


class FluidRegion:
    """1 つの流体の領域（部分メッシュ）の状態と解法。

    - ``species``：化学種の名前の並び。最後を残り（inert）とし、それ以外を解く。
    - ``porous``：ゾーン → {porosity, darcy [1/m2], tortuosity, pore_diameter [m]}。
    - ``inlet``：入口の組成（mass_fractions または mole_fractions）と、面に垂直な速度 velocity [m/s] または
      利用率 utilization・反応物 species・電子数 electron_number。利用率には集電体の目標電流 collector_current
      または入口で指定した current [A]（こちらを優先）の絶対値を使う。current_fraction は分担率（既定 1）。
    - ``inlet_patch``・``outlet_patch``：パッチ名。``p_out``：出口の圧力 [Pa]。
    - ``relax_U_boundary``：運動量の式で境界の対角項も緩和する（SOEC の既定）。
    - ``relax_Y_boundary``：化学種の式も境界の対角項を含めて緩和する（v2606 の fvMatrix::relax）。
    - ``relax_Y``：化学種の式の緩和係数（数か、化学種 → 係数の辞書。辞書に無い化学種は 1 = 緩和しない）。
    - ``U_scheme``：運動量の対流の補間（``("GammaV", k)``・``("limitedLinearV", k)``・``("linear",)``・``("upwind",)``）。
    - ``gravity``：重力加速度 [m/s2]（3 成分）。与えると上流 pcEqn.H と同じく p_rgh = p − ρ g·x を解き、
      浮力を面の流束 φ_g = −(ρ rAU)_f (g·x_f) ∂ρ/∂n |S| として入れる。``self.p`` は p_rgh、熱力学の圧力は ``p_thermo``。
    - ``diffusion_pressure``：拡散係数に使う圧力（``"p"`` は熱力学の圧力、``"p_rgh"``。上流 diffusivityModel の pName）。
    - ``inlet_species="zeroGradient"``：入口を閉じた水素ポンプの fuel で化学種の勾配を 0 にする。
    - ``Y_backflow``：出口で逆流したときの質量分率（化学種 → 値。無ければ入口の値。上流 inletOutlet の inletValue）。
    - ``Y_outlet``：化学種の出口の境界条件（``"inletOutlet"`` か ``"zeroGradient"``）。
    - ``T_inlet``：入口の面の温度 [K]（無ければ ``T``）。等温の計算で入口の密度だけを変える（上流の流体の入力の温度が
      主メッシュと違う run/HTPEMFC の比較用）。熱の連成では ``ThermalModel`` の入口の温度が優先する。
    - ``upstream_soec``：上流 SOEC の比較用。``FuelCellSolver`` から与える。
    - ``frozen_outlet``：出口の逆流判定を初期の体積流束（流出またはゼロ）に固定する。上流 CHT の比較用。
    - ``gas``：組成から作る既定の GasMixture を置き換える物性モデル。単成分なら拡散・組成の式は解かない。
    - ``wgs_zones``：水性ガスシフトを計算するゾーン名の並び（既定は反応なし）。
    - ``upstream_co_h2``：上流 SOFC_CO_H2 の比較用。``FuelCellSolver`` から与える。
    """

    def __init__(self, name: str, region, species: list[str], porous: dict, inlet: dict, *, inlet_patch: str,
                 outlet_patch: str, p_out: float = 1.0e5, T: float = 973.15, U_init: float = 0.0,
                 relax_U: float = 0.7, relax_Y: float = 0.9999, n_correctors: int = 3, p_min: float = 1.0e4,
                 Y_init: dict | None = None, inlet_species: str = "totalFlux", U_scheme: tuple = ("GammaV", 0.2),
                 Y_scheme: tuple = ("limitedLinear", 1.0), dgm: bool = True,
                 p_solver: dict | None = None, Y_solver: dict | None = None,
                 relax_U_boundary: bool = False, gravity=None, diffusion_pressure: str = "p",
                 Y_backflow: dict | None = None, Y_outlet: str = "inletOutlet", T_inlet: float | None = None,
                 relax_Y_boundary: bool = False, upstream_soec=None, gas=None, frozen_outlet: bool = False,
                 nonorth_correction: str = "auto", upstream_surface: bool = False, wgs_zones: tuple = (),
                 upstream_co_h2=None, X_init: dict | None = None, collector_current: float | None = None,
                 upstream_hpump=None):
        mesh = region.mesh
        self._sn = laplacian_scheme(mesh, nonorth_correction)
        self.name = name
        self.region = region
        self.mesh = mesh
        dev, dt = mesh.device, mesh.dtype
        self.gas = GasMixture.from_names(species, device=dev, dtype=dt) if gas is None else gas
        self.species = list(species)
        self.wgs_cells = torch.cat([mesh.cell_zones[z] for z in wgs_zones]) if wgs_zones else None
        self.wgs_source = self.wgs_heat = None
        self.n = len(species)
        self.inert = self.n - 1
        self.relax_U = relax_U
        self.relax_Y = ({s: float(relax_Y.get(s, 1.0)) for s in species} if isinstance(relax_Y, dict)
                        else {s: float(relax_Y) for s in species})
        if Y_outlet not in ("inletOutlet", "zeroGradient"):
            raise ValueError("Y_outlet must be 'inletOutlet' or 'zeroGradient'")
        if diffusion_pressure not in ("p", "p_rgh"):
            raise ValueError("diffusion_pressure must be 'p' or 'p_rgh'")
        self.diffusion_pressure = diffusion_pressure
        self.relax_U_boundary = relax_U_boundary
        self.relax_Y_boundary = relax_Y_boundary
        self.n_correctors, self.p_min = n_correctors, p_min
        self.U_scheme, self.Y_scheme = U_scheme, Y_scheme
        # 圧力の式は対称（−∇·(ρ rAtU ∇p) と陽的な発散）。既定は変数分離の前処理付きの PCG
        # （``pyopenfoam.linesolve``、CPU・CUDA）。{"solver": "direct"} などの fvSolution 形式も使える
        self.p_solver = p_solver or {"solver": "pcg", "tolerance": 1e-12}
        self._p_pcg = None
        self._p_policy = RefactorPolicy()
        # 化学種の式：既定は対称部分の変数分離の前処理を付けた BiCGStab（``pyopenfoam.linesolve.LduBiCGStab``）。
        # pyopenfoam の PBiCGStab は Jacobi 前処理だけで、薄い層の拡散で 1000 回を超える
        self.Y_solver = Y_solver or {"solver": "bicgstab", "tolerance": 1e-11, "maxIter": 2000}
        self._Y_krylov = None
        self._Y_policy = RefactorPolicy()
        if inlet_species not in ("fixedValue", "totalFlux", "zeroGradient"):
            raise ValueError("inlet_species must be 'fixedValue', 'totalFlux' or 'zeroGradient'")
        self.inlet_species = inlet_species
        self.inlet_patch, self.outlet_patch = inlet_patch, outlet_patch

        # 入口の速度：面の内向きの法線の向き
        pin = mesh.patch(inlet_patch)
        n_in = -mesh.nf[pin.slice].mean(0)
        if ("velocity" in inlet) == ("utilization" in inlet):
            raise ValueError(f"{name}: specify either velocity or utilization")
        # 利用率の場合は密度が決まってから速度を設定する。初期の内部速度には方向だけが必要。
        speed = float(inlet.get("velocity", 0.0))
        u_in = speed * n_in / n_in.norm()
        self.u_in = u_in
        self._flow_direction = u_in / u_in.norm() if speed else n_in / n_in.norm()
        if ("mass_fractions" in inlet) == ("mole_fractions" in inlet):
            raise ValueError(f"{name}: specify either mass_fractions or mole_fractions")
        if "mole_fractions" in inlet:
            y_in = _mole_input(self.gas, inlet["mole_fractions"])
        else:
            y_in = torch.tensor([float(inlet["mass_fractions"].get(s, 0.0)) for s in species], dtype=dt, device=dev)
            if abs(float(y_in.sum()) - 1.0) > 1e-9:
                raise ValueError(f"{name}: inlet mass fractions must sum to one")
        if upstream_co_h2 is not None and name == "fuel":
            # decomposePar は 7 桁で書く（和 1.00000005）。内部だけ初期化時に正規化する。
            rounded = [float(f"{v:.7g}") for v in y_in.tolist()]
            if Y_init is None:
                Y_init = {sp: v / sum(rounded) for sp, v in zip(species, rounded)}
            y_in = y_in.new_tensor(rounded)
            y_in[-1] = 1.0 - y_in[:-1].sum()
        self.y_in = y_in
        if X_init is not None:
            if Y_init is not None:
                raise ValueError(f"{name}: specify either initial mass_fractions or mole_fractions")
            Y_init = dict(zip(species, _mole_input(self.gas, X_init).tolist()))

        zero_U = {"type": "fixedValue", "value": [0.0, 0.0, 0.0]}
        U0 = self._flow_direction * U_init if U_init else torch.zeros(3, dtype=dt, device=dev)
        self.U = make_field("U", mesh, U0, {
            inlet_patch: {"type": "fixedValue", "value": u_in.tolist()},
            outlet_patch: {"type": "inletOutlet", "inletValue": [0.0, 0.0, 0.0], "value": U0.tolist()},
        }, default=zero_U)
        self._upstream = (upstream_soec is not None or upstream_surface or upstream_co_h2 is not None
                          or upstream_hpump is not None)
        self.frozen_outlet = frozen_outlet
        self._initial_pressure = None
        self._diffusion_pressure = None
        if self._upstream:
            # v2606 の fundamentalConstants.C と etc/controlDict の NA, k, e。ほかのセルとは共有しない。
            self.gas.R = 6.022141793e23 * 1.38065e-23
            self.gas.F = 6.022141793e23 * 1.60218e-19
            # 0.orig/p は熱力学の圧力。p_rgh の出口固定値とは異なる。
            self._initial_pressure = 101325.0 if name == "fuel" else 1.0e5
            if name == "fuel":  # diffusivityModel は燃料だけ p_rgh を参照する
                self._diffusion_pressure = p_out
        p0 = self._initial_pressure if self._upstream else p_out
        self.p = make_field("p", mesh, p0, {outlet_patch: {"type": "fixedValue", "value": float(p_out)}})
        self.Ya = []
        for k in range(self.n - 1):
            yk = float(y_in[k])
            y0 = float(Y_init.get(species[k], 0.0)) if Y_init is not None else yk
            yb = float(Y_backflow.get(species[k], yk)) if Y_backflow is not None else yk
            out = ({"type": "inletOutlet", "inletValue": yb, "value": y0} if Y_outlet == "inletOutlet"
                   else {"type": "zeroGradient"})
            bc = ({"type": "zeroGradient"} if inlet_species == "zeroGradient"
                  else {"type": "fixedValue", "value": yk})
            self.Ya.append(make_field(species[k], mesh, y0, {inlet_patch: bc, outlet_patch: out}))
        self.T = torch.full((mesh.n_cells,), float(T), dtype=dt, device=dev)
        self.T_b = torch.full((mesh.n_faces - mesh.n_internal_faces,), float(T), dtype=dt, device=dev)
        if T_inlet is not None:
            ni = mesh.n_internal_faces
            self.T_b[pin.start - ni:pin.start - ni + pin.size] = float(T_inlet)

        # 多孔質の係数（セル）
        C = mesh.n_cells
        self.darcy = torch.zeros(C, dtype=dt, device=dev)
        self.eps_tau = torch.zeros(C, dtype=dt, device=dev)
        self.d_pore = torch.zeros(C, dtype=dt, device=dev)
        self.dgm_mask = torch.zeros(C, dtype=dt, device=dev)
        self.fsg_mask = torch.zeros(C, dtype=dt, device=dev)
        for zone, pz in porous.items():
            if zone not in mesh.cell_zones:
                raise KeyError(f"{name}: porous zone {zone!r} not in region; zones: {sorted(mesh.cell_zones)}")
            cells = mesh.cell_zones[zone]
            self.darcy[cells] = float(pz.get("darcy", 0.0))
            model = pz.get("diffusion", "dustyGas")
            if model not in ("dustyGas", "porousFSG"):
                raise ValueError(f"{name}/{zone}: diffusion must be 'dustyGas' or 'porousFSG'")
            if "pore_diameter" in pz:
                self.eps_tau[cells] = float(pz["porosity"]) / float(pz["tortuosity"])
                self.d_pore[cells] = float(pz["pore_diameter"])
                if model == "porousFSG":
                    self.fsg_mask[cells] = 1.0
                elif dgm:
                    self.dgm_mask[cells] = 1.0
        self.dgm_active = bool(self.dgm_mask.any())
        self.fsg_active = bool(self.fsg_mask.any())
        if self.n > 1:
            v = torch.tensor([FSG_DIFFUSION_VOLUMES[s] for s in species], dtype=dt, device=dev)
            self.fsg_cbrt = v ** (1.0 / 3.0)
            self.fsg_W = torch.tensor([FSG_MOLECULAR_WEIGHTS[s] for s in species], dtype=dt, device=dev)  # g/mol

        self._initial_convection = None
        if upstream_co_h2 is not None or upstream_hpump is not None:
            from ._soec import InitialConvection

            if name == "fuel":
                for k, y in enumerate(self.Ya):
                    y.patch_field(outlet_patch).value.fill_(float(y_in[k]))
            case = upstream_co_h2 if upstream_hpump is None else upstream_hpump
            self._initial_convection = [InitialConvection(case, y, name) for y in self.Ya]
        elif upstream_soec is not None:
            from ._soec import InitialConvection

            if name == "fuel":
                # inletOutlet の面値は初回の YiEqn まで入力のまま。内部だけが 1/11。
                outlet = self.Ya[0].patch_field(outlet_patch)
                outlet.value.fill_(0.1)
                outlet.inlet_value.fill_(1.0)
            self._initial_convection = InitialConvection(upstream_soec, self.Ya[0], name)
        # 重力：gh = g·C（セル）、ghf = g·C_f（全面）。上流 gh.H（hRef = 0）
        self.g = None
        if gravity is not None and any(float(c) != 0.0 for c in gravity):
            if self._upstream and upstream_hpump is None:
                raise ValueError("gravity is not supported with upstream_soec")
            self.g = torch.tensor([float(c) for c in gravity], dtype=dt, device=dev)
            self.gh = mesh.C @ self.g
            self.ghf = mesh.Cf @ self.g
        self._p_abs = self._p_abs_b = None
        self._close()
        self._update_rho()
        self._feed = None
        if "utilization" in inlet:
            self._feed = _reactant_flow(self.gas, inlet, collector_current)
            if not 0 < float(y_in[self._feed[0]]) <= 1:
                raise ValueError(f"{name}: utilization inlet requires a positive reactant fraction")
            self._update_feed_velocity()
        if self.g is not None:
            # 上流 createFields：p_rgh = p − ρ gh（p は一様な初期値。出口の固定値は代入では変わらない）
            self._p_abs = self.p.internal.clone()
            self._p_abs_b = self.p.boundary_face_values().clone()
            self.p.internal = self._p_abs - self.rho * self.gh
            self.p.correct_boundary_conditions()
        if self._upstream:
            # MovingPhaseModel の alphaRhoPhi は最初の pcEqn までゼロ。
            self.phi = torch.zeros(mesh.n_faces, dtype=dt, device=dev)
        else:
            rho_f = fvc.interpolate_cells(mesh, self.rho, self.rho_b)
            self.phi = rho_f * fvc.flux(self.U)
        self._zero_empty(self.phi)
        self._update_inlet_outlet()
        self.contErr = fvc.div_flux(mesh, self.phi)
        self.D = None
        self.surface_patch = None
        self.dgm_correction = None
        self.last = {}

    # ------------------------------------------------------------------ 状態
    def _update_feed_velocity(self):
        """単相の utilizationInletVelocity。入口全体で Σ ρ Y |S| を積分し、各面の内向き法線に同じ速さを与える。"""
        k, required = self._feed
        m = self.mesh
        pin = m.patch(self.inlet_patch)
        start = pin.start - m.n_internal_faces
        b = slice(start, start + pin.size)
        capacity = (self.rho_b[b] * self.Y_b[b, k] * m.magSf[pin.slice]).sum()
        velocity = -m.nf[pin.slice] * (required / capacity)
        self.U.patch_field(self.inlet_patch).value = velocity
        self.u_in = velocity.mean(0)

    def _zero_empty(self, f):
        for p in self.mesh.patches:
            if p.is_empty and p.size:
                f[p.slice] = 0.0

    def _close(self):
        """残りの化学種 = max(1 − ΣY_active, 0)、合計で割って正規化（上流 correctThermo）。セルと境界面。"""
        if self.n == 1:
            self.Y = torch.ones_like(self.T[:, None])
            self.Y_b = torch.ones_like(self.T_b[:, None])
            return
        Ya = torch.stack([y.internal for y in self.Ya], -1)
        Yi = torch.clamp(1.0 - Ya.sum(-1), min=0.0)
        Y = torch.cat([Ya, Yi[:, None]], -1)
        Y = Y / Y.sum(-1, keepdim=True)
        for k, y in enumerate(self.Ya):
            y.internal = Y[:, k].clone()
        self.Y = Y
        Yb = torch.stack([y.boundary_face_values() for y in self.Ya], -1)
        Yb = torch.cat([Yb, torch.clamp(1.0 - Yb.sum(-1), min=0.0)[:, None]], -1)
        s = Yb.sum(-1, keepdim=True)
        self.Y_b = torch.where(s > 0, Yb / torch.where(s > 0, s, torch.ones_like(s)), Yb)

    @property
    def p_thermo(self) -> torch.Tensor:
        """熱力学の圧力 [Pa]（セル）。重力が無ければ ``self.p`` と同じ。"""
        return self.p.internal if self._p_abs is None else self._p_abs

    def _update_rho(self):
        g = self.gas
        self.rho = g.density(self.p_thermo, self.T, self.Y)
        pb = self.p.boundary_face_values() if self._p_abs_b is None else self._p_abs_b
        if self._initial_pressure is not None:
            pb.fill_(self._initial_pressure)
        Yb = torch.where(self.Y_b.sum(-1, keepdim=True) > 0, self.Y_b, self.Y[self.mesh.owner[self.mesh.n_internal_faces:]])
        self.rho_b = g.density(torch.clamp(pb, min=1.0), self.T_b, Yb)

    def _update_inlet_outlet(self):
        if self._upstream or self.frozen_outlet:
            # 上流の inletOutlet は初期 U から作った体積流束 phi（両出口で非負）を参照する。
            # 更新されるのは別の alphaRhoPhi。逆流しても出口の勾配はゼロのまま。
            self.U.correct_boundary_conditions()
            return
        for fld in [self.U, *self.Ya]:
            for pf in fld.boundary:
                if hasattr(pf, "update_flux"):
                    pf.update_flux(self.phi[pf.patch.slice])
            fld.correct_boundary_conditions()

    @property
    def X(self) -> torch.Tensor:
        return self.gas.mole_fractions(self.Y)

    # ------------------------------------------------------------------ 拡散係数
    def _fsg_inverse(self, T, p):
        """1/D_ij（FSG、ε/τ を掛けない）(N, n, n)、対角は 0。"""
        Wg = self.fsg_W
        v = self.fsg_cbrt
        num = 1.0e-7 * T[:, None, None] ** 1.75 * torch.sqrt(1.0 / Wg[:, None] + 1.0 / Wg[None, :])[None]
        inv = (p[:, None, None] / 101325.0) * (v[:, None] + v[None, :])[None] ** 2 / num
        eye = torch.eye(self.n, dtype=inv.dtype, device=inv.device).bool()
        return torch.where(eye[None], torch.zeros_like(inv), inv)

    def _wall_inverse(self, T, eps_tau, d_pore):
        """1/D_K,i（Knudsen、ε/τ を含む）(N, n)。W は熱力学の分子量 [kg/mol]（上流の DGM の流束と同じ）。"""
        W = self.gas.W
        return 3.0 / (eps_tau[:, None] * d_pore[:, None] * torch.sqrt(8.0 * self.gas.R * T[:, None] / (math.pi * W[None])))

    def update_diffusivity(self):
        """セルの拡散係数 D_i [m2/s]。流路は FSG の混合則、多孔質（DGM）は DGM の対角。"""
        if self.n == 1:
            return
        X = torch.clamp(self.X, min=0.0)
        X = X / X.sum(-1, keepdim=True)
        p = self.p.internal if self.diffusion_pressure == "p_rgh" else self.p_thermo
        if self._diffusion_pressure is not None:
            p = torch.full_like(p, self._diffusion_pressure)
        inv = self._fsg_inverse(self.T, p)  # (C,n,n)
        # 混合則 D_i = (1 − X_i)/Σ_{l≠i} X_l/D_il（二成分では D_AB）
        s = torch.einsum("cij,cj->ci", inv, X)
        D = (1.0 - X) / torch.where(s > 0, s, torch.ones_like(s))
        if self.n == 2:
            D = 1.0 / inv[:, 0, 1][:, None].expand(-1, 2)
        if self.dgm_active:
            cells = torch.nonzero(self.dgm_mask > 0).squeeze(-1)
            et = self.eps_tau[cells]
            # 上流 dustyGas の対角：X はセルの値、分子量は FSG の表
            Wfsg = self.fsg_W * 1e-3
            wall = 3.0 / (et[:, None] * self.d_pore[cells][:, None]
                          * torch.sqrt(8.0 * self.gas.R * self.T[cells][:, None] / (math.pi * Wfsg[None])))
            inv_eff = inv[cells] / et[:, None, None]
            Xc = X[cells]
            num = torch.einsum("cij,cj->ci", inv_eff, Xc)
            foreign = Xc.sum(-1, keepdim=True) - Xc
            D_dgm = 1.0 / (wall + torch.where(foreign > 0, num / torch.where(foreign > 0, foreign,
                                                                                  torch.ones_like(foreign)), 0.0))
            D = D.clone()
            D[cells] = D_dgm
        if self.fsg_active:
            # 上流 porousFSG：D_il,eff = (ε/τ) / (1/D_il + 1/D_K,i)、D_K,i = 48.5 d sqrt(T/W_i)（W は g/mol）、
            # D_i = (1 − X_i) / Σ_{l≠i} X_l/D_il,eff（上流 diffusivityModelList の混合則）
            cells = torch.nonzero(self.fsg_mask > 0).squeeze(-1)
            et = self.eps_tau[cells]
            DK = 48.5 * self.d_pore[cells][:, None] * torch.sqrt(self.T[cells][:, None] / self.fsg_W[None])
            inv_eff = (inv[cells] + 1.0 / DK[:, :, None]) / et[:, None, None]
            eye = torch.eye(self.n, dtype=inv.dtype, device=inv.device).bool()
            inv_eff = torch.where(eye[None], torch.zeros_like(inv_eff), inv_eff)
            Xc = X[cells]
            ssum = torch.einsum("cij,cj->ci", inv_eff, Xc)
            D = D.clone()
            D[cells] = torch.where(ssum > 0, (1.0 - Xc) / torch.where(ssum > 0, ssum, torch.ones_like(ssum)), D[cells])
        self.D = D

    def _dgm_mass_flux(self, xf, gx, Tf, pf, gp, et, dp):
        """面の組成・温度・圧力と法線勾配から質量平均速度基準の DGM 流束 [kg/(m² s)] を求める。"""
        inv = self._fsg_inverse(Tf, pf) / et[:, None, None]  # 1/D_ij,eff
        wall = self._wall_inverse(Tf, et, dp)
        H = -xf[:, :, None] * inv  # H_ij = −X_i/D_ij
        diag = wall + torch.einsum("fij,fj->fi", inv, xf)
        H = H.clone()
        idx = torch.arange(self.n, device=self.mesh.device)
        H[:, idx, idx] = diag
        rhs = -(pf[:, None] * gx + xf * gp[:, None]) / (self.gas.R * Tf[:, None])
        N = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)  # mol/(m2 s)
        W = self.gas.W
        massflux = W * N
        meanW = (xf * W).sum(-1, keepdim=True)
        return massflux - xf * W / meanW * massflux.sum(-1, keepdim=True)

    def _dgm_face_correction(self):
        """多孔質の内部面の、Dusty Gas Model の質量流束と Fick の流束の差 [kg/s]（化学種ごと (F, n)）。"""
        m = self.mesh
        ni = m.n_internal_faces
        own, nei = m.own_int, m.neighbour
        w = m.weights[:ni]
        lin = lambda a: w * a[own] + (1.0 - w) * a[nei]
        wf = lin(self.dgm_mask)
        faces = torch.nonzero(wf > _SMALL).squeeze(-1)
        corr = torch.zeros(m.n_faces, self.n, dtype=m.dtype, device=m.device)
        if len(faces) == 0:
            return corr
        X = self.X
        o, n_ = own[faces], nei[faces]
        wF = w[faces][:, None]
        xf = torch.clamp(wF * X[o] + (1.0 - wF) * X[n_], min=0.0)
        xf = xf / xf.sum(-1, keepdim=True)
        dc = m.delta_coeffs[faces][:, None]
        gx = dc * (X[n_] - X[o])
        gx = gx - xf * gx.sum(-1, keepdim=True)
        w1 = w[faces]
        Tf = w1 * self.T[o] + (1.0 - w1) * self.T[n_]
        pc = self.p_thermo
        pf = w1 * pc[o] + (1.0 - w1) * pc[n_]
        gp = m.delta_coeffs[faces] * (pc[n_] - pc[o])
        wgt = wf[faces]
        et = (w1 * self.eps_tau[o] + (1.0 - w1) * self.eps_tau[n_]) / wgt
        dp = (w1 * self.d_pore[o] + (1.0 - w1) * self.d_pore[n_]) / wgt
        mass = self._dgm_mass_flux(xf, gx, Tf, pf, gp, et, dp)
        # Fick の流束（化学種の式の拡散項と同じ形）。残りは −Σ（閉じた形）
        rho_f = lin(self.rho)[faces]
        base = torch.zeros(len(faces), self.n, dtype=m.dtype, device=m.device)
        for k in range(self.n - 1):
            Df = w1 * self.D[o, k] + (1.0 - w1) * self.D[n_, k]
            base[:, k] = -rho_f * Df * dc[:, 0] * (self.Y[n_, k] - self.Y[o, k]) * m.magSf[faces]
        base[:, self.inert] = -base[:, : self.inert].sum(-1)
        corr[faces] = wgt[:, None] * (mass * m.magSf[faces][:, None] - base)
        return corr

    # ------------------------------------------------------------------ 更新（上流 correct()）
    def correct(self):
        """熱力学の状態・拡散係数・DGM の補正・連続の式の誤差を更新する。"""
        self._close()
        self._update_rho()
        self.mu = self.gas.viscosity(self.T, self.Y)
        self.mu_b = self.gas.viscosity(self.T_b, torch.where(self.Y_b.sum(-1, keepdim=True) > 0, self.Y_b,
                                                             self.Y[self.mesh.owner[self.mesh.n_internal_faces:]]))
        self.update_diffusivity()
        self.dgm_correction = self._dgm_face_correction() if self.dgm_active else None
        self.contErr = fvc.div_flux(self.mesh, self.phi)

    def update_chemistry(self):
        """単相の体積反応。上流 zoneCombustion と同じく指定したゾーンだけに適用する。"""
        from .electrochemistry import water_gas_shift

        cells = self.wgs_cells
        if cells is not None:
            self.wgs_source, self.wgs_heat = water_gas_shift(
                self.gas, self.T[cells], self.Y[cells], self.rho[cells])

    # ------------------------------------------------------------------ 解く（上流 singlePhaseSystem::solve）
    def solve(self, species_source: torch.Tensor, mass_source: torch.Tensor) -> dict:
        """species_source：電極反応の生成 [kg/(m3 s)] (C, n)、mass_source：Σ_i S_i [kg/(m3 s)] (C,)。
        水性ガスシフトは別に ``update_chemistry`` で得た生成項を足す。
        """
        m = self.mesh
        ni = m.n_internal_faces
        info = {}
        self.contErr = fvc.div_flux(m, self.phi)
        U = self.U
        if self._feed is not None:
            self._update_feed_velocity()
        # ---- 運動量
        gradU = fvc.grad(U, None)
        if self.U_scheme[0] == "GammaV":
            wU = gamma_v_weights(m, self.phi, U.internal, gradU.internal, self.U_scheme[1])
        elif self.U_scheme[0] == "limitedLinearV":
            wU = limited_linear_v_weights(m, self.phi, U.internal, gradU.internal, self.U_scheme[1])
        elif self.U_scheme[0] == "linear":
            wU = m.weights
        else:
            wU = upwind_weights(m, self.phi)
        mu_f = fvc.interpolate_cells(m, self.mu, self.mu_b)
        tau_c = _dev2_T(gradU.internal) * self.mu[:, None, None]
        tau_b = _dev2_T(gradU.boundary_face_values()) * self.mu_b[:, None, None]
        tau_f = fvc.interpolate_cells(m, tau_c, tau_b)
        div_tau = fvc.surface_integrate(m, torch.einsum("fi,fij->fj", m.Sf, tau_f))
        UEqn = (fvm.div(self.phi, U, wU) + fvm.SuSp(-self.contErr, U)
                - fvm.laplacian(mu_f, U, self._sn) - div_tau)
        cd = self.mu * self.darcy * m.V  # μ d V
        UEqn.diag = UEqn.diag + 3.0 * cd
        UEqn.source = UEqn.source + (2.0 * cd)[:, None] * U.internal
        if self.relax_U_boundary:
            relax_diagonal_dominance(UEqn, self.relax_U)
        else:
            relax_interior(UEqn, self.relax_U)
        # ---- 圧力補正（SIMPLEC）
        p = self.p
        rhoc, rhob = self.rho, self.rho_b
        for corr in range(self.n_correctors):
            if corr and self._feed is not None:
                self._update_feed_velocity()
            A = UEqn.A()
            rAU = 1.0 / A
            rAtU = 1.0 / (1.0 / rAU - UEqn.H1())
            HbyA = rAU[:, None] * UEqn.H()
            HbyA_b = HbyA[m.owner[ni:]].clone()
            for pf in U.boundary:
                if pf.patch.size and not pf.patch.is_empty and not pf.assignable:
                    s = pf.patch.start - ni
                    HbyA_b[s:s + pf.patch.size] = pf.value
            rho_f = fvc.interpolate_cells(m, rhoc, rhob)
            HbyA_f = fvc.interpolate_cells(m, HbyA, HbyA_b)
            phiHbyA = rho_f * (m.Sf * HbyA_f).sum(-1)
            if self.g is not None:
                # 上流 pcEqn.H：φ_g = −(ρ rAU)_f ghf ∂ρ/∂n |S|（境界の面は ρ_b − ρ_P）
                rhorAU_f = fvc.interpolate_cells(m, rhoc * rAU, rhob * rAU[m.owner[ni:]])
                snrho = torch.cat([(rhoc[m.neighbour] - rhoc[m.own_int]) * m.nonorth_delta_coeffs[:ni],
                                   (rhob - rhoc[m.owner[ni:]]) * m.delta_coeffs[ni:]])
                phiHbyA = phiHbyA - rhorAU_f * self.ghf * snrho * m.magSf
            if self.surface_patch is not None:
                # fixedFluxPressure。法線速度を質量流量から与える直交格子では圧力補正の境界流束は 0。
                phiHbyA[self.surface_patch.faces] = -self.surface_patch.total
            snp = fvc.sn_grad(p, self._sn)
            d_f = fvc.interpolate_cells(m, rhoc * (rAtU - rAU), rhob * (rAtU - rAU)[m.owner[ni:]])
            phiHbyA = phiHbyA + d_f * snp * m.magSf
            gp = fvc.grad(p, None).internal
            HbyA = HbyA - (rAU - rAtU)[:, None] * gp
            self._zero_empty(phiHbyA)
            rhorAtU_f = fvc.interpolate_cells(m, rhoc * rAtU, rhob * rAtU[m.owner[ni:]])
            pEqn = (-fvm.laplacian(rhorAtU_f, p, self._sn) + fvc.div_flux(m, phiHbyA)) == mass_source
            perf = self._solve_pressure(pEqn)
            if corr == 0:
                info["p_residual"] = perf[0].initial_residual
            self.phi = phiHbyA + pEqn.flux()
            self._zero_empty(self.phi)
            if self.g is None:
                p.internal = torch.clamp(p.internal, min=self.p_min)
                p.correct_boundary_conditions()
            else:
                # p = max(p_rgh + ρ gh, p_min)、p_rgh = p − ρ gh（ρ は圧力補正の前の値。境界の面も同じ）
                p.correct_boundary_conditions()
                self._p_abs = torch.clamp(p.internal + rhoc * self.gh, min=self.p_min)
                self._p_abs_b = torch.clamp(p.boundary_face_values() + rhob * self.ghf[ni:], min=self.p_min)
                p.internal = self._p_abs - rhoc * self.gh
                p.correct_boundary_conditions()
            gp = fvc.grad(p, None).internal
            U.internal = HbyA - rAtU[:, None] * gp
            self._initial_pressure = self._diffusion_pressure = None
            self._update_inlet_outlet()
            # ρ = ψ p（上流 correctRho(ψ p − ψ p0)）
            self._update_rho()
            rhoc, rhob = self.rho, self.rho_b
        # ---- 化学種
        if self.n == 1:
            self.last = info
            return info
        self._close()
        rho_f = fvc.interpolate_cells(m, self.rho, self.rho_b)
        D_b = self.D[m.owner[ni:]]
        if self.surface_patch is not None:
            self.surface_patch.update_species(self)
        for k, Yk in enumerate(self.Ya):
            if self._initial_convection is not None and self.Y_scheme[0] == "limitedLinear":
                init = self._initial_convection
                convection = (init[k] if isinstance(init, list) else init).div(self.phi, Yk)
            else:
                if self.Y_scheme[0] == "limitedLinear":
                    gk = fvc.grad(Yk, None).internal
                    wY = limited_linear_weights(m, self.phi, Yk.internal, gk, self.Y_scheme[1])
                elif self.Y_scheme[0] == "linear":
                    wY = m.weights
                else:
                    wY = upwind_weights(m, self.phi)
                convection = fvm.div(self.phi, Yk, wY)
            D_f = fvc.interpolate_cells(m, self.D[:, k], D_b[:, k])
            S = species_source[:, k]
            Sp = torch.clamp(S, max=0.0) / (torch.clamp(Yk.internal, min=0.0) + _SMALL)
            YEqn = (convection - fvm.laplacian(rho_f * D_f, Yk, self._sn)
                    - fvm.Sp(Sp, Yk)) == torch.clamp(S, min=0.0)
            if self.wgs_source is not None:
                # laminar の反応は消費も陽的。電極反応の陰的な消費に混ぜない。
                cells = self.wgs_cells
                YEqn.source[cells] += self.wgs_source[:, k] * m.V[cells]
            if self.dgm_correction is not None:
                YEqn = YEqn + fvc.div_flux(m, self.dgm_correction[:, k])
            if self.inlet_species == "totalFlux":
                self._total_flux_inlet(YEqn, Yk, k, rho_f, D_f)
            if self._upstream or self.relax_Y_boundary:
                # v2606 fvMatrix::relax。緩和の指定が無い化学種は上流と同じく緩和しない
                if self.relax_Y[self.species[k]] < 1.0:
                    relax_diagonal_dominance(YEqn, self.relax_Y[self.species[k]])
            else:
                # 境界項も緩和すると SOFC の DGM と連成した O2 の収支が 2 周期で振動する。
                relax_interior(YEqn, self.relax_Y[self.species[k]])
            perf = self._solve_species(YEqn)
            info[f"{self.species[k]}_residual"] = perf[0].initial_residual
            Yk.internal = torch.clamp(Yk.internal, min=_SMALL, max=1.0)
            Yk.correct_boundary_conditions()
        self._initial_convection = None
        self._close()
        self.last = info
        return info

    def _solve_pressure(self, pEqn: FvMatrix):
        if str(self.p_solver.get("solver")) != "pcg":
            return pEqn.solve(self.p_solver)
        from pyopenfoam.linesolve import SymmetricLduSolver, solve_reusing

        m = self.mesh
        if self._p_pcg is None:
            self._p_pcg = SymmetricLduSolver(pEqn.addressing, m.C,
                                             preconditioner=str(self.p_solver.get("preconditioner", "auto")))
        if self._p_pcg.preconditioner != "separable" and "preconditioner" not in self.p_solver:
            # 変数分離の前処理が使えない格子（断面が ``max_cross_section`` を超えるなど）は直接法（CPU の SciPy）。
            # 線・Jacobi の前処理では細かい断面で 1000 回を超え、1e-12 に届かないことがある
            return pEqn.solve({"solver": "direct"})
        d = pEqn._add_to_internal(pEqn.diag, pEqn.internal_coeffs, None)
        b = pEqn._add_to_internal(pEqn.source, pEqn.boundary_coeffs, None)
        # 面の係数 (ρ rAtU)_f は毎回変わるが変化は小さいので、前処理（断面の固有値分解）は反復が増えるまで使い回す
        tol = float(self.p_solver.get("tolerance", 1e-12))
        x, perf, ok = solve_reusing(self._p_pcg, self._p_policy, (d, pEqn.lower), b, self.p.internal, tol=tol,
                                    max_iter=int(self.p_solver.get("maxIter", 5000)))
        if not ok:
            warnings.warn(f"{self.name}: pressure PCG did not converge ({perf}); using the direct solver", stacklevel=2)
            return pEqn.solve({"solver": "direct"})
        self.p.internal = x
        self.p.correct_boundary_conditions()
        return [perf]

    def _solve_species(self, YEqn: FvMatrix):
        if str(self.Y_solver.get("solver")) != "bicgstab":
            return YEqn.solve(self.Y_solver)
        from pyopenfoam.linesolve import LduBiCGStab, solve_reusing

        if self._Y_krylov is None:
            self._Y_krylov = LduBiCGStab(YEqn.addressing, self.mesh.C,
                                         preconditioner=str(self.Y_solver.get("preconditioner", "auto")))
        if self._Y_krylov.preconditioner != "separable" and "preconditioner" not in self.Y_solver:
            return YEqn.solve({"solver": "direct"})
        psi = YEqn.psi
        d = YEqn._add_to_internal(YEqn.diag, YEqn.internal_coeffs, None)
        b = YEqn._add_to_internal(YEqn.source, YEqn.boundary_coeffs, None)
        tol = float(self.Y_solver.get("tolerance", 1e-11))
        x, perf, ok = solve_reusing(self._Y_krylov, self._Y_policy, (d, YEqn.lower, YEqn.upper), b, psi.internal,
                                    tol=tol, max_iter=int(self.Y_solver.get("maxIter", 2000)))
        if not ok:
            warnings.warn(f"{self.name}: species BiCGStab did not converge ({perf}); using the direct solver",
                          stacklevel=2)
            return YEqn.solve({"solver": "direct"})
        psi.internal = x
        psi.correct_boundary_conditions()
        return [perf]

    def _total_flux_inlet(self, YEqn: FvMatrix, Yk, k, rho_f, D_f):
        """入口の面の化学種の流束を対流の供給 φ Y_in に固定する（拡散の寄与を除く）。

        固定値の境界の拡散項の係数を入口の面で 0 にし、対流項の境界値を Y_in に固定したままにする。
        境界の面の値（拡散の計算に使う値）は固定値のまま。"""
        m = self.mesh
        pi = m.patch_index(self.inlet_patch)
        p = m.patches[pi]
        # fvm.laplacian の入口の面の係数を打ち消す：−laplacian の内部係数 = Γ|S| δ、境界係数 = Γ|S| δ Y_b
        g = (rho_f * D_f * m.magSf)[p.slice] * m.delta_coeffs[p.slice]
        YEqn.internal_coeffs[pi] = YEqn.internal_coeffs[pi] - g
        YEqn.boundary_coeffs[pi] = YEqn.boundary_coeffs[pi] - g * Yk.boundary[pi].value

    # ------------------------------------------------------------------ 結果
    def patch_mass_flow(self, patch: str) -> float:
        """パッチを通る質量流量 [kg/s]（外向き正）。"""
        return float(self.phi[self.mesh.patch(patch).slice].sum())

    def patch_species_flow(self, patch: str) -> torch.Tensor:
        """パッチを通る化学種の対流の流量 [kg/s]（外向き正）(n,)。"""
        sl = self.mesh.patch(patch).slice
        Yb = self.Y_b[sl.start - self.mesh.n_internal_faces: sl.stop - self.mesh.n_internal_faces]
        return (self.phi[sl][:, None] * Yb).sum(0)

    def patch_species_diffusion(self, patch: str, k: int) -> float:
        """パッチを通る化学種 k（解く化学種）の Fick の拡散の流量 [kg/s]（外向き正）。

        ``inlet_species="totalFlux"`` の入口では拡散を打ち消しているので 0。"""
        m = self.mesh
        p = m.patch(patch)
        if p.is_empty or p.size == 0:
            return 0.0
        if patch == self.inlet_patch and self.inlet_species == "totalFlux":
            return 0.0
        ni = m.n_internal_faces
        sl = p.slice
        Yk = self.Ya[k]
        yb = Yk.boundary_face_values()[sl.start - ni: sl.stop - ni]
        yc = Yk.internal[m.owner[sl]]
        rho_b = self.rho_b[sl.start - ni: sl.stop - ni]
        D_b = self.D[m.owner[sl], k]
        if self.surface_patch is not None and patch == self.surface_patch.name and hasattr(self, "gas_fraction"):
            D_b = D_b * self.gas_fraction.patch_field(patch).value
        return float((-rho_b * D_b * m.magSf[sl] * m.delta_coeffs[sl] * (yb - yc)).sum())

    def species_balance(self, species_source: torch.Tensor) -> dict:
        """解く化学種ごとの収支 [kg/s]：境界の対流・拡散の流出（外向き正）と、体積の生成 ∫S dV。

        収束すれば ``convective + diffusive − source ≈ 0``（面反応の境界では DGM の補正も含む）。"""
        m = self.mesh
        out = {}
        for k in range(self.n - 1):
            conv = diff = 0.0
            for p in m.patches:
                if p.is_empty or p.size == 0:
                    continue
                conv += float(self.patch_species_flow(p.name)[k])
                diff += self.patch_species_diffusion(p.name, k)
                if self.surface_patch is not None and self.dgm_correction is not None:
                    diff += float(self.dgm_correction[p.slice, k].sum())
            src = float((species_source[:, k] * m.V).sum())
            out[self.species[k]] = {"convective": conv, "diffusive": diff, "source": src,
                                    "imbalance": conv + diff - src}
        return out

    def outlet_mean_velocity(self) -> float:
        """出口の面の、流路の向き（入口の速度の向き）の速度の面積加重平均 [m/s]。"""
        m = self.mesh
        sl = m.patch(self.outlet_patch).slice
        a = m.magSf[sl]
        Ub = self.U.boundary_face_values()[sl.start - m.n_internal_faces: sl.stop - m.n_internal_faces]
        return float(((Ub @ self._flow_direction) * a).sum() / a.sum())

    def outlet_mean_mass_fractions(self) -> torch.Tensor:
        """出口の面の面積加重平均の質量分率 (n,)。"""
        m = self.mesh
        sl = m.patch(self.outlet_patch).slice
        a = m.magSf[sl]
        Yb = self.Y_b[sl.start - m.n_internal_faces: sl.stop - m.n_internal_faces]
        return (Yb * a[:, None]).sum(0) / a.sum()
