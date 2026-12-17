"""PIMPLE、SIMPLE、SIMPLEC による運動量と圧力の計算。"""

from __future__ import annotations

import time as _time
import warnings

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import InletOutletPatchField, VolField
from pyopenfoam.matrix import FvMatrix

from .transient import StepLog
from .transport import CellFace


def _dev2_T(g: torch.Tensor) -> torch.Tensor:
    """dev2(Aᵀ) = Aᵀ − (2/3) tr(A) I（g は (N,3,3)）。"""
    gt = g.transpose(-1, -2)
    tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=g.dtype, device=g.device)
    return gt - (2.0 / 3.0) * tr[..., None, None] * eye


def _simple_pressure(p: VolField, previous=None) -> tuple[VolField, torch.Tensor]:
    """小さな圧損を絶対圧の丸めから守る。値の基準だけをずらし、指定勾配は変えない。"""
    ref = next((pf.value[0] for pf in p.boundary if pf.fixes_value and pf.patch.size), p.internal[0]).clone()
    q = p.copy()
    q.internal -= ref
    for pf in q.boundary:
        if pf.patch.size and not pf.patch.is_empty:
            pf.value -= ref
            if isinstance(pf, InletOutletPatchField):
                pf.inlet_value -= ref
    # 絶対圧から毎回引き直すと差圧の下位桁が失われる。直前の出力が同じテンソルで、
    # かつ再び絶対圧に戻して一致するセルに限り、前回の差圧を引き継ぐ。
    if previous is not None and previous[0] is p.internal:
        last = previous[1]
        q.assign(torch.where(last + ref == p.internal, last, q.internal))
    return q, ref


class _FlowMixin:
    def _momentum_and_pressure(self, final: bool, log: StepLog, *, density_change=None) -> None:
        t = _time.perf_counter()
        UEqn = self.solve_momentum(final, log)
        self._pressure_loop(UEqn, log, density_change=density_change)
        log.timings["flow"] = log.timings.get("flow", 0.0) + _time.perf_counter() - t

    def _pressure_loop(self, UEqn: FvMatrix, log: StepLog, *, density_change=None) -> None:
        n = self.settings.pimple.n_correctors
        for c in range(n):
            self.correct_pressure(UEqn, final=(c == n - 1), log=log, density_change=density_change)

    # ================================================================== 連続の式
    def solve_rho(self) -> None:
        """``rhoEqn.H``：ddt(ρ) + div(φ) = 0（Euler、対角のみなので陽に解ける）。"""
        m = self.mesh
        div_phi = fvc.div_flux(m, self.phi)
        self.rho = CellFace(self.rho_old - self.dt * div_phi, self.rho.bfaces)

    # ================================================================== 運動量
    def solve_momentum(self, final: bool, log: StepLog) -> FvMatrix:
        """``UEqn.H``（OF14 ``isothermalFluid::momentumPredictor`` + 層流 ``divDevTau`` と同形）。"""
        m = self.mesh
        U = self.U
        w_up = self._conv_weights("div(phi,U)", self.phi, [U], [])
        mu_f = self.mu.face(m)
        gradU = fvc.grad(U, self._grad_weights("grad(U)"))
        tau_c = _dev2_T(gradU.internal) * self.mu.cells[:, None, None]
        tau_b = _dev2_T(gradU.boundary_face_values()) * self.mu.bfaces[:, None, None]
        tau_f = fvc.interpolate_cells(m, tau_c, tau_b)  # Gauss linear
        div_tau = fvc.surface_integrate(m, torch.einsum("fi,fij->fj", m.Sf, tau_f))
        UEqn = (fvm.ddt(U, self.dt, self.rho.cells, self.rho_old)
                + fvm.div(self.phi, U, w_up)
                - fvm.laplacian(mu_f, U, self._lap_sn("laplacian(gas::mu,U)"))
                - div_tau)
        g = torch.tensor(self.settings.gravity, dtype=m.dtype, device=m.device)
        if torch.any(g != 0):
            UEqn = UEqn == self.rho.cells[:, None] * g[None, :]
        if self.settings.pimple.momentum_predictor:
            q, _ = _simple_pressure(self.p, getattr(self, "_last_pimple_pressure", None))
            gp = fvc.grad(q, self._grad_weights("grad(p)")).internal
            controls = self._solver_controls("U", final)
            perf = (UEqn == -gp).solve(controls)
            log.check_linear(perf, controls)
            log.residuals["U"] = max(p.initial_residual for p in perf)
        return UEqn

    # ================================================================== 圧力
    def correct_pressure(self, UEqn: FvMatrix, final: bool, log: StepLog, *, density_change=None) -> None:
        m = self.mesh
        U, p = self.U, self.p
        # ρ = ψ p（熱力学的密度）
        self.rho = self.psi * self._cellface(p)
        rho = self.rho
        A = UEqn.A()
        rAU_c = 1.0 / A
        rAU_b = 1.0 / self._extrapolate_b(A)
        rhorAUf = fvc.interpolate_cells(m, rho.cells * rAU_c, rho.bfaces * rAU_b)
        HbyA_c = rAU_c[:, None] * UEqn.H()
        HbyA_b = self._extrapolate_b(HbyA_c)
        # constrainHbyA：値を固定した U の境界では HbyA = U
        for pf in U.boundary:
            if pf.patch.size and not pf.patch.is_empty and not pf.assignable:
                s = pf.patch.start - m.n_internal_faces
                HbyA_b[s : s + pf.patch.size] = pf.value
        HbyA_f = fvc.interpolate_cells(m, HbyA_c, HbyA_b)
        rho_f = rho.face(m)
        phiHbyA = rho_f * (m.Sf * HbyA_f).sum(-1)
        if self.pressure_corrector == "of14":
            ddtc = fvc.ddt_corr(self.rho_old, U.old, self.phi_old, self.dt,
                                rho_old_boundary=self._rho_old_b)
            phiHbyA = phiHbyA + rhorAUf * ddtc
        self._zero_empty(phiHbyA)
        # 同じ気相質量源を全圧力補正と連続誤差に一度だけ含める。ddtCorr の旧時刻は変えない。
        target = self.rho_old if density_change is None else self.rho_old + density_change
        ddt_rho = (rho.cells - target) / self.dt
        # 時間項は絶対圧で評価する。上の ddt_rho は (ψ p^k − target)/Δt。
        # 陰的な補正は ψ V/Δt (p − p^k)。同じ基準圧を引けば p − p^k = q − q^k
        # なので、大きな絶対圧の項同士を行列の右辺で引き算せずに済む。
        q, ref = _simple_pressure(p, getattr(self, "_last_pimple_pressure", None))
        diag = self.psi.cells * fvm.ddt(p, self.dt).diag
        psi_ddt_p = FvMatrix(q, diag=diag, source=diag * q.internal)
        pDDt = psi_ddt_p + ddt_rho + fvc.div_flux(m, phiHbyA)
        controls = self._solver_controls("p", final)
        for k in range(self.settings.pimple.n_non_orthogonal_correctors + 1):
            pEqn = pDDt - fvm.laplacian(rhorAUf, q, self._lap_sn("laplacian(rhorAUf,p)"))
            perf = pEqn.solve(controls)
            log.check_linear(perf, controls)
            if k == self.settings.pimple.n_non_orthogonal_correctors:
                self.phi = phiHbyA + pEqn.flux()
                self._zero_empty(self.phi)
        log.residuals.setdefault("p", []).append(perf[0].initial_residual)
        p.assign(q.internal + ref)
        self._last_pimple_pressure = p.internal, q.internal
        # 連続の式の誤差（上流と同じ定義）
        rho_thermo = self.psi.cells * p.internal
        total_mass = float(fvc.domain_integrate(m, rho.cells))
        if self.pressure_corrector == "of14":
            # correctDensity：ddt(ρ) + div(φ) = 0（psiThermo では correctRho は何もしない）
            self.rho = CellFace(target - self.dt * fvc.div_flux(m, self.phi), rho.bfaces)
            rho_for_err = self.rho.cells
        else:
            rho_for_err = rho.cells
        local = float(fvc.domain_integrate(m, torch.abs(rho_for_err - rho_thermo))) / total_mass
        glob = float(fvc.domain_integrate(m, rho_for_err - rho_thermo)) / total_mass
        self.cumulative_cont_err += glob
        log.continuity = (local, glob)
        # 速度の補正は差圧のまま行う。風上勾配の指定なら更新した φ を使う。
        gp = fvc.grad(q, self._grad_weights("grad(p)")).internal
        U.internal = HbyA_c - rAU_c[:, None] * gp
        U.correct_boundary_conditions()

    # ================================================================== 定常の流れ（SIMPLE）
    def simple_step(self, alpha_U: float | None = None, alpha_p: float | None = None,
                    consistent: bool = True, *, linear_gradients: bool = True,
                    reuse_gradients: bool = True) -> StepLog:
        """組成と温度を止めて、流れ（ρ・U・p）の SIMPLE を 1 反復進める（定常モードの ``flow_solver="simple"``）。

        OpenFOAM の rhoSimpleFoam（transonic なし）と同じ手順：U の式（時間項なし、対流は bounded =
        −Sp(div φ)、収束すれば 0）を緩和して解き、圧力の式 div(φ_HbyA) − laplacian(ρ rAU, p) = 0 を解いて
        φ を作り、p を緩和して U を補正し、ρ = ψ p。consistent=True で SIMPLEC（rAtU = 1/(1/rAU − H1)）。
        緩和係数の既定：SIMPLEC は U 0.9・p 1、SIMPLE は U 0.7・p 0.3。反復ごとに時刻を 1 進める
        （OpenFOAM の定常ソルバーと同じ。書き出しが初期時刻のディレクトリを上書きしない）。
        物性は呼ぶ側で更新する（組成と温度を止めるので反復ごとには要らない）。
        既定で grad(U) と grad(p) は Gauss linear。linear_gradients=False で fvSchemes に従う。
        """
        m = self.mesh
        U = self.U
        p, ref = _simple_pressure(self.p, getattr(self, "_last_simple_pressure", None))
        if alpha_U is None:
            alpha_U = 0.9 if consistent else 0.7
        if alpha_p is None:
            alpha_p = 1.0 if consistent else 0.3
        if not (0 < alpha_U <= 1 and 0 < alpha_p <= 1):
            raise ValueError("SIMPLE relaxation factors must be in (0, 1]")
        self.time += 1.0
        self.time_index += 1
        log = StepLog(time=self.time, delta_t=0.0, courant=0.0)
        t0 = _time.perf_counter()
        U_prev = U.internal.clone()
        # ---- 運動量（UEqn.H の時間項なし、bounded）
        w_up = self._conv_weights("div(phi,U)", self.phi, [U], [])
        mu_f = self.mu.face(m)
        # φ が 0 をまたぐと風上側が切り替わる。対流項と違って勾配には φ が掛からず、
        # 陽的な粘性項と圧力勾配に有限の跳びが残る。SIMPLE の中だけ線形補間を使う。
        w_grad_u = None if linear_gradients else self._grad_weights("grad(U)")
        w_grad_p = None if linear_gradients else self._grad_weights("grad(p)")
        gradU = fvc.grad(U, w_grad_u)
        tau_c = _dev2_T(gradU.internal) * self.mu.cells[:, None, None]
        tau_b = _dev2_T(gradU.boundary_face_values()) * self.mu.bfaces[:, None, None]
        tau_f = fvc.interpolate_cells(m, tau_c, tau_b)
        div_tau = fvc.surface_integrate(m, torch.einsum("fi,fij->fj", m.Sf, tau_f))
        sn_U = self._lap_sn("laplacian(gas::mu,U)")
        corr_U = None
        if reuse_gradients and sn_U == "corrected" and w_grad_u is None:
            corr_U = fvc.nonorth_correction(U, gradU)
        UEqn = (fvm.div(self.phi, U, w_up)
                - fvm.Sp(fvc.div_flux(m, self.phi), U)
                - fvm.laplacian(mu_f, U, sn_U, correction=corr_U)
                - div_tau)
        g = torch.tensor(self.settings.gravity, dtype=m.dtype, device=m.device)
        if torch.any(g != 0):
            UEqn = UEqn == self.rho.cells[:, None] * g[None, :]
        UEqn.relax(alpha_U)
        gp = fvc.grad(p, w_grad_p).internal
        controls_U = dict(self._solver_controls("U", False))
        controls_U["relTol"] = max(float(controls_U.get("relTol", 0.0)), 0.1)  # 定常の反復の途中は粗くてよい
        perf = (UEqn == -gp).solve(controls_U)
        log.check_linear(perf, controls_U)
        log.residuals["U"] = max(r.initial_residual for r in perf)
        # ---- 圧力
        self.rho = self.psi * self._cellface(self.p)
        rho = self.rho
        A = UEqn.A()
        rAU_c = 1.0 / A
        rAU_b = 1.0 / self._extrapolate_b(A)
        HbyA_c = rAU_c[:, None] * UEqn.H()
        if consistent:
            H1 = UEqn.H1()
            rAtU_c = 1.0 / (1.0 / rAU_c - H1)
            rAtU_b = self._extrapolate_b(rAtU_c)
            rP_c, rP_b = rAtU_c, rAtU_b
        else:
            rP_c, rP_b = rAU_c, rAU_b
        HbyA_b = self._extrapolate_b(HbyA_c)
        fixed_b = torch.zeros(m.n_faces - m.n_internal_faces, dtype=torch.bool, device=m.device)
        for pf in U.boundary:  # constrainHbyA：値を固定した U の境界では HbyA = U
            if pf.patch.size and not pf.patch.is_empty and not pf.assignable:
                s = pf.patch.start - m.n_internal_faces
                HbyA_b[s : s + pf.patch.size] = pf.value
                fixed_b[s : s + pf.patch.size] = True
        HbyA_f = fvc.interpolate_cells(m, HbyA_c, HbyA_b)
        rho_f = rho.face(m)
        phiHbyA = rho_f * (m.Sf * HbyA_f).sum(-1)
        sn = self._lap_sn("laplacian(rhorAUf,p)")
        # snGrad と最初の圧力方程式だけが同じ p を使う。次の補正では解き直した p から作る。
        pressure_sn = self.schemes.sn_grad("snGrad(p)") if consistent else sn
        corr_p = (fvc.nonorth_correction(p)
                  if reuse_gradients and consistent and sn == pressure_sn == "corrected" else None)
        if consistent:  # SIMPLEC：φ_HbyA += (ρ(rAtU − rAU))_f snGrad(p) |S|、HbyA −= (rAU − rAtU) ∇p
            corr_f = fvc.interpolate_cells(m, rho.cells * (rAtU_c - rAU_c), rho.bfaces * (rAtU_b - rAU_b))
            corr_flux = corr_f * fvc.sn_grad(p, pressure_sn, correction=corr_p) * m.Sf.norm(dim=-1)
            corr_flux[m.n_internal_faces:][fixed_b] = 0.0  # 値を固定した U の面の流束は変えない
            phiHbyA = phiHbyA + corr_flux
            HbyA_c = HbyA_c - (rAU_c - rAtU_c)[:, None] * gp
        self._zero_empty(phiHbyA)
        rhorPf = fvc.interpolate_cells(m, rho.cells * rP_c, rho.bfaces * rP_b)
        p_prev = p.internal.clone()
        controls_p = dict(self._solver_controls("p", False))
        div_HbyA = fvc.div_flux(m, phiHbyA)
        for k in range(self.settings.pimple.n_non_orthogonal_correctors + 1):
            pEqn = -fvm.laplacian(rhorPf, p, sn, correction=corr_p if k == 0 else None) + div_HbyA
            perf_p = pEqn.solve(controls_p)
            log.check_linear(perf_p, controls_p)
            if k == 0:  # 外側の収束判定には追加の非直交補正に入る前の初期残差を使う
                log.residuals["p"] = perf_p[0].initial_residual
            if k == self.settings.pimple.n_non_orthogonal_correctors:
                self.phi = phiHbyA + pEqn.flux()
                self._zero_empty(self.phi)
        # ---- p を緩和して U を補正、ρ = ψ p
        if alpha_p < 1.0:
            p.internal = p_prev + alpha_p * (p.internal - p_prev)
            p.correct_boundary_conditions()
        gp = fvc.grad(p, w_grad_p).internal
        U.internal = HbyA_c - rP_c[:, None] * gp
        U.correct_boundary_conditions()
        self.p.assign(p.internal + ref)
        self._last_simple_pressure = self.p.internal, p.internal
        self.rho = self.psi * self._cellface(self.p)
        # 監視：1 反復の速度の変化（体積重みの相対 L2）
        V = m.V
        dU = (U.internal - U_prev).norm(dim=-1)
        u_l2 = float(torch.sqrt((V * U.internal.norm(dim=-1) ** 2).sum()))
        log.monitors["dU_l2"] = float(torch.sqrt((V * dU**2).sum())) / u_l2 if u_l2 > 0 else 0.0
        log.timings["flow"] = _time.perf_counter() - t0
        self.history.append(log)
        return log

    def _simple_flow(self, tol: float, max_iterations: int, consistent: bool, alpha_U: float | None,
                     alpha_p: float | None, label: str, *, linear_gradients: bool = True,
                     reuse_gradients: bool = True, stage=None) -> int:
        """SIMPLE（組成と温度は止める）を、初期残差が tol 未満かつ線形解がすべて収束するまで回す。反復回数を返す。"""
        if not linear_gradients:
            for key in ("grad(U)", "grad(p)"):
                if self.schemes.grad(key).name == "upwind":
                    warnings.warn(f"{label}: {key} uses Gauss upwind. Flux sign changes can prevent SIMPLE "
                                  "convergence. Use Gauss linear or simple_linear_gradients=True.", stacklevel=3)
        self.update_properties()
        for k in range(1, max_iterations + 1):
            log = self.simple_step(alpha_U, alpha_p, consistent, linear_gradients=linear_gradients,
                                   reuse_gradients=reuse_gradients)
            rU, rp = log.residuals["U"], log.residuals["p"]
            if self.verbose and k % 200 == 0:
                print(f"  {label} SIMPLE iteration {k}: U residual {rU:.3e} p residual {rp:.3e} "
                      f"dU/U {log.monitors['dU_l2']:.3e}")
            if stage is not None:
                stage.observe(log)
                if stage.interrupted:
                    stage.stop("interrupted", False)
                    return k
            if rU < tol and rp < tol:
                if stage is not None and stage.pending_linear_field is not None:
                    continue
                if stage is None and log.linear_failure is not None:
                    continue
                if stage is not None:
                    stage.stop("tolerance", True)
                return k
        if stage is not None:
            stage.stop("simple_iterations", False)
        else:
            warnings.warn(f"{label}: SIMPLE did not converge (U and p residuals < {tol:g}) in {max_iterations} "
                          "iterations; using the last flow field", stacklevel=3)
        return max_iterations

    @property
    def _rho_old_b(self) -> torch.Tensor:
        return self.rho_old_b

    def _extrapolate_b(self, cells: torch.Tensor) -> torch.Tensor:
        """extrapolatedCalculated：境界面の値 = 隣接セルの値。"""
        m = self.mesh
        return cells[m.owner[m.n_internal_faces:]]
