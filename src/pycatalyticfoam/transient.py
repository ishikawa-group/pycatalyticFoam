"""非定常計算の時間刻み、演算子分割とステップごとの記録。"""

from __future__ import annotations

import math
import time as _time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import EllipsisType

import torch

from pyopenfoam.solvers import SolverPerformance
from pyopensmoke.ode import IntegrationError

from . import _overrides, defaults
from ._checks import gas_state
from .convergence import DEFAULT_TOLERANCES, CheckTolerances, Convergence, validate_policy


@dataclass(frozen=True)
class BAIteration:
    """非定常 BA の外側反復1回分。化学種の最大初期残差と線形解の成否。"""

    residual: float
    failures: tuple[SolverPerformance, ...]
    status_missing: bool

    @property
    def converged(self):
        return not self.failures and not self.status_missing and math.isfinite(self.residual)


@dataclass
class StepLog:
    time: float
    delta_t: float
    courant: float
    timings: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)
    continuity: tuple[float, float] = (0.0, 0.0)
    monitors: dict = field(default_factory=dict)  # 転化率・定常判定の変化量など、ステップごとに記録する量

    def __post_init__(self):
        # asdict で保存する従来の数値履歴と、終了判定用の記録を分ける。
        self.linear_failure: SolverPerformance | None = None
        self.linear_status_missing = False
        self.converged = True
        self.nonfinite = False
        self.ba_outer: list[BAIteration] = []
        # 成分名 → この回の未達一覧。段に渡した後は保持しない。
        self._linear: dict[str, list] = {}

    def mark_nonfinite(self):
        self.nonfinite = True
        self.converged = False

    def check_linear(self, perfs, controls=None, *, ba_residual=None):
        missing = not perfs
        failures = [] if ba_residual is not None else None
        for perf in perfs:
            # 行列の組み立てを観測するだけの実装は初期残差しか返さないことがある。
            if (getattr(perf, "converged", None) is None or getattr(perf, "final_residual", None) is None
                    or not getattr(perf, "field", None)):
                missing = True
                continue
            misses = self._linear.setdefault(perf.field, [])
            if (not perf.converged or not math.isfinite(perf.initial_residual)
                    or not math.isfinite(perf.final_residual)):
                misses.append((perf, controls))
                if failures is not None:
                    failures.append(perf)
                self.converged = False
                if self.linear_failure is None:
                    self.linear_failure = perf
        if missing:
            self.linear_status_missing = True
            self.converged = False
        if failures is not None:
            self.ba_outer.append(BAIteration(ba_residual, tuple(failures), missing))


class _TransientMixin:
    # ================================================================== 時間刻み
    def courant_number(self) -> float:
        """``compressibleCourantNo.H``：0.5 max(Σ|φ| / (ρ V)) Δt。"""
        m = self.mesh
        s = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
        a = torch.abs(self.phi)
        ni = m.n_internal_faces
        s = s.index_add(0, m.own_int, a[:ni]).index_add(0, m.neighbour, a[:ni])
        s = s.index_add(0, m.owner[ni:], a[ni:])
        return float(0.5 * (s / m.V / self.rho.cells).max() * self.dt)

    def _set_delta_t(self, co: float) -> None:
        """``setDeltaT.H`` と ``Time::adjustDeltaT``（adjustableRunTime で書き出し時刻に合わせる）。"""
        tc = self.settings.time
        if not tc.adjust_time_step:
            return
        max_delta_fact = tc.max_co / (co + 1e-15)
        fact = min(min(max_delta_fact, 1.0 + 0.1 * max_delta_fact), 1.2)
        self.dt = min(fact * self.dt, tc.max_delta_t)
        if tc.write_control == "adjustableRunTime":
            to_next = max(0.0, (self.write_index + 1) * tc.write_interval - (self.time - tc.start_time))
            n_steps = to_next / self.dt - 1e-15
            if n_steps < 2**31:
                new_dt = to_next / (int(n_steps) + 1)
                if new_dt >= self.dt:
                    self.dt = min(new_dt, 2.0 * self.dt)
                else:
                    self.dt = max(new_dt, 0.2 * self.dt)

    def _first_write_time(self) -> float:
        tc = self.settings.time
        return tc.start_time + tc.write_interval

    def _is_write_time(self) -> bool:
        tc = self.settings.time
        if tc.write_control in ("adjustableRunTime", "runTime"):
            # OpenFOAM Time::operator++ と同じ判定
            idx = int(((self.time - tc.start_time) + 0.5 * self.dt) / tc.write_interval)
            if idx > self.write_index:
                self.write_index = idx
                return True
            return False
        if tc.write_control == "timeStep":
            return self.time_index % int(tc.write_interval) == 0
        return False

    # ================================================================== 時間ステップ
    def _has_surface_reactions(self):
        if not self.pm.heterogeneous_reactions or not self.topology.n_reactors:
            return False
        return any(g.alfa != 0 and g.topology.n_reactors and g.mechanism.surface.kinetics.n_reactions
                   for g in self.catalyst_groups())

    def _check_transport(self, couple_surface_mass):
        algo = self.pm.strang_algorithm
        reacts = self.pm.homogeneous_reactions or (self.pm.heterogeneous_reactions and self.topology.n_reactors)
        if algo not in ("TransportReactionMomentum", "TransportReaction", "ReactionTransport",
                        "ReactionTransportReaction", "ReactionTransportHybrid"):
            raise ValueError(f"unknown strang_algorithm {algo!r}")
        if self.settings.pimple.n_outer_correctors < 1:
            raise ValueError("transient transport requires nOuterCorrectors >= 1")
        if self._use_isat("het") or self._use_isat("hom"):
            raise NotImplementedError("transient BA and surface mass coupling do not support ISAT")
        if reacts and self.settings.pimple.n_outer_correctors != 1 and algo != "ReactionTransport":
            raise ValueError("repeated chemistry requires nOuterCorrectors=1 or ReactionTransport")
        if reacts and algo.startswith("Reaction") and not self.pm.consistent_splitting:
            raise ValueError("reaction-first transport requires consistent_splitting=True")
        if couple_surface_mass:
            if algo != "TransportReactionMomentum":
                raise ValueError(f"couple_surface_mass requires TransportReactionMomentum (got {algo})")
            if self.pressure_corrector != "of14":
                raise ValueError(f"couple_surface_mass requires of14 (got {self.pressure_corrector})")
            if not self._has_surface_reactions() or len(self.catalyst_groups()) != 1:
                raise ValueError("couple_surface_mass requires one active catalyst group")
            if self.settings.pimple.n_correctors < 1:
                raise ValueError("couple_surface_mass requires pressure correction")

    def _transient_options(self, limiter_strategy, limit_ba_correction, couple_surface_mass) -> bool:
        if limiter_strategy not in (None, "balanced"):
            raise ValueError("transient limiter_strategy must be None or 'balanced'")
        if not isinstance(limit_ba_correction, bool):
            raise TypeError("limit_ba_correction must be a bool")
        if limit_ba_correction and limiter_strategy != "balanced":
            raise ValueError("limit_ba_correction requires limiter_strategy='balanced'")
        auto = couple_surface_mass is None
        if auto:
            couple_surface_mass = defaults._ACTIVE.couple_surface_mass and self._has_surface_reactions()
        elif not isinstance(couple_surface_mass, bool):
            raise TypeError("couple_surface_mass must be a bool or None")
        if limiter_strategy is None and not couple_surface_mass:
            return False
        try:
            self._check_transport(couple_surface_mass)
        except (ValueError, NotImplementedError) as exc:
            if not auto or not couple_surface_mass:
                raise
            if limiter_strategy is not None:
                # 質量補正を外しても、明示された BA 自身の制限は残る。
                self._check_transport(False)
            reason = str(exc)
            if reason not in self._transport_warnings:
                warnings.warn(f"couple_surface_mass disabled: {reason}", RuntimeWarning, stacklevel=3)
                self._transport_warnings.add(reason)
            couple_surface_mass = False
        if limiter_strategy == "balanced":
            _overrides.log_balanced(self, steady=False)
        return couple_surface_mass

    @contextmanager
    def _transient_scope(self, limiter_strategy, limit_ba_correction, couple_surface_mass):
        # 省略と、fvSchemes を明示的に指定する None を区別する。
        if limiter_strategy is ...:
            limiter_strategy = defaults._ACTIVE.transient_limiter_strategy
            if limiter_strategy == "balanced":
                try:
                    self._check_transport(False)
                except (ValueError, NotImplementedError) as exc:
                    if couple_surface_mass is True:  # 質量補正の明示時は代替せず、警告も消費しない。
                        raise
                    message = f"transient BA disabled: {exc}; using fvSchemes"
                    if message not in self._transport_warnings:
                        warnings.warn(message, RuntimeWarning, stacklevel=4)
                        self._transport_warnings.add(message)
                    limiter_strategy = None
        if limit_ba_correction is ...:
            limit_ba_correction = limiter_strategy == "balanced" and defaults._ACTIVE.limit_ba_correction
        mass = self._transient_options(limiter_strategy, limit_ba_correction, couple_surface_mass)
        with _overrides.transport_scope(self, limiter_strategy):
            yield dict(limiter_strategy=limiter_strategy, limit_ba_correction=limit_ba_correction,
                       couple_surface_mass=mass)

    def step(self, *, limiter_strategy: str | None | EllipsisType = ...,
             limit_ba_correction: bool | EllipsisType = ...,
             couple_surface_mass: bool | None = None, on_nonconvergence="warn",
             check_tolerances: CheckTolerances = DEFAULT_TOLERANCES) -> StepLog:
        """1 ステップ進める。既定の BA は各輸送段で面補正を再計算し、整合拡散を自動で有効にする。
        limiter_strategy=None を明示すると fvSchemes に従い、Gauss balanced なら limitedLinear01 1 を使う。
        省略時に BA 非対応なら理由を警告して同じ扱いにする。"balanced" の明示時は非対応の設定を拒否する。

        BA では定常と同じく、風上から面への正の増分を風上の質量分率までに制限する。
        BA の流出制限も既定で有効。limit_ba_correction=False で流出制限だけを無効にする。
        拡散や反応と組み合わせたときの非負性までは保証しない。
        couple_surface_mass=None は run と同じ自動判定。True は非対応の設定を拒否する。
        反応の重複を避けるため、反応ありの外側複数回は ReactionTransport の BA に限る。
        終了判定と点検の詳細は result().convergence で参照する。
        """
        validate_policy(on_nonconvergence, check_tolerances)
        if not getattr(self, "_initialized", True):
            self.initialize()
        with self._transient_scope(limiter_strategy, limit_ba_correction, couple_surface_mass) as options:
            self.convergence = Convergence("step")
            stage = self.convergence.start("step")
            previous = gas_state(self)
            log = self._advance(stage, **options)
            if log is None:
                log = StepLog(self.time, self.dt, self.courant_number())
                previous = None
            else:
                stage.stop("step_completed", True)
            result = self._finish(on_nonconvergence, check_tolerances, previous)
            log.converged = result.converged
            return log

    def _advance(self, stage, **options):
        try:
            log = self._step(**options)
        except (IntegrationError, torch.linalg.LinAlgError, FloatingPointError) as exc:
            stage.iterations += 1
            stage.fail("chemistry_integration" if isinstance(exc, IntegrationError) else "numerical_error",
                       str(exc))
            stage.stop("interrupted", False)
            return None  # 中断したステップは完了履歴に入れない
        stage.observe(log)
        return log

    def _step(self, *, limiter_strategy=None, limit_ba_correction=False, couple_surface_mass=False):
        options = {}
        if limiter_strategy is not None:
            options = {"species_limiter": limiter_strategy, "limit_ba_correction": limit_ba_correction,
                       "steady_ba_limit": defaults._ACTIVE.transient_steady_ba_limit}
        co = self.courant_number()
        if not math.isfinite(co):
            raise FloatingPointError("nonfinite Courant number")
        self._set_delta_t(co)
        self.time += self.dt
        self.time_index += 1
        # OpenFOAM Time::operator++ と同じく、書き出し番号は書くかどうかに関係なく毎ステップ更新する
        # （adjustableRunTime の時間刻み調整が次の書き出し時刻を参照するため）
        self.write_now = self._is_write_time()
        log = StepLog(time=self.time, delta_t=self.dt, courant=co)
        self._store_old_time()
        theta_old = self._catalytic_theta()
        algo = self.pm.strang_algorithm
        t0, tf = self.time - self.dt, self.time
        n_outer = self.settings.pimple.n_outer_correctors
        if algo == "TransportReactionMomentum":
            self._timed(log, "properties", self.update_properties)
            self.solve_rho()
            for k in range(n_outer):
                final = k == n_outer - 1
                self._timed(log, "transport", self.solve_species, final, log, **options)
                self.solve_energy(final, log)
                if couple_surface_mass:
                    drho = torch.zeros_like(self.rho.cells)
                    self._timed(log, "chemistry", self.chemistry, t0, tf, density_change=drho)
                    # 輸送には反応前の密度を使い、運動量と圧力には反応後の質量・状態式を使う。
                    self.rho.cells = self.rho.cells + drho
                    self._timed(log, "properties", self.update_properties)
                    log.monitors["surface_gas_mass"] = float(drho @ self.mesh.V)
                    self._momentum_and_pressure(final, log, density_change=drho)
                else:
                    self._timed(log, "chemistry", self.chemistry, t0, tf)
                    self._momentum_and_pressure(final, log)
        elif algo == "ReactionTransport":
            self._timed(log, "chemistry", self.chemistry, t0, tf)
            self._keep_reaction_in_old_time()
            self._timed(log, "properties", self.update_properties)
            self.solve_rho()
            for k in range(n_outer):
                final = k == n_outer - 1
                UEqn = self.solve_momentum(final, log)
                self._timed(log, "transport", self.solve_species, final, log, **options)
                self.solve_energy(final, log)
                self._pressure_loop(UEqn, log)
        elif algo == "TransportReaction":
            self._timed(log, "properties", self.update_properties)
            self.solve_rho()
            for k in range(n_outer):
                final = k == n_outer - 1
                UEqn = self.solve_momentum(final, log)
                self._timed(log, "transport", self.solve_species, final, log, **options)
                self.solve_energy(final, log)
                self._timed(log, "chemistry", self.chemistry, t0, tf)
                self._pressure_loop(UEqn, log)
        elif algo == "ReactionTransportReaction":
            self._timed(log, "properties", self.update_properties)
            self._timed(log, "chemistry", self.chemistry, t0, t0 + 0.5 * self.dt)
            self._keep_reaction_in_old_time()
            self.solve_rho()
            for k in range(n_outer):
                final = k == n_outer - 1
                UEqn = self.solve_momentum(final, log)
                self._timed(log, "transport", self.solve_species, final, log, **options)
                self.solve_energy(final, log)
                self._timed(log, "chemistry", self.chemistry, t0 + 0.5 * self.dt, tf)
                self._pressure_loop(UEqn, log)
        elif algo == "ReactionTransportHybrid":
            self._timed(log, "properties", self.update_properties)
            self.solve_rho()
            for k in range(n_outer):
                final = k == n_outer - 1
                UEqn = self.solve_momentum(final, log)
                self._timed(log, "chemistry", self.chemistry, t0, tf)
                if k == 0:
                    self._keep_reaction_in_old_time()
                self._timed(log, "transport", self.solve_species, final, log, **options)
                self.solve_energy(final, log)
                self._pressure_loop(UEqn, log)
        else:  # pragma: no cover
            raise ValueError(algo)
        if self.pressure_corrector == "of14":
            # isothermalFluid::postSolve：時間ステップの終わりで ρ = ψ p
            self.rho = self.psi * self._cellface(self.p)
        if not bool(torch.isfinite(self.T.internal).all()):
            log.mark_nonfinite()
        self._record_change_rates(log, theta_old)
        self.history.append(log)
        return log

    def _catalytic_theta(self) -> torch.Tensor | None:
        """触媒面の被覆率 (面数, 表面種数)。触媒壁が無ければ None。"""
        topo = getattr(self, "topology", None)
        if topo is None or topo.faces.numel() == 0 or not self.theta:
            return None
        return self._theta_on_faces(topo.faces)

    def _record_change_rates(self, log: StepLog, theta_old) -> None:
        """定常判定用に、このステップの変化の速さ [1/s] を log.monitors に入れる。

        rate_Y：化学種ごとの max|ΔY|/(Δt·max|Y|) の最大（場の大きさ 1e-6 未満の痕跡種は除く）、
        rate_U：max|ΔU|/(Δt·max|U|)、rate_U_l2：体積重みの ‖ΔU‖/(Δt‖U‖)、rate_theta：触媒面の max|Δθ|/Δt。
        """
        dt = float(self.dt)
        rates = []
        for y in self.Y:
            scale = float(y.internal.abs().max())
            if not math.isfinite(scale):
                log.mark_nonfinite()  # NaN は下の比較では痕跡種に紛れる
            if scale >= 1e-6:
                rates.append(float((y.internal - y.old.internal).abs().max()) / (dt * scale))
        log.monitors["rate_Y"] = max(rates, default=0.0)
        u_scale = float(self.U.internal.norm(dim=-1).max())
        if not math.isfinite(u_scale):
            log.mark_nonfinite()
        dU = (self.U.internal - self.U.old.internal).norm(dim=-1)
        log.monitors["rate_U"] = float(dU.max()) / (dt * u_scale) if u_scale > 0 else 0.0
        V = self.mesh.V
        u_l2 = float(torch.sqrt((V * self.U.internal.norm(dim=-1) ** 2).sum()))
        log.monitors["rate_U_l2"] = float(torch.sqrt((V * dU**2).sum())) / (dt * u_l2) if u_l2 > 0 else 0.0
        theta_new = self._catalytic_theta()
        log.monitors["rate_theta"] = (float((theta_new - theta_old).abs().max()) / dt
                                      if theta_old is not None and theta_new is not None else 0.0)

    def is_steady(self, tol: float, window: float, keys=("rate_Y", "rate_U", "rate_theta"), start: int = 0) -> bool:
        """直近 window [s] の間のステップで、keys の変化の速さ（既定は rate_Y・rate_U・rate_theta）がすべて
        tol [1/s] 未満だったか。history[start:] だけを見る（窓がそれより長ければ False）。"""
        span = 0.0
        for log in reversed(self.history[start:]):
            if any(not log.monitors.get(k, 0.0) < tol for k in keys):
                return False
            span += log.delta_t
            if span >= window * (1 - 1e-9):
                return True
        return False

    def _timed(self, log: StepLog, key: str, fn, *args, **kwargs):
        t = _time.perf_counter()
        out = fn(*args, **kwargs)
        if self.mesh.device.type == "cuda":
            torch.cuda.synchronize()
        log.timings[key] = log.timings.get(key, 0.0) + _time.perf_counter() - t
        return out

    def _keep_reaction_in_old_time(self) -> None:
        """consistent_splitting のとき、輸送前の化学の結果を Y・T の前の時刻の値にする（``PhysicalModel`` の説明）。"""
        if not self.pm.consistent_splitting:
            return
        for y in self.Y:
            y.store_old_time()
        self.T.store_old_time()

    def _store_old_time(self) -> None:
        self.U.store_old_time()
        self.p.store_old_time()
        self.T.store_old_time()
        for y in self.Y:
            y.store_old_time()
        self.rho_old = self.rho.cells.clone()
        self.rho_old_b = self.rho.bfaces.clone()
        self.phi_old = self.phi.clone()

    def flow_step(self) -> StepLog:
        """組成と被覆率を止めて、流れ（ρ・U・p）だけを 1 時間ステップ進める（定常モードの流れの段階）。"""
        co = self.courant_number()
        self._set_delta_t(co)
        self.time += self.dt
        self.time_index += 1
        self.write_now = self._is_write_time()
        log = StepLog(time=self.time, delta_t=self.dt, courant=co)
        self._store_old_time()
        theta_old = self._catalytic_theta()
        self._timed(log, "properties", self.update_properties)
        self.solve_rho()
        n_outer = self.settings.pimple.n_outer_correctors
        for k in range(n_outer):
            self._momentum_and_pressure(k == n_outer - 1, log)
        if self.pressure_corrector == "of14":
            self.rho = self.psi * self._cellface(self.p)
        if not bool(torch.isfinite(self.T.internal).all()):
            log.mark_nonfinite()
        self._record_change_rates(log, theta_old)
        self.history.append(log)
        return log
