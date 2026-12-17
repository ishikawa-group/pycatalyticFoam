"""計算ごと、連成の各段ごとの終了状態。履歴の数値と停止条件には手を加えない。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pyopenfoam.solvers import SolverPerformance


class NonConvergenceError(RuntimeError):
    """未収束の結果は例外の result からも参照できる。"""

    def __init__(self, result):
        self.result = result
        super().__init__(str(result.convergence))


_INTERRUPTIONS = ("nonfinite", "numerical_error", "chemistry_integration")


def validate_policy(policy, tolerances):
    if not isinstance(tolerances, CheckTolerances):
        raise TypeError("check_tolerances must be a CheckTolerances instance")
    if policy not in ("warn", "raise"):
        raise ValueError("on_nonconvergence must be 'warn' or 'raise'")


@dataclass(frozen=True)
class CheckTolerances:
    """定常の相対収支と分率の絶対誤差。None は精度・ケースに応じた既定値（docs/convergence.md）。"""

    mass: float = 1e-5
    element: float = 1e-5
    energy: float = 5e-3
    fraction: float | None = None
    sum_y: float | None = None
    # 気相の蓄積を含む最終ステップの概算値。単位は kg, kmol, J。
    transient_mass: float | None = None
    transient_element: float | None = None
    transient_energy: float | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if value is None and name not in ("mass", "element", "energy"):
                continue
            if value is None or not 0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and non-negative")


DEFAULT_TOLERANCES = CheckTolerances()


@dataclass(frozen=True)
class Check:
    """符号付きの値。limit があれば絶対値で比較。適用外・参考値は passed=None。"""

    value: float | None
    limit: float | None
    note: str = ""

    @property
    def passed(self) -> bool | None:
        if self.value is None:
            return None
        if not math.isfinite(self.value):
            return False
        return None if self.limit is None else abs(self.value) <= self.limit


def finite_residuals(values):
    return all(math.isfinite(x) for v in values for x in (v if isinstance(v, list) else [v]))


@dataclass
class LinearMiss:
    """1 段の 1 成分の未達。反復番号は段内の外側反復（1 始まり）。"""

    count: int = 0
    first_iteration: int = 0
    last_iteration: int = 0
    max_ratio: float | None = None
    max_ratio_iteration: int | None = None
    final_passed: bool | None = None

    def record(self, iteration, ratio):
        if not self.count:
            self.first_iteration = iteration
        self.count += 1
        self.last_iteration = iteration
        self.final_passed = False
        if ratio is not None and (self.max_ratio is None or ratio > self.max_ratio):
            self.max_ratio, self.max_ratio_iteration = ratio, iteration

    def __str__(self):
        peak = "unknown" if self.max_ratio is None else f"{self.max_ratio:.6g} at {self.max_ratio_iteration}"
        return (f"count={self.count} first={self.first_iteration} last={self.last_iteration} "
                f"max_ratio={peak} final_passed={self.final_passed}")


@dataclass
class Stage:
    name: str
    cycle: int = 0
    iterations: int = 0
    residuals: dict = field(default_factory=dict)
    tolerances: dict = field(default_factory=dict)
    reason: str = "not_reported"
    stop_reason: str = ""
    converged: bool = False
    failed_iteration: int | None = None
    detail: str = ""
    linear_failure: SolverPerformance | None = None
    linear_misses: dict[str, LinearMiss] = field(default_factory=dict)
    allow_linear_recovery: bool = False

    @property
    def interrupted(self):
        return self.reason in _INTERRUPTIONS

    def fail(self, reason, detail="", *, iteration=None):
        # 後の正常な反復で最初の失敗を隠さない。
        if self.failed_iteration is None or (reason in _INTERRUPTIONS and not self.interrupted):
            self.failed_iteration = self.iterations if iteration is None else iteration
            self.reason, self.detail = reason, detail
            self.converged = False

    def _record_miss(self, perf, controls):
        if not math.isfinite(perf.initial_residual) or not math.isfinite(perf.final_residual):
            self.fail("nonfinite", str(perf))
            return
        ratio = None
        if controls is not None:
            target = max(float(controls.get("tolerance", 1e-6)),
                         float(controls.get("relTol", 0.)) * perf.initial_residual)
            if 0 < target < math.inf:
                ratio = perf.final_residual / target
        self.linear_misses.setdefault(perf.field, LinearMiss()).record(self.iterations, ratio)
        # 上限に届く前の打切り、数値破綻、基準不明は後の成功で取り消さない。
        if (not self.allow_linear_recovery or ratio is None or not 1 <= ratio < math.inf
                or getattr(perf, "n_iterations", None) != int(controls.get("maxIter", 1000))
                or getattr(perf, "breakdown", False)):
            self.fail("linear_solver", str(perf))

    def observe(self, log, *, iteration=None):
        self.iterations = self.iterations + 1 if iteration is None else iteration
        self.residuals = {**log.residuals, **{k: v for k, v in log.monitors.items() if k.startswith("rate_")}}
        finite = finite_residuals([log.time, log.delta_t, log.courant, *log.continuity,
                                   *log.residuals.values(), *log.monitors.values()])
        if log.linear_status_missing:
            self.fail("linear_status_missing", "missing field, final residual or solver status")
        if (not finite or log.nonfinite
                or (not log.converged and log.linear_failure is None and not log.linear_status_missing)):
            log.mark_nonfinite()
            self.fail("nonfinite")
        # 同じ回の後の圧力補正の成功や他の成分の成功では回復にしない。
        for name, miss in self.linear_misses.items():
            miss.final_passed = not log._linear[name] if name in log._linear else None
        if log.linear_failure is not None:
            if self.linear_failure is None:
                self.linear_failure = log.linear_failure
            for misses in log._linear.values():
                for perf, controls in misses:
                    self._record_miss(perf, controls)
            if not log._linear:  # 失敗だけが報告され、適用された設定が不明
                self._record_miss(log.linear_failure, None)
        log._linear.clear()

    @property
    def pending_linear_field(self) -> str | None:
        """未達を記録し、直近の外側反復で回復を確認できていない最初の場。"""
        return next((name for name, miss in self.linear_misses.items() if miss.final_passed is not True), None)

    def stop(self, reason, success):
        self.stop_reason = "interrupted" if self.interrupted else reason
        name = self.pending_linear_field
        if self.failed_iteration is None and name is not None:
            self.fail("linear_solver", name, iteration=self.linear_misses[name].last_iteration)
        if self.failed_iteration is None:
            self.reason, self.converged = reason, success

    def __str__(self):
        cycle = f"[{self.cycle}]" if self.cycle else ""
        residuals = " ".join(f"{k}={v:.3g}" if not isinstance(v, list) else f"{k}={v}"
                             for k, v in self.residuals.items())
        failure = f" at {self.failed_iteration} {self.detail}" if self.failed_iteration is not None else ""
        status = f"{self.name}{cycle} {self.reason}{failure}"
        if self.stop_reason and self.stop_reason != self.reason:
            status += f" (stop={self.stop_reason})"
        if self.stop_reason == "simple_iterations":
            status += " (SIMPLE did not converge)"
        elif self.stop_reason == "limiter_switching":
            status += " (convection limiter weights still switching)"
        misses = "".join(f" | linear miss {name} {m}" for name, m in self.linear_misses.items())
        return f"{status} (n={self.iterations}) {residuals}".rstrip() + misses


@dataclass
class Convergence:
    """1 回の計算の記録。各段の残差判定と返却場の点検を区別して保持する。"""

    mode: str = "not_run"
    stages: list[Stage] = field(default_factory=list)
    checks: dict[str, Check] = field(default_factory=dict)
    ranges: dict = field(default_factory=dict)
    balances: dict = field(default_factory=dict)

    def start(self, name, cycle=0, **tolerances):
        stage = Stage(name, cycle, tolerances=tolerances, allow_linear_recovery=self.mode == "steady")
        self.stages.append(stage)
        return stage

    @property
    def failed_stage(self):
        return next((s for s in self.stages if not s.converged), None)

    @property
    def failed_checks(self):
        return [k for k, check in self.checks.items() if check.passed is False]

    @property
    def converged(self) -> bool:
        return bool(self.stages) and self.failed_stage is None and not self.failed_checks

    @property
    def converged_with_warnings(self) -> bool:
        """全段と点検が通り、途中に回復済みの線形未達があった。"""
        return self.converged and any(s.linear_misses for s in self.stages)

    @property
    def reason(self):
        if self.failed_stage:
            return self.failed_stage.reason
        if self.failed_checks:
            return "checks_failed"
        return self.stages[-1].reason if self.stages else "not_run"

    def __str__(self):
        if not self.stages:
            return "not run"
        label = "converged" if self.converged else "not converged"
        if self.converged_with_warnings:
            label = "converged with warnings"
        if self.converged and self.mode in ("transient", "step") and self.reason != "tolerance":
            label = "completed"
        stages = " | ".join(str(s) for s in self.stages)
        bad = ", ".join(f"{k}={self.checks[k].value:.3g}" for k in self.failed_checks)
        return f"{self.mode} {label} | {stages}" + (f" | failed checks {bad}" if bad else "")
