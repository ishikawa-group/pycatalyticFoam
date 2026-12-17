"""定常の内側反復の回復と、未収束のまま残すべき場合。"""

import math
from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam import CatalyticFoam, CheckTolerances, Convergence, NonConvergenceError, defaults
from pycatalyticfoam.cli import main
from pycatalyticfoam.transient import StepLog
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh
from pyopenfoam.solvers import LduAddressing, SolverPerformance, solve_ldu_batched

from ._cases import CASE, LEGACY_SIMPLE, plug_flow

CONTROLS = {"tolerance": 1e-9, "relTol": 0.1, "maxIter": 10}


def solve(name, final=0.0, *, initial=1.0, iterations=10):
    target = max(1e-9, 0.1 * initial)
    return SolverPerformance("PCG", name, initial, final, iterations, final < target)


def observe(stage, *perfs):
    log = StepLog(0., 1., 0.)
    log.check_linear(perfs, CONTROLS)
    stage.observe(log)


@pytest.fixture
def pressure_limit(tmp_path, monkeypatch):
    """第1反復の p だけ、本物の PCG を1回で打ち切る。"""
    text = (CASE / "system/blockMeshDict").read_text()
    text = text.replace("(15 1 20)", "(2 1 2)").replace("(75 1 20)", "(6 1 2)")
    solver = plug_flow(tmp_path, "limit", mesh=block_fv_mesh(parse_foam_text(text)), upwind=True)
    solver.set_physics(heterogeneous_reactions=False)
    controls = solver._solver_controls
    first = True

    def limit(name, final):
        nonlocal first
        settings = controls(name, final)
        if name == "p" and first:
            first = False
            return dict(settings, maxIter=1)
        return settings

    monkeypatch.setattr(solver, "_solver_controls", limit)
    return solver


def test_recovery_returns_result_even_with_raise(pressure_limit):
    # 実際に使う前処理を明記し、DIC/DILU 代用の初回警告に件数が左右されないようにする。
    for name in ("U", "p"):
        pressure_limit.settings.fv_solution["solvers"][name]["preconditioner"] = "Jacobi"
    with pytest.warns(UserWarning, match="converged with warnings") as warnings:
        result = pressure_limit.run_steady(**LEGACY_SIMPLE, write=False, on_nonconvergence="raise")
    report = result.convergence
    assert result.converged and report.converged_with_warnings and report.failed_stage is None
    assert len(warnings) == 1 and str(warnings[0].message) == str(result)
    stage, = report.stages
    assert stage.reason == stage.stop_reason == "tolerance" and stage.failed_iteration is None
    assert stage.linear_failure.n_iterations == 1
    miss = stage.linear_misses["p"]
    assert miss.count == miss.first_iteration == miss.last_iteration == miss.max_ratio_iteration == 1
    assert miss.final_passed and miss.max_ratio > 1
    assert "linear miss p count=1" in str(result) and "final_passed=True" in str(result)
    again = pressure_limit.run_steady(**LEGACY_SIMPLE, write=False)
    assert again.converged and not again.convergence.converged_with_warnings
    assert report.converged_with_warnings


def test_recovery_cli_success(pressure_limit, monkeypatch, capsys):
    # CLI には SIMPLE の許容値を個別に指定する引数がない。
    monkeypatch.setattr(defaults, "_ACTIVE", defaults._CURRENT)
    monkeypatch.setattr(CatalyticFoam, "from_openfoam", lambda *a, **kw: pressure_limit)
    with pytest.warns(UserWarning, match="linear miss p"):
        assert main(["run", str(CASE), "--steady", "--flow-solver", "simple", "--no-write"]) == 0
    assert "exit code 0" in capsys.readouterr().out


def test_recovery_cannot_override_failed_checks(pressure_limit):
    with pytest.raises(NonConvergenceError) as err:
        pressure_limit.run_steady(**LEGACY_SIMPLE, write=False, on_nonconvergence="raise",
                                  check_tolerances=CheckTolerances(mass=0.))
    report = err.value.result.convergence
    assert not report.converged_with_warnings and report.reason == "checks_failed"
    assert report.stages[0].linear_misses["p"].final_passed


def test_summary_per_species_and_stage():
    report = Convergence("steady")
    stage = report.start("chemistry")
    observe(stage, solve("H2", 0.2), solve("O2", 4e-9, initial=1e-10))
    observe(stage, solve("H2"), solve("O2"))
    observe(stage, solve("H2", 0.6), solve("O2"))
    observe(stage, solve("H2", 0.3), solve("O2"))
    observe(stage, solve("H2"), solve("O2"))
    stage.stop("tolerance", True)
    h, o = stage.linear_misses["H2"], stage.linear_misses["O2"]
    assert (h.count, h.first_iteration, h.last_iteration, h.max_ratio_iteration) == (3, 1, 4, 3)
    assert h.max_ratio == 0.6 / 0.1 and h.final_passed
    assert o.count == 1 and o.max_ratio == 4 and o.final_passed
    assert report.converged_with_warnings
    second = report.start("chemistry", cycle=1)
    observe(second, solve("H2"))
    second.stop("tolerance", True)
    assert not second.linear_misses and report.converged_with_warnings
    report.start("coupling").stop("coupling_cycles", False)
    assert not report.converged_with_warnings and report.reason == "coupling_cycles"


def test_final_miss_even_if_later_corrector_and_next_cycle_pass():
    report = Convergence("steady")
    stage = report.start("simple")
    observe(stage, solve("p", 0.2))
    observe(stage, solve("p"))
    log = StepLog(0., 1., 0.)
    log.check_linear([solve("p", 0.3)], CONTROLS)
    log.check_linear([solve("p")], CONTROLS)
    stage.observe(log)
    stage.stop("tolerance", True)
    again = report.start("simple", cycle=1)
    observe(again, solve("p"))
    again.stop("tolerance", True)
    assert not report.converged and report.failed_stage is stage
    assert stage.reason == "linear_solver" and stage.stop_reason == "tolerance"
    assert stage.failed_iteration == 3 and stage.linear_misses["p"].final_passed is False


def test_other_velocity_component_is_not_recovery():
    report = Convergence("steady")
    stage = report.start("flow")
    observe(stage, solve("Ux", 0.2))
    observe(stage, solve("Uy"))
    stage.stop("tolerance", True)
    assert not report.converged and stage.linear_misses["Ux"].final_passed is None


@pytest.mark.parametrize("reason", ["max_iterations", "limiter_switching", "coverage_integration"])
def test_outer_failure_despite_recovery(reason):
    report = Convergence("steady")
    stage = report.start("chemistry")
    observe(stage, solve("H2", 0.2))
    if reason == "coverage_integration":
        stage.fail(reason)
    observe(stage, solve("H2"))
    ok = reason == "coverage_integration"
    stage.stop("tolerance" if ok else reason, ok)
    assert not report.converged and report.reason == reason


@pytest.mark.parametrize("bad,reason", [
    (SimpleNamespace(initial_residual=1.), "linear_status_missing"),
    (solve("O2", math.nan), "nonfinite"),
    (solve("O2", math.inf), "nonfinite"),
    (solve("O2", 0.2, iterations=9), "linear_solver"),
])
def test_failure_hidden_behind_first_miss_is_not_recoverable(bad, reason):
    report = Convergence("steady")
    stage = report.start("chemistry")
    observe(stage, solve("H2", 0.2), bad)
    observe(stage, solve("H2"), solve("O2"))
    stage.stop("tolerance", True)
    assert not report.converged and not report.converged_with_warnings
    assert stage.reason == reason and stage.failed_iteration == 1


def test_breakdown_on_last_allowed_batched_iteration():
    # 1 系目は初期収束。2 系目の内積はアンダーフローし、safe が偽になる。
    empty = torch.empty(0, dtype=torch.long)
    addr = LduAddressing(empty, empty, 1)
    b = torch.tensor([[0.], [1e-170]], dtype=torch.float64)
    off = b.new_empty((2, 0))
    controls = {"batchedSystems": "active", "maxIter": 1, "tolerance": 1e-165}
    _, perfs = solve_ldu_batched(addr, torch.ones_like(b), off, off, b, torch.zeros_like(b),
                                 controls, ["H2", "O2"])
    assert perfs[0].converged and not perfs[0].breakdown
    assert perfs[1].n_iterations == 1 and perfs[1].breakdown
    report = Convergence("steady")
    stage = report.start("chemistry")
    log = StepLog(0., 1., 0.)
    log.check_linear(perfs, controls)
    stage.observe(log)
    observe(stage, solve("H2"), solve("O2"))
    stage.stop("tolerance", True)
    assert not report.converged and stage.reason == "linear_solver"


@pytest.mark.parametrize("mode", ["transient", "step"])
def test_nonsteady_modes_remain_strict(mode):
    report = Convergence(mode)
    stage = report.start(mode)
    observe(stage, solve("p", 0.2))
    observe(stage, solve("p"))
    stage.stop("end_time" if mode == "transient" else "step_completed", True)
    assert not report.converged and not report.converged_with_warnings
    assert report.reason == "linear_solver" and stage.failed_iteration == 1


def test_transient_run_keeps_real_first_step_failure(pressure_limit):
    with pytest.warns(UserWarning, match="linear_solver"):
        result = pressure_limit.run(max_steps=2, write=False)
    stage, = result.convergence.stages
    assert stage.stop_reason == "max_steps" and stage.reason == "linear_solver"
    assert stage.linear_misses["p"].final_passed and stage.failed_iteration == 1
    assert not result.converged and not result.convergence.converged_with_warnings


def test_nonfinite_field_is_not_hidden_by_linear_miss():
    report = Convergence("steady")
    stage = report.start("flow")
    log = StepLog(0., 1., 0.)
    log.check_linear([solve("p", 0.2)], CONTROLS)
    log.mark_nonfinite()
    stage.observe(log)
    assert stage.interrupted and report.reason == "nonfinite"


@pytest.mark.parametrize("limit", [1, 3])
def test_simple_waits_for_last_pressure_solve(pressure_limit, limit):
    # 外側だけなら初回に止まる。PCG は初回だけ上限に当たる。
    report = Convergence("steady")
    stage = report.start("simple")
    n = pressure_limit._simple_flow(2., limit, True, None, None, "flow", stage=stage)
    assert n == stage.iterations == min(2, limit)
    assert stage.linear_misses["p"].count == 1
    if limit == 1:
        assert stage.reason == "linear_solver" and stage.stop_reason == "simple_iterations"
        assert not report.converged
    else:
        assert stage.reason == "tolerance" and report.converged_with_warnings


@pytest.mark.parametrize("limit", [1, 3])
def test_chemistry_waits_for_last_linear_solve(pressure_limit, monkeypatch, limit):
    s = pressure_limit
    s.set_physics(heterogeneous_reactions=True)
    original = s.solve_species
    count = 0

    def transport(final, log, **kw):
        nonlocal count
        count += 1
        flux = original(final, log, **kw)
        log.check_linear([solve("O2", 0.2 if count == 1 else 0.)], CONTROLS)
        return flux

    monkeypatch.setattr(s, "solve_species", transport)
    report = Convergence("steady")
    stage = report.start("chemistry")
    logs = s.solve_steady(_stage=stage, max_iterations=limit, tol=1e6, surface_tol=1e6)
    assert len(logs) == count == min(2, limit)
    assert stage.reason == ("linear_solver" if limit == 1 else "tolerance")
    assert report.converged is (limit > 1)
