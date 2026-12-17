"""終了状態は数値解、途中の警告、最後の反復だけから推測しない。"""

import math
import shutil
from types import SimpleNamespace

import pytest

from pycatalyticfoam import CheckTolerances, NonConvergenceError
from pycatalyticfoam.cli import main
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke.ode import IntegrationError

from ._cases import CASE, LEGACY_SIMPLE, plug_flow


@pytest.fixture
def reactor(tmp_path):
    text = (CASE / "system/blockMeshDict").read_text()
    text = text.replace("(15 1 20)", "(2 1 2)").replace("(75 1 20)", "(6 1 2)")
    return plug_flow(tmp_path, "run", mesh=block_fv_mesh(parse_foam_text(text)), upwind=True)


@pytest.fixture
def inert(reactor):
    reactor.set_physics(heterogeneous_reactions=False)
    return reactor


def test_simple_last_iteration_counts_and_reports_are_per_run(inert):
    assert not inert.result().converged
    with pytest.warns(UserWarning, match="did not converge"):
        failed = inert.run_steady(**LEGACY_SIMPLE, simple_iterations=1, write=False)
    st = failed.convergence.failed_stage
    assert st.name == "simple" and st.iterations == 1
    assert st.residuals == inert.history[-1].residuals
    ok = inert.run_steady(**LEGACY_SIMPLE, write=False, on_nonconvergence="raise")
    assert ok.converged and ok.convergence.reason == "tolerance"
    assert len(inert.history) == ok.convergence.stages[0].iterations + 1
    assert "simple_iterations" in str(failed) and not failed.converged
    assert ok.checks["mass"].passed and ok.checks["element.H"].passed
    assert ok.checks["energy"].passed is None and ok.checks["element.C"].passed is None
    assert ok.convergence.balances["inventory"] == ok.inventory()
    last = inert.run_steady(**LEGACY_SIMPLE, simple_iterations=1, write=False)
    assert last.converged and last.convergence.stages[0].iterations == 1


def test_coupling_limit_is_independent_of_inner_solves(reactor):
    with pytest.warns(UserWarning, match="coupling_cycles"):
        r = reactor.run_steady(**LEGACY_SIMPLE, coupling_tol=0, coupling_cycles=1, write=False)
    *inner, coupling = r.convergence.stages
    assert [s.name for s in inner] == ["simple", "chemistry"] * 2
    assert all(s.converged for s in inner)
    assert coupling.name == "coupling" and coupling.iterations == 1
    assert coupling.residuals["change"] > 0 and not r.converged
    assert r.convergence.reason == "coupling_cycles"


def test_chemistry_limit_returns_result_on_exception(reactor):
    with pytest.raises(NonConvergenceError) as err:
        reactor.run_steady(**LEGACY_SIMPLE, max_iterations=1, coupling_cycles=0,
                           on_nonconvergence="raise", write=True)
    r = err.value.result
    assert not r.converged and r.convergence.reason == "max_iterations"
    flow, chem = r.convergence.stages
    assert flow.converged and chem.iterations == 1
    assert chem.residuals["Yi"] == reactor.steady_history[-1].residual
    assert chem.residuals["surface"] == reactor.steady_history[-1].surface_residual
    assert (reactor.output_dir / reactor.time_name() / "phi").is_file()


def test_frozen_residual_is_insufficient(reactor):
    with pytest.warns(UserWarning, match="weights still switching"):
        reactor.solve_steady(limiter_strategy="freeze", freeze_limiter_after=1, max_refreshes=0,
                             max_iterations=100)
    stage = reactor.result().convergence.failed_stage
    assert stage.reason == "limiter_switching"
    assert all(v < stage.tolerances[k] for k, v in stage.residuals.items())


def test_initial_and_coupling_flow_limits_survive_later_success(reactor):
    with pytest.warns(UserWarning, match="coupling_flow_steps"):
        r = reactor.run_steady(max_steps=1, coupling_cycles=1, coupling_flow_steps=1, flow_window=1.,
                               coupling_tol=1e6, max_iterations=1, write=False,
                               flow_solver="transient", limiter_strategy="freeze")
    flow, _, again, _, coupling = r.convergence.stages
    assert coupling.converged and not r.converged
    assert flow.reason == "max_steps" and again.reason == "coupling_flow_steps"
    assert "rate_U_l2" in again.residuals and again.cycle == 1


def test_transient_window_and_inventory(inert):
    inert.set_physics(energy_equation=True)
    before = inert.result().inventory()
    options = {
        "write": False, "steady_tol": 1e30, "steady_window": 2 * inert.dt, "max_steps": 1,
    }
    with pytest.warns(UserWarning, match="max_steps"):
        r = inert.run(**options)
    assert not r.converged
    assert r.checks["energy"].passed is None
    for key, check, net in [("mass", "mass", r.mass_balance()["net"]),
                            ("H", "element.H", r.element_balance()["H"]["imbalance"]),
                            ("enthalpy", "energy", r.energy_balance()["imbalance"])]:
        change = r.inventory()[key] - before[key]
        assert r.convergence.balances["inventory_change"][key] == change
        assert r.checks[check].value == change + inert.dt * net
    # 窓が埋まるステップと上限が一致する。
    r = inert.run(**options)
    assert r.converged and r.convergence.reason == "tolerance"
    with pytest.raises(NonConvergenceError) as err:
        inert.run(write=False, steady_tol=0., end_time=inert.time + inert.dt, on_nonconvergence="raise")
    assert err.value.result.convergence.reason == "end_time"


def test_failed_pressure_solve_not_masked_by_later_corrector(inert):
    inert.settings.fv_solution["solvers"]["p"]["maxIter"] = 0
    with pytest.warns(UserWarning, match="linear_solver"):
        log = inert.step()
    assert not log.converged
    failure = inert.result().convergence.failed_stage.linear_failure
    assert failure.field == "p" and failure.n_iterations == 0
    assert failure.final_residual == log.residuals["p"][0] > 0


def test_initial_residual_alone_is_not_success(inert, monkeypatch):
    solve = FvMatrix.solve

    def observe(matrix, *args, **kwargs):
        perfs = solve(matrix, *args, **kwargs)
        if matrix.psi.name == inert.p.name:  # 圧力行列の未知数は差圧の場
            return [SimpleNamespace(initial_residual=perfs[0].initial_residual)]
        return perfs

    monkeypatch.setattr(FvMatrix, "solve", observe)
    with pytest.warns(UserWarning, match="linear_status_missing"):
        r = inert.run(max_steps=1, write=False)
    stage = r.convergence.failed_stage
    log = inert.history[-1]
    assert log.linear_status_missing and not log.converged and not r.converged
    assert stage.reason == "linear_status_missing" and stage.failed_iteration == 1
    assert stage.stop_reason == "max_steps" and "stop=max_steps" in str(r)
    assert stage.residuals["p"] == log.residuals["p"]
    assert stage.linear_failure is None  # 未報告の最終残差や反復数を合成しない


@pytest.mark.parametrize("batched", [False, True])
def test_failed_species_solve(inert, batched):
    inert.batched_species = batched
    # 整合拡散の入口検査を満たし、線形解の上限だけで失敗させる。
    inert.Y[0].internal[0] += .001
    inert.Y[inert.inert_index].internal[0] -= .001
    inert.settings.fv_solution["solvers"]["YiFinal"]["maxIter"] = 0
    with pytest.raises(NonConvergenceError) as err:
        inert.step(on_nonconvergence="raise")
    assert err.value.result.convergence.failed_stage.linear_failure.field == inert.species[0]


def test_integration_failure_keeps_partial_result_and_stops(reactor, monkeypatch):
    def fail(*args, density_change):
        raise IntegrationError("test integrator")

    monkeypatch.setattr(reactor, "chemistry", fail)
    with pytest.warns(UserWarning, match="test integrator"):
        r = reactor.run(write=False, max_steps=2)
    assert r.convergence.reason == "chemistry_integration" and not r.converged
    assert not reactor.history and reactor.time_index == 1
    assert r.checks["mass"].value is None


def test_invalid_fields_and_custom_tolerance(inert):
    def out_of_range(s):
        s.Y[0].internal[0] = -0.01
        s.theta[0].patch_field("reactingWall").value[0] = 1.01

    with pytest.warns(UserWarning, match="failed checks"):
        r = inert.run(max_steps=1, write=False, callback=out_of_range,
                      check_tolerances=CheckTolerances(fraction=1e-4))
    assert r.convergence.reason == "checks_failed"
    assert {"Y", "theta", "sum_Y"} <= set(r.convergence.failed_checks)
    assert r.checks["Y"].limit == 1e-4 and r.convergence.ranges["Y"][0] == -0.01
    with pytest.raises(ValueError, match="mass"):
        CheckTolerances(mass=math.nan)


def test_nonfinite_cannot_pass_even_without_a_steady_target(inert):
    def nan(s):
        s.T.internal[0] = math.nan

    with pytest.warns(UserWarning, match="finite"):
        r = inert.run(write=False, max_steps=1, callback=nan)
    assert not r.converged and not r.checks["finite"].passed
    inert.history[-1].monitors["rate_U"] = math.nan
    assert not inert.is_steady(1e30, inert.dt)


def test_bad_policy_is_rejected_before_solving(inert):
    for method in (inert.run, inert.run_steady, inert.step):
        with pytest.raises(ValueError, match="on_nonconvergence"):
            method(on_nonconvergence="ignore")
    assert not inert.history


def test_cli_exit_and_write(tmp_path, capsys):
    case = tmp_path / "case"
    shutil.copytree(CASE, case)
    args = ["run", str(case), "--device", "cpu", "--max-steps", "1"]
    assert main([*args, "--no-write"]) == 0
    assert "exit code 0" in capsys.readouterr().out
    with pytest.warns(UserWarning, match="max_steps"):
        assert main([*args, "--steady-tol", "1e-9", "--vtk", str(tmp_path / "vtk")]) == 3
    assert "exit code 3" in capsys.readouterr().out
    assert any(p.parent.name != "0" for p in case.glob("*/phi"))
    assert any((tmp_path / "vtk").glob("*.vtu"))
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0 and "3 not converged" in capsys.readouterr().out


def test_steady_balance_threshold_can_reject_a_converged_flow(inert):
    with pytest.raises(NonConvergenceError) as err:
        inert.run_steady(**LEGACY_SIMPLE, write=False, on_nonconvergence="raise",
                         check_tolerances=CheckTolerances(mass=0.))
    r = err.value.result
    assert r.convergence.stages[0].converged
    assert not r.checks["mass"].passed and not r.converged
    assert r.checks["mass"].value == r.mass_balance()["net"] / -r.mass_balance()["inlet"]


def test_surface_integrator_failure_is_not_lost(reactor, monkeypatch):
    def fail(*args, **kwargs):
        raise IntegrationError("test coverage failure")

    monkeypatch.setattr("pycatalyticfoam.steady.solve_batch", fail)
    with pytest.warns(UserWarning, match="coverage_integration"):
        reactor.solve_steady(max_iterations=1)
    failure = reactor.result().convergence.failed_stage
    assert failure.failed_iteration == 1
    assert failure.detail == "test coverage failure"


def test_summary_includes_both_failure_and_stopping_reason():
    from pycatalyticfoam import Convergence

    report = Convergence("steady")
    stage = report.start("chemistry")
    stage.iterations = 2
    stage.fail("linear_solver", "O2")
    stage.iterations = 5
    stage.stop("limiter_switching", False)
    assert "linear_solver at 2" in str(report)
    assert "weights still switching" in str(report)
    assert not report.converged
