"""定常の既定表、明示指定、上書きが有効な範囲の検証。"""

import copy
import math
import warnings

import pytest
import torch

from pycatalyticfoam import CatalyticFoam, NonConvergenceError, defaults
from pycatalyticfoam.cli import main
from pycatalyticfoam.steady import _limiter_options, solve_steady
from pyopenfoam.foamfile import parse_foam_text, read_foam_file
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.meshgen import block_fv_mesh
from pyopenfoam.solvers import SolverPerformance

from ._cases import CASE, plug_flow


@pytest.fixture
def target(monkeypatch):
    monkeypatch.setattr(defaults, "_ACTIVE", defaults._TARGET)


@pytest.fixture
def reactor(tmp_path):
    text = (CASE / "system/blockMeshDict").read_text()
    text = text.replace("(15 1 20)", "(2 1 2)").replace("(75 1 20)", "(6 1 2)")
    return plug_flow(tmp_path, "defaults", mesh=block_fv_mesh(parse_foam_text(text)))


@pytest.mark.parametrize("strategy", ["freeze", "deferred", "balanced"])
def test_current_and_target_transport(monkeypatch, strategy):
    monkeypatch.setattr(defaults, "_ACTIVE", defaults._CURRENT)
    assert _limiter_options(strategy, None, None) == (strategy, 0., False)
    assert not defaults._ACTIVE.transport(strategy).consistent_diffusion
    monkeypatch.setattr(defaults, "_ACTIVE", defaults._TARGET)
    balanced = strategy == "balanced"
    assert _limiter_options(strategy, None, None) == (strategy, 0.5 if balanced else 0., balanced)
    assert defaults._ACTIVE.transport(strategy).consistent_diffusion is balanced
    assert _limiter_options(strategy, 0., False) == (strategy, 0., False)


@pytest.mark.parametrize("name,value", [("diffusion_damping", 0.5), ("squared_steady_ser", True)])
def test_explicit_freeze_still_rejects_deferred_options(target, reactor, name, value):
    opts = {"limiter_strategy": "freeze", name: value}
    with pytest.raises(ValueError, match=name):
        reactor.run_steady(**opts)
    assert not reactor.history
    with pytest.raises(ValueError, match=name):
        solve_steady(None, **opts)


def test_current_default_flow_and_limiter(reactor, monkeypatch):
    monkeypatch.setattr(defaults, "_ACTIVE", defaults._CURRENT)
    s = reactor
    seen = []

    def chemistry(**kw):
        seen.append((kw["limiter_strategy"], kw["diffusion_damping"], kw["squared_steady_ser"],
                     s.consistent_diffusion))
        return []

    monkeypatch.setattr(s, "solve_steady", chemistry)
    for opts in ({}, {"limiter_strategy": "balanced"}):
        with pytest.warns(UserWarning, match="not converged"):
            result = s.run_steady(**opts, max_steps=1, coupling_cycles=0, write=False)
        assert result.convergence.stages[0].name == "flow"
    assert seen == [("freeze", 0., False, False), ("balanced", 0., False, False)]


@pytest.mark.parametrize("table,requested,expected", [
    (defaults._CURRENT, None, (1e-5, 1e-6)),
    (defaults._CURRENT, 1e-8, (1e-5, 1e-8)),
    (defaults._TARGET, 1e-6, (1e-6, 1e-6)),
    (defaults._TARGET, None, (1e-6, 1e-9)),
])
def test_simple_scope_with_shared_dictionary_entries(reactor, monkeypatch, capsys, table, requested, expected):
    monkeypatch.setattr(defaults, "_ACTIVE", table)
    s = reactor
    solvers = s.settings.fv_solution["solvers"]
    solvers["p"]["tolerance"] = 1e-6  # 上限を適用できる入力を用意する
    for name in ("p", "U"):
        solvers[f'"({name}|{name}Final)"'] = solvers.pop(name)
        del solvers[name + "Final"]
    before = copy.deepcopy(solvers)

    def flow(tol, *args, **kw):
        assert (tol, s._solver_controls("p", False)["tolerance"]) == expected
        assert s._solver_controls("U", False)["tolerance"] == min(expected[1], 1e-7)
        for field in ("p", "U"):
            assert s._solver_controls(field, True) == before.lookup(field + "Final")
        raise RuntimeError("interrupted flow")

    monkeypatch.setattr(s, "_simple_flow", flow)
    with pytest.raises(RuntimeError, match="interrupted flow"):
        s.run_steady(flow_solver="simple", simple_linear_tol=requested)
    assert capsys.readouterr().out == ""
    assert s.settings.fv_solution["solvers"] is solvers and solvers == before
    assert not s.consistent_diffusion


def test_target_scope_includes_coupling_and_finish_but_not_next_run_or_step(target, reactor, monkeypatch,
                                                                           capsys):
    s = reactor
    s.verbose = True
    solvers = s.settings.fv_solution["solvers"]
    solvers["p"]["tolerance"] = 1e-6
    before = copy.deepcopy(solvers)
    div = s.settings.fv_schemes["divSchemes"]
    # 上書きと復元は既定と異なる入力で検査する。Jc は入力のまま。
    div["div(phi,Yi_h)"] = ["Gauss", "limitedLinear01", 1]
    for key in ("grad(p)", "grad(U)"):
        s.settings.fv_schemes["gradSchemes"][key] = ["Gauss", "upwind", "phi"]
    original = div["div(Jc,Yi)"]
    simple, chem, finish, species = s._simple_flow, s.solve_steady, s._finish, s.solve_species
    calls = []

    def flow(tol, *args, **kw):
        assert tol == 1e-6 and s.consistent_diffusion
        assert s.schemes.div("div(Jc,Yi)").name == "linear"
        expected = copy.deepcopy(before)
        for field in ("p", "U"):
            expected[field]["tolerance"] = 1e-9
        assert s.settings.fv_solution["solvers"] == expected
        calls.append("flow")
        return simple(tol, *args, **kw)

    def chemistry(**kw):
        assert s.consistent_diffusion and s.settings.fv_solution["solvers"] is solvers
        assert kw["limiter_strategy"] == "balanced"
        assert kw["diffusion_damping"] == .5 and kw["squared_steady_ser"] is True
        calls.append("chemistry")
        return chem(**kw)

    def check_finish(*args):
        assert s.consistent_diffusion is (s.convergence.mode in ("steady", "transient"))
        calls.append(s.convergence.mode)
        return finish(*args)

    def check_species(*args, **kw):
        if s.convergence.mode == "steady":
            assert s.consistent_diffusion and kw["diffusion_damping"] == .5
        else:
            assert s.consistent_diffusion is (kw.get("species_limiter") == "balanced")
            calls.append("transport")
        return species(*args, **kw)

    monkeypatch.setattr(s, "_simple_flow", flow)
    monkeypatch.setattr(s, "solve_steady", chemistry)
    monkeypatch.setattr(s, "_finish", check_finish)
    monkeypatch.setattr(s, "solve_species", check_species)
    with pytest.warns(UserWarning, match="not converged"):
        s.run_steady(simple_iterations=1, max_iterations=1, coupling_cycles=1, write=False)
    assert calls == ["flow", "chemistry", "flow", "chemistry", "steady"]
    assert solvers == before and s.settings.fv_solution["solvers"] is solvers
    assert div["div(Jc,Yi)"] is original and not s.consistent_diffusion
    log = capsys.readouterr().out
    for key in ("div(phi,Yi_h)", "solvers.p.tolerance", "solvers.U.tolerance",
                "grad(p)", "grad(U)"):
        assert log.count(key) == 1
    assert 'limitedLinear01 1 -> balanced (van Albada) (restore with limiter_strategy="freeze")' in log
    assert "1e-06 -> 1e-09 (restore with simple_linear_tol=1e-06)" in log
    assert "div(Jc,Yi)" not in log
    s.set_physics(heterogeneous_reactions=False)
    s.run(end_time=s.time + s.dt * 3, max_steps=2, write=False, limiter_strategy="balanced")
    assert calls[-3:] == ["transport", "transport", "transient"]
    assert capsys.readouterr().out.count("div(phi,Yi_h)") == 1
    s.step(limiter_strategy=None)
    assert calls[-2:] == ["transport", "step"]


@pytest.mark.parametrize("enabled,strategy", [(False, "balanced"), (True, "freeze")])
def test_explicit_diffusion_and_case_scheme_win(target, enabled, strategy, monkeypatch):
    s = CatalyticFoam.from_openfoam(CASE, consistent_diffusion=enabled, verbose=False)
    s.settings.fv_solution["solvers"]["p"]["tolerance"] = 1e-6
    s.settings.fv_schemes["divSchemes"]["div(Jc,Yi)"] = ["Gauss", "limitedLinear01", 1]

    def flow(tol, *args, **kw):
        assert tol == 2e-5 and s.consistent_diffusion is enabled
        assert s.schemes.div("div(Jc,Yi)").name == "limitedLinear01"
        assert s._solver_controls("p", False)["tolerance"] == 2e-8
        raise RuntimeError("interrupted flow")

    monkeypatch.setattr(s, "_simple_flow", flow)
    with pytest.raises(RuntimeError, match="interrupted flow"):
        s.run_steady(simple_tol=2e-5, simple_linear_tol=2e-8, limiter_strategy=strategy)
    assert s.consistent_diffusion is enabled
    assert s._solver_controls("p", False)["tolerance"] == 1e-6


def test_explicit_transport_and_schemes_win_during_transient_flow(target, reactor, monkeypatch):
    s = reactor
    div = s.settings.fv_schemes["divSchemes"]
    custom = div["div(Jc,Yi)"] = ["Gauss", "upwind"]
    observed = []

    def flow(*args):
        assert s.consistent_diffusion and div["div(Jc,Yi)"] is custom
        assert s._solver_controls("p", False)["tolerance"] == 1e-9
        observed.append("flow")

    def chemistry(**kw):
        assert s.consistent_diffusion and div["div(Jc,Yi)"] is custom
        assert kw["diffusion_damping"] == 0. and kw["squared_steady_ser"] is False
        raise RuntimeError("interrupted chemistry")

    monkeypatch.setattr(s, "_march", flow)
    monkeypatch.setattr(s, "solve_steady", chemistry)
    with pytest.raises(RuntimeError, match="interrupted chemistry"):
        s.run_steady(flow_solver="transient", diffusion_damping=0., squared_steady_ser=False)
    assert observed == ["flow"]
    assert s.mode == "transient" and not s.consistent_diffusion and div["div(Jc,Yi)"] is custom


def test_automatic_diffusion_is_restored_on_nonconvergence(target, reactor):
    s = reactor
    before = copy.deepcopy(s.settings.fv_schemes)
    with pytest.raises(NonConvergenceError):
        s.run_steady(simple_iterations=1, max_iterations=1, coupling_cycles=0, write=False,
                     on_nonconvergence="raise")
    assert s.mode == "transient" and not s.consistent_diffusion
    assert s.settings.fv_schemes == before


def test_linear_miss_uses_capped_tolerance_and_never_loosens(target, reactor, monkeypatch, capsys):
    s = reactor
    s.set_physics(heterogeneous_reactions=False)
    s.verbose = True
    solvers = s.settings.fv_solution["solvers"]
    solvers["p"]["tolerance"] = 1e-6
    solvers["U"]["tolerance"] = 1e-11
    before = copy.deepcopy(solvers)
    solve = FvMatrix.solve

    def observe(eqn, controls):
        if eqn.psi.name == s.p.name:  # SIMPLE は差圧の場を解く
            assert controls["tolerance"] == 1e-9
            return [SolverPerformance("PCG", "p", 1e-10, 4e-9, 1000, False)]
        assert eqn.psi is s.U and controls["tolerance"] == 1e-11
        return solve(eqn, controls)

    monkeypatch.setattr(FvMatrix, "solve", observe)
    with pytest.warns(UserWarning, match="linear miss p"):
        result = s.run_steady(limiter_strategy="freeze", simple_iterations=1, write=False)
    assert result.convergence.stages[0].linear_misses["p"].max_ratio == 4.
    assert s.settings.fv_solution["solvers"] == before
    log = capsys.readouterr().out
    assert "solvers.p.tolerance" in log and "solvers.U.tolerance" not in log
    assert "consistent_diffusion" not in log


@pytest.mark.parametrize("value", [-1., 0., math.nan, math.inf])
def test_invalid_simple_linear_tol(value):
    with pytest.raises(ValueError, match="simple_linear_tol"):
        CatalyticFoam.run_steady(None, simple_linear_tol=value)


@pytest.mark.parametrize("args,expected", [([], "simple"), (["--flow-solver", "transient"], "flow")])
def test_cli_delegates_to_table_unless_explicit(target, reactor, monkeypatch, args, expected):
    reactor.set_physics(heterogeneous_reactions=False)
    monkeypatch.setattr(CatalyticFoam, "from_openfoam", lambda *a, **kw: reactor)
    with pytest.warns(UserWarning, match="not converged"):
        code = main(["run", str(CASE), "--steady", "--simple-iterations", "1",
                     "--max-steps", "1", "--no-write", *args])
    assert code == 3 and reactor.convergence.stages[0].name == expected


def test_release_defaults():
    assert defaults._ACTIVE is defaults._TARGET
    assert _limiter_options(None, None, None) == ("balanced", 0.5, True)


@pytest.mark.parametrize("table,gas,mass", [
    (defaults._TARGET, "analytic", True),
    (defaults._CURRENT, "mass_action", False),
])
def test_call_time_defaults_and_overrides(reactor, monkeypatch, table, gas, mass):
    from pycatalyticfoam import steady

    # 同じインスタンスで表を切り替えても、呼び出し時に解決する。
    monkeypatch.setattr(defaults, "_ACTIVE", table)
    seen = []

    def jacobian(mode, **kwargs):
        seen.append(mode)
        raise RuntimeError("observed Jacobian")

    monkeypatch.setattr(steady, "GasJacobian", jacobian)
    other = "mass_action" if gas == "analytic" else "analytic"
    for opts in ({}, {"gas_jacobian": None}, {"gas_jacobian": other}):
        with pytest.raises(RuntimeError, match="observed Jacobian"):
            reactor.solve_steady(**opts)
    assert seen == [gas, gas, other]

    for opts, expected in [({}, mass), ({"couple_surface_mass": not mass}, not mass),
                           ({"couple_surface_mass": None}, mass)]:
        reactor.run(write=False, max_steps=1, **opts)
        assert ("surface_gas_mass" in reactor.history[-1].monitors) is expected
        assert ("surface_gas_mass" in reactor.step(**opts).monitors) is expected


def test_simple_preserves_small_pressure_differences(reactor):
    # 16 セル、約 1e5 Pa に対して圧損は 0.011 Pa。絶対圧で解くと小さい速度成分が停滞する。
    s = reactor
    s.set_physics(heterogeneous_reactions=False)
    p = s.p
    result = s.run_steady(write=False, simple_iterations=500)
    assert result.converged
    assert max(s.history[-1].residuals.values()) < 1e-6
    assert s.p is p and (p.patch_field("outlet").value == 101325.).all()
    assert 0 < result.pressure_drop() < 0.02
    torch.testing.assert_close(s.rho.cells, s.psi.cells * p.internal, rtol=0, atol=0)


@pytest.mark.parametrize("config,reason", [
    ("disabled", None), ("zero", None), ("no_wall", None),
    ("multiple", "one active catalyst group"), ("of9", "of9"),
    ("outer", "nOuterCorrectors"), ("pressure", "pressure correction"),
    ("TransportReaction", "TransportReactionMomentum"), ("ReactionTransport", "TransportReactionMomentum"),
    ("ReactionTransportReaction", "TransportReactionMomentum"), ("ReactionTransportHybrid", "TransportReactionMomentum"),
])
def test_auto_surface_mass_fallback(reactor, config, reason):
    s = reactor
    if config == "disabled":
        s.set_physics(heterogeneous_reactions=False)
    elif config == "zero":
        s.set_catalytic_wall("reactingWall", alfa_catalyst=0.)
    elif config == "no_wall":
        s.set_wall("reactingWall")
        s.set_physics(catalytic_walls=[])
    elif config == "multiple":
        s.set_catalytic_wall("inertWall", alfa_catalyst=2.)
    elif config == "of9":
        s.pressure_corrector = "of9"
    elif config == "outer":
        s.settings.pimple.n_outer_correctors = 2
    elif config == "pressure":
        s.settings.pimple.n_correctors = 0
    else:
        s.set_physics(strang_algorithm=config)
    s.set_time(end_time=1., delta_t=1e-7, adjust_time_step=False)
    s.initialize()
    with pytest.raises(ValueError, match=reason or "catalyst"):
        s.step(couple_surface_mass=True)
    assert not s.history
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s.run(max_steps=1, write=False)
        s.step(couple_surface_mass=None)
    assert len(s.history) == 2 and all("surface_gas_mass" not in h.monitors for h in s.history)
    if config == "multiple":
        assert all(h.ba_outer for h in s.history)
    if config == "outer":
        assert all(not h.ba_outer for h in s.history)
        assert sum("transient BA disabled" in str(w.message) for w in caught) == 1
    reports = [str(w.message) for w in caught if "couple_surface_mass disabled" in str(w.message)]
    if reason:
        assert len(reports) == 1 and reason in reports[0]
    else:
        assert not reports


def test_auto_mass_does_not_hide_explicit_isat_incompatibilities(reactor):
    s = reactor
    s.settings.isat_heterogeneous.enabled = True
    with pytest.raises(NotImplementedError, match="ISAT"):
        s.run(write=False, max_steps=1, couple_surface_mass=True)
    with pytest.raises(NotImplementedError, match="ISAT"):
        s.step(limiter_strategy="balanced")
    assert not s.history
    with pytest.warns(RuntimeWarning, match="couple_surface_mass disabled.*ISAT"):
        assert not s._transient_options(None, False, None)
    # 同じ設定でも直接積分を明示すれば ISAT は動かない。判定を使い回さない。
    s.chemistry_backend = "direct"
    assert s._transient_options(None, False, None)


def test_no_surface_reaction_disables_mass_even_with_isat(reactor, monkeypatch):
    s = reactor
    s.settings.isat_heterogeneous.enabled = True
    rates = s.surface.kinetics
    monkeypatch.setattr(rates, "lnA", rates.lnA[:0])
    assert rates.n_reactions == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not s._transient_options(None, False, None)


@pytest.mark.parametrize("missing", [None, "energy", "diffusion_heat", "consistent", "balanced"])
def test_auto_enthalpy_requires_all_four_conditions(reactor, missing):
    s = reactor
    s.pm.energy_equation = missing != "energy"
    s.pm.mass_diffusion_in_energy_equation = missing != "diffusion_heat"
    s.consistent_diffusion = missing != "consistent"
    options = {"limiter_strategy": "deferred"} if missing == "balanced" else {}
    if missing:
        with pytest.raises(ValueError, match="conservative_enthalpy"):
            s.solve_steady(conservative_enthalpy=True, **options)
    with pytest.warns(UserWarning, match="not converged") as caught:
        logs = s.solve_steady(max_iterations=1, **options)
    assert not any("conservative_enthalpy" in str(w.message) for w in caught)
    assert logs[0].monitors["conservative_enthalpy"] is (missing is None)


@pytest.mark.parametrize("request_form", [None, True, False])
def test_enthalpy_selection_in_all_steady_stages(reactor, request_form):
    s = reactor
    s.pm.energy_equation = True
    s.mode = "steady"
    assert not s.consistent_diffusion
    with pytest.warns(UserWarning, match="not converged"):
        s.run_steady(simple_iterations=1, max_iterations=1, coupling_cycles=1, write=False,
                     conservative_enthalpy=request_form)
    assert [log.monitors["conservative_enthalpy"] for log in s.steady_history] == [request_form is not False] * 2
    assert not s.consistent_diffusion
    if request_form is False:
        s.pm.energy_equation = False
        with pytest.raises(ValueError, match="conservative_enthalpy"):
            s.run(write=False, conservative_enthalpy=True)


@pytest.mark.parametrize("invalid", [0, 1, "auto"])
def test_enthalpy_type_checked_before_flow(reactor, invalid):
    with pytest.raises(TypeError, match="bool"):
        reactor.run_steady(conservative_enthalpy=invalid)
    assert not reactor.history


@pytest.mark.parametrize("table,expected", [(defaults._CURRENT, False), (defaults._TARGET, True)])
def test_transient_transport_default_and_opt_out(reactor, monkeypatch, table, expected):
    s = reactor
    monkeypatch.setattr(defaults, "_ACTIVE", table)
    s.set_physics(heterogeneous_reactions=False)
    species = s.solve_species
    div = s.settings.fv_schemes["divSchemes"]
    original = div["div(Jc,Yi)"]
    seen = []

    def observe(*args, **kw):
        seen.append((kw.get("species_limiter"), s.consistent_diffusion, s.schemes.div("div(Jc,Yi)").name))
        return species(*args, **kw)

    monkeypatch.setattr(s, "solve_species", observe)
    for options in ({}, {"limiter_strategy": None}):
        s.run(max_steps=1, write=False, **options)
        s.step(**options)
        assert not s.consistent_diffusion and div["div(Jc,Yi)"] is original
    fv = (None, False, "linear")
    auto = ("balanced", True, "linear") if expected else fv
    assert seen == [auto, auto, fv, fv]


def test_transient_auto_fallback_is_local_and_warns_once(reactor, monkeypatch):
    s = reactor
    s.set_physics(heterogeneous_reactions=False)
    s.settings.isat_heterogeneous.enabled = True
    monkeypatch.setattr(s, "chemistry_backend", "isat")
    with pytest.warns(RuntimeWarning, match="transient BA disabled.*ISAT") as caught:
        s.step()
        s.run(max_steps=1, write=False)
    assert sum("transient BA disabled" in str(w.message) for w in caught) == 1
    assert all(not log.ba_outer for log in s.history)
    s.chemistry_backend = "direct"
    assert s.step().ba_outer


@pytest.mark.parametrize("consistent", [False, True])
def test_transient_explicit_diffusion_and_restoration_on_error(reactor, monkeypatch, consistent):
    s = CatalyticFoam.from_openfoam(CASE, consistent_diffusion=consistent, verbose=False)
    div = s.settings.fv_schemes["divSchemes"]
    original = div["div(Jc,Yi)"]

    def interrupt(*args, **kw):
        assert kw["limiter_strategy"] == "balanced"
        assert s.consistent_diffusion is consistent and div["div(Jc,Yi)"] is original
        raise RuntimeError("interrupt")

    monkeypatch.setattr(s, "_advance", interrupt)
    with pytest.raises(RuntimeError, match="interrupt"):
        s.step()
    assert s.consistent_diffusion is consistent and div["div(Jc,Yi)"] is original


@pytest.mark.parametrize("name", ["case", "case_homohet", "case_isat", "sphere"])
def test_tutorial_discretization_matches_create(name):
    system = CASE.parent / name / "system"
    _, schemes = read_foam_file(system / "fvSchemes")
    _, solution = read_foam_file(system / "fvSolution")
    assert schemes == defaults.DEFAULT_FV_SCHEMES
    assert schemes["divSchemes"]["div(phi,Yi_h)"] == ["Gauss", "balanced"]
    assert schemes["divSchemes"]["div(Jc,Yi)"] == ["Gauss", "linear"]
    for key in ("grad(U)", "grad(p)"):
        assert schemes["gradSchemes"][key] == ["Gauss", "linear"]
    assert solution["PIMPLE"]["nNonOrthogonalCorrectors"] == int(name == "sphere")
    solution["PIMPLE"]["nNonOrthogonalCorrectors"] = 0
    assert solution == defaults.DEFAULT_FV_SOLUTION
    for field in ("p", "U", "Yi", "T"):
        for suffix in ("", "Final"):
            controls = solution["solvers"][field + suffix]
            assert controls["solver"] == ("PCG" if field == "p" else "PBiCGStab")
            assert controls["preconditioner"] == "diagonal"
            if field == "p":
                assert controls["tolerance"] == 1e-9
                assert controls["relTol"] == (0 if suffix else 0.1)


def test_quiet_transport_reports_actual_scheme_once(reactor):
    s = reactor
    s.set_physics(heterogeneous_reactions=False)
    assert not s.verbose
    assert s.schemes.div("div(phi,Yi_h)").name == "balanced"
    with pytest.warns(RuntimeWarning, match="using Gauss limitedLinear01 1") as caught:
        s.step(limiter_strategy=None)
        s.step(limiter_strategy=None)
    assert sum("using Gauss limitedLinear01 1" in str(w.message) for w in caught) == 1
    assert not any(l.ba_outer for l in s.history)
    s.settings.fv_schemes["divSchemes"]["div(phi,Yi_h)"] = ["Gauss", "upwind"]
    with pytest.warns(RuntimeWarning, match="Gauss upwind -> balanced") as caught:
        s.step()
        s.step()
    assert sum("Gauss upwind -> balanced" in str(w.message) for w in caught) == 1
    assert s.history[-1].ba_outer
    s.settings.fv_schemes["divSchemes"]["div(phi,U)"] = ["Gauss", "balanced"]
    with pytest.raises(NotImplementedError):
        s.schemes.validate()


def test_quiet_simple_reports_overrides(reactor):
    s = reactor
    s.set_physics(heterogeneous_reactions=False)
    s.settings.fv_solution["solvers"]["p"]["tolerance"] = 1e-6
    s.settings.fv_schemes["gradSchemes"]["grad(p)"] = ["Gauss", "upwind", "phi"]
    with pytest.warns(RuntimeWarning, match=r"grad\(p\).*Gauss linear") as caught:
        s.run_steady(simple_iterations=1, write=False)
    assert any("solvers.p.tolerance" in str(w.message) for w in caught)
