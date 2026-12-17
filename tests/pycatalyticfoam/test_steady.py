"""定常解法（流れを止めた化学種と被覆率の連成）。"""

import pytest
import torch

from pyopenfoam.foamfile import parse_foam_text

from ._cases import plug_flow


def test_steady_solution_does_not_depend_on_the_pseudo_time_step(tmp_path):
    out = {}
    for dtau in (0.1, 10.0):
        s = plug_flow(tmp_path, f"dtau{dtau:g}", upwind=True)
        logs = s.solve_steady(pseudo_dt=dtau, max_iterations=200, tol=1e-7, surface_tol=1e-6)
        assert logs[-1].residual < 1e-7 and logs[-1].surface_residual < 1e-6
        r = s.result()
        out[dtau] = (r.conversion("H2"), float(r.coverage("H(s)", "reactingWall").mean()))
    (x1, h1), (x2, h2) = out[0.1], out[10.0]
    assert x1 > 0.01  # 反応している
    assert x1 == pytest.approx(x2, rel=1e-5)
    assert h1 == pytest.approx(h2, rel=1e-5)


def test_steady_mode_needs_a_reaction(tmp_path):
    s = plug_flow(tmp_path, "noreaction")
    s.set_physics(heterogeneous_reactions=False)
    with pytest.raises(ValueError):
        s.solve_steady()


def test_gas_phase_and_energy_do_not_depend_on_the_pseudo_time_step(tmp_path):
    """気相反応とエネルギー式ありでも、答えは疑似時間刻みに依らず、温度は断熱の上限を超えない。

    O2 を使い切る条件（X_O2 = 1）。発熱の上限を更新を縮めて掛けていた版は、Δτ = 0.1 で 1,700 K を超えた。
    非定常計算（流れも解く）は X_H2 0.4916、最高温度 734.55 K。
    """
    out = {}
    for dtau in (0.1, 10.0):
        s = plug_flow(tmp_path, f"hom{dtau:g}", upwind=True, homogeneous=True, energy=True)
        logs = s.solve_steady(pseudo_dt=dtau, max_iterations=120, tol=2e-7, surface_tol=1e-6,
                              limiter_strategy="freeze", gas_jacobian="mass_action")
        assert len(logs) < 120 and logs[-1].residual < 2e-7 and logs[-1].monitors["T_residual"] < 2e-7
        # 疑似時間の途中の行き過ぎは 70 K 程度まで（Δτ = 0.1 で 801 K）。以前の版は 1,700 K を超えた
        assert max(log.monitors["T_max"] for log in logs) < 900.0
        r = s.result()
        out[dtau] = (r.conversion("H2"), r.conversion("O2"), float(s.T.internal.max()))
    (x1, o1, t1), (x2, _, t2) = out[0.1], out[10.0]
    assert o1 > 0.999 and 0.48 < x1 < 0.50  # O2 が律速（H2 は化学量論の半分まで）
    assert 730.0 < t1 < 740.0  # 断熱の上限（入口 573 K、O2 を使い切って約 +162 K）
    assert x1 == pytest.approx(x2, rel=1e-5)
    assert t1 == pytest.approx(t2, abs=1e-3)


def test_run_steady_couples_flow_and_chemistry(tmp_path):
    """流れの段階 → 化学の定常解 → 流れの時間ステップ（組成は止める）→ 化学の定常解、の順に進む。"""
    s = plug_flow(tmp_path, "coupled", upwind=True)
    s.mode = "steady"
    n_species_before = [y.internal.clone() for y in s.Y]
    # 流れの段階と連成の流れは窓の分（2 ステップ）で止め、化学の反復も打ち切って、手順だけを確かめる
    r = s.run_steady(write=False, flow_tol=1e30, coupling_flow_tol=1e30, flow_window=2e-4, coupling_cycles=1,
                     max_iterations=30, flow_solver="transient", limiter_strategy="freeze")
    logs = s.steady_history
    assert len(s.history) == 4  # 流れの段階 2 ステップ＋連成の流れ 2 ステップ
    assert 30 < len(logs) <= 60  # 化学の定常解が 2 回
    assert r.conversion("H2") > 0.01
    # 連成の流れのステップは組成を変えない（flow_step）：最後の化学の定常解の後の組成と一致する
    y_before = s._Y_matrix().clone()
    s.flow_step()
    assert torch.equal(s._Y_matrix(), y_before)
    assert any(not torch.equal(a, y.internal) for a, y in zip(n_species_before, s.Y))


def test_run_steady_reuses_rates_and_gradients(tmp_path):
    fields = []
    for reuse in (False, True):
        s = plug_flow(tmp_path, f"reuse_{reuse}", upwind=True, energy=True)
        with pytest.warns(UserWarning, match="did not converge"):
            s.run_steady(flow_solver="simple", simple_iterations=2, max_iterations=2, coupling_cycles=1,
                         write=False, reuse_gradients=reuse, reuse_rates=reuse)
        fields.append((s.U.internal, s.p.internal, s.phi, s.T.internal, s._Y_matrix(), s._catalytic_theta()))
    torch.testing.assert_close(*fields, rtol=1e-12, atol=1e-14)


def test_run_steady_with_simple(tmp_path):
    """flow_solver="simple"：反復回数の時刻に書き出し（初期時刻は上書きしない）、得た流れは時間刻みを非常に
    大きくした非定常の 1 ステップでもほとんど動かない（差は緩和係数による Rhie–Chow の項、実測 2e-4 程度）。"""
    s = plug_flow(tmp_path, "simple_rs", upwind=True)
    # 比較する非定常ステップでも SIMPLE と同じ勾配を使う。
    for key in ("grad(U)", "grad(p)"):
        s.settings.fv_schemes["gradSchemes"][key] = parse_foam_text("x Gauss linear;")["x"]
    s.write()
    r = s.run_steady(write=True, flow_solver="simple", coupling_cycles=2)
    assert r.conversion("H2") > 0.01
    n = len(s.history)
    assert s.time == float(n) and all(h.delta_t == 0.0 for h in s.history)
    assert sorted(p.name for p in (tmp_path / "simple_rs").iterdir() if p.name[0].isdigit()) == ["0", str(n)]
    U0 = s.U.internal.clone()
    s.set_time(end_time=1e9, delta_t=1e6, adjust_time_step=False)
    s.flow_step()
    assert float((s.U.internal - U0).norm() / U0.norm()) < 1e-3


def test_newton_coverages_start_each_solve_with_radau(tmp_path, monkeypatch):
    """coverage_method="newton" でも各 solve_steady の最初の反復は Radau で、答えは Radau だけのときと同じ。"""
    import pycatalyticfoam.steady as steady_mod

    methods = []
    original = steady_mod.relax_coverages

    def record(*a, method="radau", **k):
        methods.append(method)
        return original(*a, method=method, **k)

    monkeypatch.setattr(steady_mod, "relax_coverages", record)
    out = {}
    for method in ("radau", "newton"):
        s = plug_flow(tmp_path, method, upwind=True)
        methods.clear()
        logs = s.solve_steady(pseudo_dt=0.1, max_iterations=200, tol=1e-7, surface_tol=1e-6, coverage_method=method)
        assert logs[-1].residual < 1e-7 and logs[-1].surface_residual < 1e-6
        assert methods[0] == "radau" and set(methods[1:]) == {method}
        methods.clear()
        s.solve_steady(pseudo_dt=0.1, max_iterations=2, coverage_method=method)  # 2 回目の呼び出しも Radau から
        assert methods[0] == "radau"
        r = s.result()
        out[method] = (r.conversion("H2"), r.coverage("H(s)", "reactingWall"))
    assert out["newton"][0] == pytest.approx(out["radau"][0], rel=1e-6)
    torch.testing.assert_close(out["newton"][1], out["radau"][1], rtol=0, atol=1e-6)


def test_steady_defaults_use_newton_and_active_species(tmp_path, monkeypatch):
    """solve_steady の既定は安全策つきの Newton 法（最初の反復だけ Radau）と、化学種をまとめて解くときに収束済みの
    化学種を反復から外す batchedSystems active。coverage_method="radau" と fvSolution の batchedSystems all で
    従来どおりに解ける。非定常の時間ステップの既定は全系（all）のまま。"""
    import warnings

    import pycatalyticfoam.steady as steady_mod
    import pyopenfoam.solvers as solvers_mod

    methods, systems = [], []
    relax, solve = steady_mod.relax_coverages, solvers_mod.solve_ldu_batched

    def record_relax(*a, method="radau", **k):
        methods.append(method)
        return relax(*a, method=method, **k)

    def record_solve(addr, diag, lower, upper, b, x0, controls, *a, **k):
        systems.append(controls.get("batchedSystems", "all"))
        return solve(addr, diag, lower, upper, b, x0, controls, *a, **k)

    monkeypatch.setattr(steady_mod, "relax_coverages", record_relax)
    monkeypatch.setattr(solvers_mod, "solve_ldu_batched", record_solve)
    s = plug_flow(tmp_path, "defaults", upwind=True)
    s.step()
    assert systems and set(systems) == {"all"}
    systems.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 3 回では収束しない
        s.solve_steady(pseudo_dt=0.1, max_iterations=3)
        assert methods == ["radau", "newton", "newton"]
        assert systems and set(systems) == {"active"}
        methods.clear()
        systems.clear()
        for key in ("Yi", "YiFinal"):
            s.settings.fv_solution["solvers"][key]["batchedSystems"] = "all"
        s.solve_steady(pseudo_dt=0.1, max_iterations=3, coverage_method="radau")
    assert methods == ["radau"] * 3
    assert systems and set(systems) == {"all"}
