"""定常の高速化は solver ごと、solve_steady の呼び出しごとに分離する。"""

import pytest
import torch

from pycatalyticfoam import _speed
from pycatalyticfoam.transient import StepLog
from pyopenfoam import fvm

from ._cases import plug_flow


def test_speed_switches_pass_through_on_cpu(tmp_path):
    s = plug_flow(tmp_path, "cpu")
    s._steady_speed = {"reuse_transport": True, "radau_graph": True}
    assert not _speed.enabled(s, "reuse_transport")
    assert not _speed.enabled(s, "radau_graph")


def test_transport_reuses_only_internal_coefficients(tmp_path):
    s = plug_flow(tmp_path, "coeff")
    w = s.mesh.weights
    a = fvm.div(s.phi, s.Y[0], w)
    expected = fvm.div(s.phi, s.Y[1], w)
    actual = fvm._div(s.phi, s.Y[1], w, (a.diag, a.lower, a.upper))
    assert actual.diag is a.diag
    for name in ("boundary_coeffs", "internal_coeffs"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)


def test_transport_cache_invalidation_and_result(tmp_path):
    s = plug_flow(tmp_path, "cached")
    ref = plug_flow(tmp_path, "reference")
    s._transport_cache = {}
    for solver in (s, ref):
        solver._frozen_weights = {}
        solver._store_old_time()
        solver.solve_species(True, StepLog(0, 0, 0))
    torch.testing.assert_close(s._Y_matrix(), ref._Y_matrix(), rtol=0, atol=0)
    old = s._transport_cache["internal"]
    s._frozen_weights = {}
    s.solve_species(True, StepLog(0, 0, 0))
    assert s._transport_cache["internal"][0] is not old[0]


def test_isothermal_cache_tracks_inputs_and_final_viscosity(tmp_path):
    s = plug_flow(tmp_path, "isothermal")
    s._isothermal_cache = {}
    s.update_properties()
    initial = s._isothermal_cache["inverse"]
    s.Y[0].internal.mul_(0.85)
    s.update_properties()
    assert s._isothermal_cache["inverse"] is initial
    s.p.internal.add_(10)
    s.update_properties()
    assert s._isothermal_cache["inverse"] is not initial
    s._finish_isothermal()
    assert s._isothermal_cache is None
    saved = s.mu, s.Dmix
    s.update_properties()
    for old, new in zip(saved, (s.mu, s.Dmix)):
        torch.testing.assert_close(old.cells, new.cells, rtol=0, atol=0)
        torch.testing.assert_close(old.bfaces, new.bfaces, rtol=0, atol=0)


def test_isothermal_cache_is_skipped_when_it_would_crowd_gpu_memory(monkeypatch):
    from types import SimpleNamespace

    from pycatalyticfoam import steady

    mesh = SimpleNamespace(n_cells=1000, n_faces=1300, n_internal_faces=1290,
                           dtype=torch.float64, device=torch.device("cuda", 0))
    solver = SimpleNamespace(mesh=mesh, n_species=3)
    need = (1000 + 10) * 3 * 3 * 8
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (4 * need, 8 * need))
    assert steady._isothermal_cache_fits(solver)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (4 * need - 8, 8 * need))
    assert not steady._isothermal_cache_fits(solver)


def test_skip_zero_checks_sources_and_boundaries(tmp_path):
    s = plug_flow(tmp_path, "skip")
    s._store_old_time()
    i = s.species.index("H2O")
    source = torch.zeros_like(s._Y_matrix())
    s._species_source = source, torch.zeros_like(source)
    assert i in s._zero_steady_species()
    s.Y[i].old.internal[0] = 1e-30
    assert i not in s._zero_steady_species()
    s.Y[i].old.internal.zero_()
    source[0, i] = 1e-30
    assert i not in s._zero_steady_species()
    source[0, i] = 0
    wall = next(b for b in s.Y[i].boundary if b.type_name == "catalyticWall")
    wall.gradient[0] = 1e-30
    assert i not in s._zero_steady_species()
    wall.gradient.zero_()
    inlet = next(b for b in s.Y[i].boundary if b.patch.name == "inlet")
    inlet.value[0] = 1e-30
    assert i not in s._zero_steady_species()


@pytest.mark.parametrize("steady_device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_screened_growth_preserves_local_step(steady_device):
    if steady_device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from pycatalyticfoam.steady import _growth_bound

    # 複素根・強い正の結合・全て負の結合・密な気相ブロックを含める。
    J = torch.randn(200, 5, 5, generator=torch.Generator().manual_seed(7),
                    dtype=torch.float64).to(steady_device)
    gas = torch.arange(len(J), device=steady_device) >= 180
    J[:180, :-1, :-1] = torch.diag_embed(-J[:180, :-1, :-1].diagonal(dim1=1, dim2=2).abs())
    J[:20, :-1, -1] = -J[:20, -1, :-1]
    J[20:40, :-1, -1] = 100 * J[20:40, -1, :-1]
    cutoff = J[:, -1, -1].clamp_min(0.1)
    exact = torch.maximum(cutoff, torch.linalg.eigvals(J).real.amax(1))
    screened = torch.maximum(cutoff, _growth_bound(J, gas, cutoff))
    torch.testing.assert_close(screened, exact, rtol=1e-10, atol=1e-12)
    # 安全な余裕がある対角行は省き、閾値に等しい行は実際に解く。
    matrix = torch.diag_embed(J.new_tensor([[-1., -2., 0.], [-1., -2., 2.]]))
    result = _growth_bound(matrix, gas[:2], J.new_tensor([1., 2.]))
    torch.testing.assert_close(result, J.new_tensor([0., 2.]), rtol=0, atol=0)


def test_all_switches_are_solver_local_and_bypass_non_cuda(tmp_path, monkeypatch):
    from types import SimpleNamespace

    flags = {
        "radau_graph", "poll_eight", "fuse_update", "reuse_transport", "reuse_isothermal",
        "skip_zero_species", "screen_eigenvalues", "gas_species_jvp", "screen_gas_eigenvalues",
    }
    assert _speed._DEFAULTS == flags
    cpu = plug_flow(tmp_path, "cpu_flags")
    cpu._steady_speed = dict.fromkeys(flags, True)
    assert not any(_speed.enabled(cpu, key) for key in flags)
    # CUDA ランタイムなしでも上書きと既定の優先順位だけはテストできる。
    mesh = SimpleNamespace(device=torch.device("cuda"))
    normal = SimpleNamespace(mesh=mesh)
    off = SimpleNamespace(mesh=mesh, _steady_speed=dict.fromkeys(flags, False))
    on = SimpleNamespace(mesh=mesh, _steady_speed=dict.fromkeys(flags, True))
    monkeypatch.setattr(torch.version, "cuda", "12")
    for key in flags:
        assert _speed.enabled(normal, key) == (key in _speed._DEFAULTS)
        assert not _speed.enabled(off, key)
        assert _speed.enabled(on, key)
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not any(_speed.enabled(on, key) for key in flags)


def test_steady_caches_reset_after_interruption(tmp_path, monkeypatch):
    from pycatalyticfoam import steady

    s = plug_flow(tmp_path, "cleanup")
    monkeypatch.setattr(_speed, "enabled", lambda obj, k: k in {
        "reuse_transport", "reuse_isothermal", "skip_zero_species"
    })

    def interrupt(*args, **kwargs):
        assert s._isothermal_cache is not None
        assert s._transport_cache is not None
        assert s._skip_zero_species
        raise RuntimeError("interrupted")

    monkeypatch.setattr(steady, "_group_state", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        s.solve_steady(max_iterations=1)
    assert s._isothermal_cache is None and s._transport_cache is None and not s._skip_zero_species
    assert s._clamp_species


@pytest.mark.parametrize("only_inert", [False, True])
def test_zero_species_preserves_complete_linear_history(tmp_path, only_inert):
    def run(skip):
        s = plug_flow(tmp_path, f"rows_{skip}")
        if only_inert:
            for i, y in enumerate(s.Y):
                value = float(i == s.inert_index)
                y.internal.fill_(value)
                for pf in y.boundary:
                    pf.value.fill_(value)
        s._store_old_time()
        s._clamp_species = False
        s._species_source = (torch.zeros_like(s._Y_matrix()), torch.zeros_like(s._Y_matrix()))
        s._skip_zero_species = skip
        logs = []
        solve = s._solve_batched

        def watch(mats, controls):
            result = solve(mats, controls)
            logs.extend(result)
            if skip:
                assert len(mats) < len(result)
                if only_inert:
                    assert not mats
            return result

        s._solve_batched = watch
        s.solve_species(True, StepLog(0, 0, 0))
        assert [p.field for p in logs] == [y.name for i, y in enumerate(s.Y) if i != s.inert_index]
        return logs, s._Y_matrix()

    reference, expected = run(False)
    actual, values = run(True)
    assert actual == reference
    assert torch.equal(values.contiguous().view(torch.int64), expected.contiguous().view(torch.int64))


def test_mass_action_keeps_wall_and_gas_plans_local_to_each_solve(tmp_path, monkeypatch):
    from pycatalyticfoam import steady

    s = plug_flow(tmp_path, "hom", homogeneous=True)
    enabled = {"reuse_transport", "reuse_isothermal", "skip_zero_species"}
    monkeypatch.setattr(_speed, "enabled", lambda obj, k: k in enabled)
    # 対象はヤコビアンの呼び分け。被覆率の時間積分を除いて壁と気相の微分は実際に計算する。
    monkeypatch.setattr(steady, "relax_coverages", lambda st, *a, **k: (st.z, 0.0))
    plans = {"gas": [], "wall": []}
    original = steady.GasJacobian.__call__
    kinetics = s.mech.gas.kinetics
    shared = kinetics.products_forward, kinetics.products_reverse

    def track(plan, reactor, t, y, *params):
        assert plan.mode == "mass_action"
        plans["wall" if len(params) == 2 else "gas"].append(plan)
        result = original(plan, reactor, t, y, *params)
        assert plan.key[0] is reactor
        assert plan.size == len(y)
        return result

    monkeypatch.setattr(steady.GasJacobian, "__call__", track)
    for _ in range(2):
        with pytest.warns(UserWarning, match="not converged"):
            s.solve_steady(max_iterations=2, gas_jacobian="mass_action")
        assert s._transport_cache is None and s._isothermal_cache is None
        assert shared == (kinetics.products_forward, kinetics.products_reverse)
    for calls in plans.values():
        assert len(calls) == 4
        assert calls[0] is calls[1] and calls[2] is calls[3] and calls[0] is not calls[2]
    assert not set(plans["gas"]).intersection(plans["wall"])
