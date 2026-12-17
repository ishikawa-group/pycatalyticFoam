"""定常気相の高速化。保存場の前にヤコビアンと局所刻みそのものを検査する。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam import _gas_jacobian as gas
from pycatalyticfoam import _speed, steady
from pycatalyticfoam.steady import _gas_below_cutoff, _growth_bound
from pyopensmoke import Mechanism
from pyopensmoke.reactors import HomogeneousBatchReactor

from ._cases import plug_flow

_GAS_FLAGS = {"gas_species_jvp", "screen_gas_eigenvalues"}


def _inputs(device):
    path = Path(__file__).parents[1] / "pyopensmoke/data/mechanisms/gri30_pt/kinetics"
    mech = Mechanism.from_opensmoke(path).to(device=device, dtype=torch.float64)
    r = HomogeneousBatchReactor(mech, constant_pressure=True, energy=True)
    y = torch.zeros(129, r.n_equations, device=device, dtype=torch.float64)
    for name, value in (("CH4", 0.001), ("O2", 0.22), ("N2", 0.779)):
        y[:, mech.gas.index(name)] = value
    y[65:, :-1] = torch.rand((64, r.ng), generator=torch.Generator().manual_seed(7),
                             dtype=y.dtype).to(device)
    y[65:, :-1] /= y[65:, :-1].sum(1, keepdim=True)
    y[:, -1] = torch.linspace(800., 1200., len(y), dtype=y.dtype, device=device)
    t = torch.zeros_like(y[:, -1])
    p = torch.linspace(9.e4, 1.1e5, len(y), dtype=y.dtype, device=device)
    return r, t, y, p


def _bits(a, b):
    assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))


def test_gas_defaults_and_independent_overrides(monkeypatch):
    assert _GAS_FLAGS <= _speed._DEFAULTS
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    cuda = SimpleNamespace(device=torch.device("cuda"))
    normal = SimpleNamespace(mesh=cuda)
    for name in _GAS_FLAGS:
        solver = SimpleNamespace(mesh=cuda, _steady_speed={name: False})
        assert not _speed.enabled(solver, name)
        assert all(_speed.enabled(solver, k) for k in _speed._DEFAULTS - {name})
        assert _speed.enabled(normal, name)

    cpu = SimpleNamespace(mesh=SimpleNamespace(device=torch.device("cpu")),
                          _steady_speed=dict.fromkeys(_GAS_FLAGS, True))
    assert not any(_speed.enabled(cpu, k) for k in _GAS_FLAGS)
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not any(_speed.enabled(normal, k) for k in _GAS_FLAGS)


def test_transient_step_bypasses_steady_gas_paths(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "step", homogeneous=True, energy=True)
    s._steady_speed = dict.fromkeys(_GAS_FLAGS, True)
    original = _speed.enabled

    def enabled(solver, name):
        assert name not in _GAS_FLAGS
        return original(solver, name)

    def unexpected(*args, **kwargs):
        pytest.fail("定常気相の微分または固有値判定が step で呼ばれた")

    monkeypatch.setattr(_speed, "enabled", enabled)
    monkeypatch.setattr(gas.GasJacobian, "__call__", unexpected)
    monkeypatch.setattr(steady, "_growth_bound", unexpected)
    s.step()
    assert len(s.history) == 1


def test_cpu_fallback():
    r, t, y, p = _inputs("cpu")
    plan = gas.GasJacobian("mass_action", species_jvp=True)
    _bits(plan(r, t, y, p), gas.GasJacobian("mass_action")(r, t, y, p))
    assert plan.evaluate is gas._all_columns


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gri_species_jvp_all_columns():
    pytest.importorskip("triton")
    r, t, y, p = _inputs("cuda")
    kin = r.mech.gas.kinetics
    old = kin.products_forward, kin.products_reverse
    ref = gas.GasJacobian("mass_action")
    plan = gas.GasJacobian("mass_action", species_jvp=True)
    for i in range(2):
        if i:
            # 端数が 1 セルの分割。圧力・温度・組成を変えてもう一度全列を比較する。
            ref.size = plan.size = 64
            y[:, -1] += 5.
            y[:, 0] += 1.e-6
            p = p + 30.
        _bits(plan(r, t, y, p), ref(r, t, y, p))
        assert plan.evaluate is not gas._all_columns
    assert old == (kin.products_forward, kin.products_reverse)
    assert gas._species_evaluator(r, y) is gas._all_columns  # 準備済みの濃度積がない
    copied = gas._mass_action_reactor(r)
    copied.constant_pressure = False
    assert gas._species_evaluator(copied, y) is gas._all_columns


def test_jvp_failure_retries_full_columns(monkeypatch):
    r, t, y, p = _inputs("cpu")
    plan = gas.GasJacobian("mass_action", species_jvp=True)

    def failed(*args):
        raise RuntimeError("unavailable test kernel")

    monkeypatch.setattr(gas, "_species_evaluator", lambda *a: failed)
    with pytest.warns(RuntimeWarning, match="unavailable test kernel"):
        result = plan(r, t, y, p)
    assert plan.evaluate is gas._all_columns
    _bits(result, gas.GasJacobian("mass_action")(r, t, y, p))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_dense_bounds_preserve_step(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    J = torch.randn(256, 7, 7, generator=torch.Generator().manual_seed(71), dtype=torch.float64).to(device)
    J[:100] *= 0.002
    J[:, -1, :] *= 8192.
    J[:, :, -1] /= 8192.
    cutoff = torch.ones_like(J[:, 0, 0])
    gas_mask = torch.ones_like(cutoff, dtype=torch.bool)
    gas_mask[:5] = False
    J[:5, :-1, :-1] = -torch.eye(6, device=device, dtype=J.dtype)
    before = J.clone()
    skip = _gas_below_cutoff(J, cutoff)
    assert 20 < int(skip.sum()) < len(J)
    eig = torch.linalg.eigvals(J).real.amax(1)
    assert bool((eig[skip] < cutoff[skip]).all())
    old = _growth_bound(J, gas_mask, cutoff)
    new = _growth_bound(J, gas_mask, cutoff, screen_gas=True)
    _bits(old.maximum(cutoff), new.maximum(cutoff))
    _bits(before, J)


def test_bound_rejects_marginal_and_nonfinite_rows():
    J = torch.diag_embed(torch.tensor([[-2., 0.]] * 7, dtype=torch.float64))
    J[1:, 1, 1] = torch.tensor([0.95, 1., 1.2, float("nan"), float("inf"), 0.])
    J[-1, 0, 1] = float("inf")
    cutoff = torch.ones(len(J), dtype=J.dtype)
    assert _gas_below_cutoff(J, cutoff).tolist() == [True] + [False] * 6
    assert not _gas_below_cutoff(J[:1], cutoff[:1] * 0).any()


def test_gas_screen_keeps_the_original_batch_if_any_row_is_unresolved(monkeypatch):
    J = torch.diag_embed(torch.tensor([[-2., 0.1]] * 4, dtype=torch.float64))
    gas_mask = torch.tensor([False, True, True, True])
    cutoff = torch.ones(4, dtype=J.dtype)
    original = torch.linalg.eigvals
    sizes = []

    def watch(A):
        sizes.append(len(A))
        return original(A)

    monkeypatch.setattr(torch.linalg, "eigvals", watch)
    assert not _growth_bound(J, gas_mask, cutoff, screen_gas=True).any()
    assert sizes == []
    J[-1, -1, -1] = 2.
    _bits(_growth_bound(J, gas_mask, cutoff), _growth_bound(J, gas_mask, cutoff, screen_gas=True))
    assert sizes == [3, 3]
    J[0, -1, -1] = 2.
    J[-1, -1, -1] = 0.1
    _growth_bound(J, gas_mask, cutoff, screen_gas=True)
    assert sizes[-1] == 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_analytic_replaces_species_jvp_and_allows_gas_screen(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from pyopensmoke.analytic import AnalyticJacobian

    r, t, y, p = _inputs(device)
    ref = AnalyticJacobian(r)

    def unexpected(*args):
        pytest.fail("analytic で mass_action 用の組成微分が選ばれた")

    monkeypatch.setattr(gas, "_species_evaluator", unexpected)
    plan = gas.GasJacobian("analytic", species_jvp=True)
    for temperature in (0., 5.):
        y[:, -1] += temperature
        J = plan(r, t, y, p)
        _bits(J, ref(t, y, p))
    # 実際の気相の縮約行列で、上限による一括省略の前後で刻み制限が一致する。
    active = [r.mech.gas.index(name) for name in ("CH4", "O2", "CO2", "H2O")]
    _, jr = steady._reduced_jacobian(J, J.diagonal(dim1=1, dim2=2), r.ng, r.mech.gas.index("N2"), active, True)
    cutoff = 1.e6 * (1. + jr.abs().amax(dim=(1, 2)))
    mask = torch.ones_like(cutoff, dtype=torch.bool)
    full = _growth_bound(jr, mask, cutoff)
    monkeypatch.setattr(torch.linalg, "eigvals", lambda *args: pytest.fail("固有値計算が省略されなかった"))
    screened = _growth_bound(jr, mask, cutoff, screen_gas=True)
    _bits(screened.maximum(cutoff), full.maximum(cutoff))


@pytest.mark.parametrize("screen", [True, False])
def test_analytic_steady_keeps_screen_switch(tmp_path, monkeypatch, screen):
    s = plug_flow(tmp_path, "analytic", homogeneous=True, energy=True)
    flags = {"gas_species_jvp": True, "screen_eigenvalues": True, "screen_gas_eigenvalues": screen}
    monkeypatch.setattr(_speed, "enabled", lambda solver, name: flags.get(name, False))
    monkeypatch.setattr(steady, "relax_coverages", lambda st, *a, **k: (st.z, 0.0))
    plans, seen = [], []
    original = gas.GasJacobian.__call__

    def observe(plan, reactor, t, y, *params):
        result = original(plan, reactor, t, y, *params)
        plans.append((plan.mode, plan.analytic.wall))
        return result

    def growth(J, gas_mask, cutoff, *, screen_gas=False):
        assert gas_mask.any() and (~gas_mask).any()
        seen.append(screen_gas)
        return _growth_bound(J, gas_mask, cutoff, screen_gas=screen_gas)

    monkeypatch.setattr(gas.GasJacobian, "__call__", observe)
    monkeypatch.setattr(steady, "_growth_bound", growth)
    with pytest.warns(UserWarning, match="not converged"):
        s.solve_steady(gas_jacobian="analytic", max_iterations=1)
    assert sorted(plans) == [("analytic", False), ("analytic", True)]
    assert seen == [screen]
