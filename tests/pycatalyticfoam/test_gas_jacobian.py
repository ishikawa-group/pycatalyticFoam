"""定常の気相ヤコビアン。小さな入力でメモリ不足と経路の切り替えを再現する。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pycatalyticfoam import _gas_jacobian as gas
from pyopensmoke import Mechanism
from pyopensmoke.ode import batched_jacobian
from pyopensmoke.reactors import HomogeneousBatchReactor
from pyopensmoke.stoichiometry import ConcentrationProducts

from ._cases import HOMOHET


class _Reactor:
    def rhs(self, t, y, p):
        return (y * y) * p[:, None] + t[:, None] * y.roll(1, 1)


def _inputs():
    y = torch.arange(40, dtype=torch.float64).reshape(8, 5)
    return _Reactor(), torch.arange(8, dtype=y.dtype), y, 10 + y[:, 0]


def _bits(a, b):
    assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))


@pytest.mark.parametrize("mode,expected", [("cells", 2), ("columns", 2), ("cache", 0)])
def test_oom_reduces_work_and_remembers_only_the_width(monkeypatch, mode, expected):
    r, t, y, p = _inputs()
    attempts = []

    def limited(rhs, tt, yy, method="auto", *, column_chunk_size=None):
        if method == "vmap":
            size = column_chunk_size or len(yy)
            attempts.append(size)
            if size > 2:
                raise torch.cuda.OutOfMemoryError("test")
        return batched_jacobian(rhs, tt, yy, method, column_chunk_size=column_chunk_size)

    monkeypatch.setattr(gas, "batched_jacobian", limited)
    plan = gas.GasJacobian(mode)
    for i in range(2):
        attempts.clear()
        y, p = y + 1, p + 1
        ref = batched_jacobian(lambda tt, yy, prm=p: r.rhs(tt, yy, prm), t, y, "jvp")
        _bits(plan(r, t, y, p), ref)
        assert plan.size == expected
        assert any(w > 2 for w in attempts) == (i == 0)
    attempts.clear()
    plan(r, t[:4], y[:4], p[:4])
    assert attempts[0] == (5 if mode == "columns" else 4)


def test_cache_does_not_store_other_errors(monkeypatch):
    r, t, y, p = _inputs()
    plan = gas.GasJacobian("cache")
    with monkeypatch.context() as m:
        def unsupported(*args, **kwargs):
            raise RuntimeError("unsupported vmap test")

        m.setattr(torch.func, "vmap", unsupported)
        with pytest.warns(RuntimeWarning, match="unsupported vmap test"):
            result = plan(r, t, y, p)
    assert plan.size == len(y)
    _bits(result, plan(r, t, y, p))


def test_memory_estimate_reserves_headroom_only_when_splitting(monkeypatch):
    y = SimpleNamespace(shape=(1000, 54), is_cuda=True, device="cuda", element_size=lambda: 8)
    r = SimpleNamespace(mech=SimpleNamespace(gas=SimpleNamespace(kinetics=SimpleNamespace(n_reactions=325))))
    free = 8 * (1000 * 54**2 + 400 * 14 * 325 * 54)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (free, free))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 0)
    assert gas._initial_size(r, y, "mass_action") == 150
    y.shape = (200, 54)
    assert gas._initial_size(r, y, "mass_action") == 200


def test_single_column_auto_keeps_finite_difference_fallback(monkeypatch):
    r, t, y, p = _inputs()

    def unsupported(*args, **kwargs):
        raise RuntimeError("unsupported jvp test")

    def rhs(tt, yy):
        return r.rhs(tt, yy, p)

    monkeypatch.setattr(torch.func, "jvp", unsupported)
    with pytest.warns(RuntimeWarning, match="unsupported jvp test"):
        actual = batched_jacobian(rhs, t, y, column_chunk_size=1)
    _bits(actual, batched_jacobian(rhs, t, y, "fd"))
    with pytest.raises(RuntimeError, match="unsupported jvp test"):
        batched_jacobian(rhs, t, y, "jvp")


@pytest.mark.parametrize("order", [0.5, 1.5, 3.0])
def test_other_orders_keep_the_original_product(order):
    products = ConcentrationProducts(np.array([[order, 2.0]]))
    assert gas._quadratic_products(products) is products


@pytest.mark.parametrize("constant_pressure,energy", [(True, True), (False, False)])
def test_mass_action_preserves_gri_and_does_not_change_shared_mechanism(constant_pressure, energy):
    path = Path(__file__).parents[1] / "pyopensmoke/data/mechanisms/gri30_pt/kinetics"
    mech = Mechanism.from_opensmoke(path)
    r = HomogeneousBatchReactor(mech, constant_pressure=constant_pressure, energy=energy)
    k = mech.gas.kinetics
    before = k.products_forward, k.products_reverse
    y = torch.zeros(5, r.n_equations, dtype=torch.float64)
    for name, value in (("CH4", 0.001), ("O2", 0.22), ("N2", 0.779)):
        y[:, mech.gas.index(name)] = value
    y[:, -1] = torch.linspace(800., 1200., len(y))
    t = torch.zeros_like(y[:, -1])
    p = torch.linspace(1., 1.1, len(y), dtype=y.dtype) * (1e5 if constant_pressure else 1.)
    plan = gas.GasJacobian("mass_action")
    ref = gas.GasJacobian("auto")(r, t, y, p)
    _bits(plan(r, t, y, p), ref)
    assert before == (k.products_forward, k.products_reverse)
    # 端数が 1 行の分割。濃度積だけの変更と、バッチ形状の変更を区別して比べる。
    cells = gas.GasJacobian("cells")
    cells(r, t, y, p)
    plan.size = cells.size = 2
    _bits(plan(r, t, y, p), cells(r, t, y, p))


def test_invalid_mode():
    with pytest.raises(ValueError, match="gas_jacobian"):
        gas.GasJacobian("invalid")
    _, t, y, _ = _inputs()
    with pytest.raises(ValueError, match="column_chunk_size"):
        batched_jacobian(lambda tt, yy: yy, t, y, column_chunk_size=0)


def test_wall_chunks_use_corresponding_pressure_and_area():
    from pyopensmoke.reactors import HeterogeneousBatchReactor

    r = HeterogeneousBatchReactor(Mechanism.from_opensmoke(HOMOHET / "kinetic/kinetics"),
                                  homogeneous_reactions=True, energy=True)
    t = torch.arange(5, dtype=torch.float64)
    p, area = 1e5 + 100 * t, 1e-4 * (t + 1)
    Y = torch.full((len(t), r.ng), 1. / r.ng, dtype=t.dtype)
    z = torch.full((len(t), r.ns), 1. / r.ns, dtype=t.dtype)
    gamma = r.mech.surface.site_density.expand(len(t), -1)
    y = r.pack(Y, 1e-6 * (t + 1), gamma, z, t + 600.)
    plan = gas.GasJacobian("mass_action")
    ref = gas.GasJacobian("auto")(r, t, y, p, area)
    _bits(plan(r, t, y, p, area), ref)
    plan.size = 2
    actual = plan(r, t, y, p, area)
    # 行数により行列積の丸めが変わり得る。同じ形で元の右辺に正しいセルの圧力・面積を与える。
    for rows in (slice(0, 2), slice(2, 4), slice(3, 5)):
        expected = gas.GasJacobian("auto")(r, t[rows], y[rows], p[rows], area[rows])
        _bits(actual[rows], expected)
