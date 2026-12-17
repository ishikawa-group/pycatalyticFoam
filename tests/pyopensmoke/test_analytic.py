"""Analytic gas Jacobians, including the homogeneous part of catalytic cells."""

from pathlib import Path

import numpy as np
import pytest
import torch

from pycatalyticfoam._gas_jacobian import GasJacobian
from pyopensmoke import Mechanism
from pyopensmoke.analytic import AnalyticJacobian, GasDerivatives, _Products
from pyopensmoke.ode import batched_jacobian
from pyopensmoke.reactors import HeterogeneousBatchReactor, HomogeneousBatchReactor
from pyopensmoke.stoichiometry import ConcentrationProducts

MECHS = Path(__file__).parent / "data/mechanisms"
RH = Path(__file__).parents[2] / "tutorials/case_homohet/kinetic/kinetics"


def _mechanism(name):
    return Mechanism.from_opensmoke(RH if name == "rh" else MECHS / name / "kinetics")


def _close(actual, expected):
    # At zero and at cancellations, allow roundoff relative to the row as well.
    scale = expected.abs().amax(dim=2, keepdim=True)
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    assert ((actual - expected).abs() <= 2e-8 * expected.abs() + 2e-12 * scale + 1e-22).all()


@pytest.mark.parametrize("name", ["features", "gri30_pt"])
def test_production_partial_derivatives(name):
    gas = _mechanism(name).gas
    T = gas.mw.new_tensor([250, 650, 999.999, 1000, 1000.001, 1500, 4000])
    c = torch.rand(len(T), gas.n_species, dtype=T.dtype, generator=torch.Generator().manual_seed(7)) * 1e-4
    c[0] = 0.0
    c[1] *= 1e-40  # Troe's small-Pr branch
    c[2, ::2] = 0.0
    c[3, ::2] = 7.5e-9  # inside the smoothed transition for sub-linear powers
    R, dc, dT = GasDerivatives(gas)(T, c)
    y = torch.cat((c, T[:, None]), 1)

    def rhs(t, v):
        return gas.production_rates(v[:, -1], None, v[:, :-1])

    torch.testing.assert_close(R, rhs(T, y), rtol=2e-12, atol=1e-15)
    _close(torch.cat((dc, dT[:, :, None]), 2), batched_jacobian(rhs, T, y, "vmap"))


def test_product_derivatives_at_zero_and_clamps():
    p = ConcentrationProducts(np.array([[1.0, 2.0, 3.0, 1.5, 0.5], [2.0, 1.0, 1.0, 1.0, 1.0]]))
    x = p.order.new_tensor([[0.0, 4.0], [1e-30, 2.0], [7.5e-9, 3.0], [-1e-10, 4.0], [0.2, 0.0]])
    value, d = _Products(p)(x)
    torch.testing.assert_close(value, p(x), rtol=2e-14, atol=1e-25)
    expected = batched_jacobian(lambda t, y: p(y), x[:, 0], x, "vmap")
    torch.testing.assert_close(torch.stack(d, 2), expected, rtol=2e-12, atol=1e-18)
    assert d[0][0, 0] == 16


@pytest.mark.parametrize("name", ["gri30_pt", "features", "rh"])
@pytest.mark.parametrize("wall", [False, True])
@pytest.mark.parametrize("cp", [True, False])
def test_reactor_jacobian(name, cp, wall):
    mech = _mechanism(name)
    T = mech.gas.mw.new_tensor([300, 900, 1000, 1700, 3500])
    gen = torch.Generator().manual_seed(324)
    Y = torch.rand(len(T), mech.gas.n_species, dtype=T.dtype, generator=gen)
    Y[0, 2:] = 0.0
    Y[1, 2:] = 1e-30
    Y /= Y.sum(1, keepdim=True)
    Y[-1] *= 0.97  # off the normalization manifold
    pressure = 101325.0 + T
    if wall:
        r = HeterogeneousBatchReactor(mech, cp, energy=True, homogeneous_reactions=True, alfa_catalyst=3.0)
        z = torch.rand(len(T), r.ns, dtype=T.dtype, generator=gen)
        z[0, 1:] = 0.0
        z[1, 1:] = 1e-19
        z /= z.sum(1, keepdim=True)
        y = r.pack(Y, 1e-10 * T, mech.surface.site_density.expand(len(T), -1), z, T)
        args = (pressure if cp else 1.2e-10 * T, 1e-8 * T)
    else:
        r = HomogeneousBatchReactor(mech, cp, energy=True)
        y = torch.cat((Y, T[:, None]), dim=1)
        args = (pressure if cp else T * 0.001,)
    t = torch.zeros_like(T)
    ref = batched_jacobian(lambda tt, yy: r.rhs(tt, yy, *args), t, y, "vmap")
    plan = GasJacobian("analytic")
    _close(plan(r, t, y, *args), ref)
    if wall:
        assert r.homogeneous_reactions
        assert torch.equal(plan.analytic.surface.mech.gas.mw, r.mech.gas.mw)
    # Changing state or partition must not reuse values.
    y[:, -1] += 1.0
    plan.analytic.size = 2
    result = plan(r, t, y, *args)
    for i in range(0, len(y), 2):
        s = slice(i, i + 2)
        params = tuple(a[s] for a in args)
        ref = batched_jacobian(lambda tt, yy, p=params: r.rhs(tt, yy, *p), t[s], y[s], "vmap")
        _close(result[s], ref)


@pytest.mark.parametrize("wall", [False, True])
def test_clipped_and_isothermal(wall):
    m = _mechanism("features")
    Y = m.gas.mw.new_full((3, m.gas.n_species), 0.1)
    Y[:, :2] = Y.new_tensor([-1e-10, 0.0])
    T = Y.new_tensor([833.0, 1100.0, 1500.0])
    if wall:
        r = HeterogeneousBatchReactor(m, energy=False, homogeneous_reactions=True, check_mass_fractions=True)
        z = Y.new_full((len(Y), r.ns), 1.0 / r.ns)
        y = r.pack(Y, T * 1e-10, m.surface.site_density.expand(len(T), -1), z, T)
        args = (T * 100, T * 1e-7)
    else:
        r = HomogeneousBatchReactor(m, energy=False, check_mass_fractions=True)
        y = torch.cat((Y, T[:, None]), 1)
        args = (T * 100,)
    J = AnalyticJacobian(r)(T, y, *args)
    _close(J, batched_jacobian(lambda t, v: r.rhs(t, v, *args), T, y, "vmap"))
    assert not J[:, -1].any() and not J[:, :, 0].any()


def test_no_kinetics_and_unsupported():
    m = _mechanism("features")
    r = HomogeneousBatchReactor(m)
    m.gas.kinetics.falloff.kind[0] = "unknown"
    with pytest.raises(NotImplementedError, match="falloff"):
        AnalyticJacobian(r)
    m.gas.kinetics = None
    y = m.gas.mw.new_ones((2, r.n_equations))
    y[:, -1] = 900
    assert not AnalyticJacobian(r)(y[:, 0], y, y[:, -1]).any()
    with pytest.raises(ValueError, match="reactor"):
        batched_jacobian(lambda t, v: v, y[:, 0], y, "analytic")


@pytest.mark.parametrize("method", ["radau", "bdf"])
def test_integration_uses_analytic_rows(method, monkeypatch):
    m = _mechanism("gri30_pt")
    r = HomogeneousBatchReactor(m)
    T = m.gas.mw.new_tensor([900.0, 1300.0])
    Y = T.new_zeros(len(T), r.ng)
    for name, value in (("CH4", 0.001), ("O2", 0.22), ("N2", 0.779)):
        Y[:, m.gas.index(name)] = value
    p = T.new_tensor([101325.0, 90000.0])
    ref = r.integrate(1e-6, Y, T, p=p, method=method)

    def forbidden(*args, **kwargs):
        pytest.fail("homogeneous analytic integration should not call AD")

    monkeypatch.setattr(torch.func, "jvp", forbidden)
    monkeypatch.setattr(torch.func, "vmap", forbidden)
    out = r.integrate(1e-6, Y, T, p=p, method=method, jacobian="analytic")
    assert out.stats.n_jac > 0 and not out.stats.failed.any()
    torch.testing.assert_close(out.y, ref.y, rtol=1e-9, atol=1e-14)


def test_signed_arrhenius_and_energy_without_surface_heat():
    m = _mechanism("features")
    m.gas.kinetics.sign_A[2] = -1.0
    r = HeterogeneousBatchReactor(
        m,
        constant_pressure=False,
        energy=True,
        homogeneous_reactions=True,
        reaction_heat=False,
        check_mass_fractions=True,
    )
    T = m.gas.mw.new_tensor([700.0, 1200.0, 1550.0])
    Y = T.new_full((3, r.ng), 1.0 / r.ng)
    Y[:, -1] = -1e-14
    z = T.new_full((3, r.ns), 1.0 / r.ns)
    y = r.pack(Y, T * 1e-10, m.surface.site_density.expand(3, -1), z, T)
    args = T * 2e-10, T * 1e-7
    expected = batched_jacobian(lambda t, v: r.rhs(t, v, *args), T, y, "vmap")
    _close(AnalyticJacobian(r)(T, y, *args), expected)
    assert not expected[:, :, r.ng - 1].any()


def test_analytic_oom_retries_and_reslices_pressure(monkeypatch):
    m = _mechanism("features")
    r = HomogeneousBatchReactor(m)
    y = m.gas.mw.new_full((5, r.n_equations), 1.0 / r.ng)
    t = torch.arange(5, dtype=y.dtype)
    y[:, -1] = 900 + t
    p = 101325.0 + 300 * t
    plan = AnalyticJacobian(r)
    original = plan._block
    calls = []

    def limited(tt, yy, pressure):
        calls.append(len(tt))
        if len(tt) > 2:
            raise torch.cuda.OutOfMemoryError("limit")
        return original(tt, yy, pressure)

    monkeypatch.setattr(plan, "_block", limited)
    actual = plan(t, y, p)
    assert calls == [5, 2, 2, 1] and plan.size == 2
    for i in [0, 2, 4]:
        s = slice(i, i + 2)
        assert torch.equal(actual[s], original(t[s], y[s], p[s]))


def test_wall_integration_selects_analytic_callback(monkeypatch):
    m = _mechanism("rh")
    r = HeterogeneousBatchReactor(m, energy=True, homogeneous_reactions=True)
    T = m.gas.mw.new_tensor([890.0, 910.0])
    Y = T.new_zeros(2, r.ng)
    for name, val in (("H2", 0.01), ("O2", 0.1), ("N2", 0.89)):
        Y[:, m.gas.index(name)] = val
    z = T.new_zeros(2, r.ns)
    z[:, 0] = 1.0
    args = (1e-11, Y, T, 101325.0, z, 1e-7, 1e-6)
    with pytest.raises(ValueError, match="jacobian_rows"):
        r.integrate(*args, jacobian="analytic", jacobian_rows=lambda *a: None)
    reference = r.integrate(*args)
    calls = []
    original = AnalyticJacobian._block

    def track(self, t, y, *params):
        calls.append(len(t))
        return original(self, t, y, *params)

    monkeypatch.setattr(AnalyticJacobian, "_block", track)
    actual = r.integrate(*args, jacobian="analytic")
    assert calls and sum(calls) == actual.stats.n_jac_elements
    torch.testing.assert_close(actual.y, reference.y, rtol=1e-9, atol=1e-14)


def test_unsupported_precision_is_explicit():
    m = _mechanism("features").to(dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="float64"):
        AnalyticJacobian(HomogeneousBatchReactor(m))
