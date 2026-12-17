"""定常の遅延補正。元の式への代入・保存性・滑らかな解の格子収束。"""

import math
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam._deferred import correction_coefficient, defer_correction, steady_residual
from pycatalyticfoam.transient import StepLog
from pycatalyticfoam.transport import _TransportMixin
from pyopenfoam import fvc, fvm
from pyopenfoam.fields import VolField, make_patch_field
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh
from pyopenfoam.schemes import InterpolationSpec, upwind_weights

from ._cases import plug_flow


def _channel(n):
    m = block_fv_mesh(parse_foam_text(f"""
        vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1));
        blocks (hex (0 1 2 3 4 5 6 7) ({n} 1 1) simpleGrading (1 1 1));
        patches (patch inlet ((0 4 7 3)) patch outlet ((1 2 6 5))
                 wall sides ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)));
    """))
    bc = []
    for p in m.patches:
        value = {"inlet": 0.2, "outlet": 0.7}.get(p.name)
        spec = {"type": "zeroGradient"} if value is None else {"type": "fixedValue", "value": ["uniform", value]}
        bc.append(make_patch_field(p, m, 1, spec))
    y = VolField("Y", m, 0.2 + 0.5 * m.C[:, 0], bc)
    y.correct_boundary_conditions()
    return m, y


def test_correction_is_conservative_and_vanishes_at_the_current_solution():
    m, y = _channel(6)
    flux = m.Sf[:, 0].clone()
    flux[:5] = torch.tensor([-1., 0., 1., -2., 2.])
    w = m.weights
    a = fvm.div(flux, y, w)
    b = a.copy()
    defer_correction(b, correction_coefficient(flux[:5], w[:5]))
    torch.testing.assert_close(b.residual_field(), a.residual_field(), atol=1e-14, rtol=0)
    y.internal = y.internal.square()
    change = (b.residual_field() - a.residual_field()) * m.V
    assert change.abs().max() > 0.01
    assert abs(float(change.sum())) < 1e-14


def _advection_diffusion(n):
    # Y' = 0.25 Y'', Y(0) = 0.2, Y(1) = 0.7。例題と同じ Gauss upwind phi 勾配。
    m, y = _channel(n)
    phi, gamma = m.Sf[:, 0], torch.full_like(m.magSf, 0.25)
    grad_w = upwind_weights(m, phi)
    spec = InterpolationSpec("limitedLinear01", 1.0)
    for _ in range(80):
        grad = fvc.grad(y, grad_w).internal
        w = _TransportMixin._limited_weights(SimpleNamespace(mesh=m), spec, phi, [y], [grad])
        a = fvm.div(phi, y, w) - fvm.laplacian(gamma, y)
        if steady_residual(a) < 1e-12:
            break
        ni = m.n_internal_faces
        defer_correction(a, correction_coefficient(phi[:ni], w[:ni]))
        a.solve({"solver": "direct"})
    else:
        pytest.fail("fresh steady residual did not converge")
    exact = 0.2 + 0.5 * torch.expm1(4 * m.C[:, 0]) / math.expm1(4)
    return float((y.internal - exact).square().mean().sqrt())


def test_deferred_limited_linear_retains_second_order():
    errors = [_advection_diffusion(n) for n in (32, 64, 128)]
    assert min(math.log2(a / b) for a, b in pairwise(errors)) > 1.9


def test_common_limiter_jumps_when_the_inert_difference_changes_sign():
    # 3 セルの中央から右へ流れる面。A, B は滑らかでも 1 − A − B の差が符号を変える。
    m, a = _channel(3)
    b, inert = a.copy(), a.copy()
    phi = m.Sf[:, 0]
    weights = []
    for eps in (-1e-8, 1e-8):
        a.assign(torch.tensor([0.1, 0.2, 0.3], dtype=m.dtype))
        b.assign(torch.tensor([0.5, 0.38, 0.28 - eps], dtype=m.dtype))
        inert.assign(1 - a.internal - b.internal)
        fields = [a, b, inert]
        grads = [fvc.grad(f, upwind_weights(m, phi)).internal for f in fields]
        w = _TransportMixin._limited_weights(SimpleNamespace(mesh=m), InterpolationSpec("limitedLinear01", 1),
                                            phi, fields, grads)
        weights.append(float(w[1]))
    assert weights == pytest.approx([1.0, 0.5])


def test_steady_residual_is_independent_of_pseudo_time(tmp_path):
    s = plug_flow(tmp_path, "residual")
    # 輸送する非ゼロ種のすべてに勾配を付け、組成の和を保つ。
    inert = s.Y[s.inert_index]
    for name in ("O2", "H2"):
        y = s.Y[s.species.index(name)]
        inert.internal[0] += 0.2 * y.internal[0]
        y.internal[0] *= 0.8
        y.correct_boundary_conditions()
    inert.correct_boundary_conditions()
    s.update_properties()
    for field in s.Y:
        field.store_old_time()
    s.rho_old = s.rho.cells.clone()
    logs = []
    for dt in (1e-14, 1.0):
        for field in s.Y:
            field.assign(field.old.internal.clone())
        s.dt = dt
        log = StepLog(0, dt, 0)
        s.solve_species(True, log, deferred=True)
        logs.append(log)
    assert logs[0].residuals["Yi"] < 1e-6
    assert logs[0].monitors["steady_Yi"] > 1e-6
    assert logs[0].monitors["steady_Yi"] == logs[1].monitors["steady_Yi"]


def test_deferred_returns_the_evaluated_state_even_at_iteration_limit(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "return_state", energy=True)
    with pytest.raises(ValueError, match="limiter_strategy"):
        s.solve_steady(limiter_strategy="invalid")
    samples = []
    conv = s._conv_weights_now

    def record(key, *args):
        if key == "div(phi,Yi_h)":
            samples.append((s._Y_matrix(), s.T.internal.clone(), s._catalytic_theta().clone()))
        return conv(key, *args)

    monkeypatch.setattr(s, "_conv_weights_now", record)
    with pytest.warns(UserWarning, match="not converged"):
        logs = s.solve_steady(limiter_strategy="deferred", max_iterations=3, freeze_limiter_after=1,
                              stall_iterations=1, max_refreshes=0)
    assert len(samples) == len(logs) == 3
    assert not torch.equal(samples[0][0], samples[-1][0])
    torch.testing.assert_close((s._Y_matrix(), s.T.internal, s._catalytic_theta()), samples[-1], atol=0, rtol=0)
    assert s._frozen_weights is None
