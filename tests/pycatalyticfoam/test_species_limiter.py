"""定常用の化学種流束。制限値が不定になる点でも面の組成を直接検査する。"""

import math
from itertools import pairwise

import pytest
import torch

from pycatalyticfoam._deferred import correction_coefficient, defer_correction, steady_residual
from pycatalyticfoam._species_limiter import _balanced, species_weights
from pyopenfoam import fvc, fvm
from pyopenfoam.schemes import upwind_weights

from ._cases import plug_flow
from .test_deferred import _channel


def test_correction_is_bounded_conservative_and_species_symmetric():
    # 同符号・逆符号・片側の補正が 0・一様な列を含む。1 列目の補正は種別のままでは閉じない。
    d = torch.tensor([[2., 2., 0., 0.], [-1., -1., 1., 0.], [-1., -1., -1., 0.]], dtype=torch.float64)
    g = torch.tensor([[2., -2., 0., 0.], [1., 1., 1., 0.], [-3., 1., -1., 0.]], dtype=d.dtype)
    lam = _balanced(d, g)
    q = lam * d
    assert ((lam >= 0) & (lam <= 1)).all()
    assert q.sum(dim=0).abs().max() < 1e-14
    assert q[0, 0] > 0
    assert q[1, 2] == 1
    assert (q[:, 1] == 0).all()
    torch.testing.assert_close(q[:, 0], d.new_tensor([1., 0., -1.]))
    order = [2, 0, 1]
    torch.testing.assert_close(_balanced(d[order], g[order]) * d[order], q[order])
    torch.testing.assert_close(_balanced(-d, -g), lam)
    torch.testing.assert_close(_balanced(d * 1e-30, g * 1e-30), lam)


def test_trace_crossing_and_reversed_flow():
    m, a = _channel(3)
    b, inert = a.copy(), a.copy()
    phi = m.Sf[:, 0]
    fields = [a, b, inert]
    faces = []
    for eps in (-1e-12, 0., 1e-12):
        a.assign(torch.tensor([0.1, 0.2, 0.3], dtype=m.dtype))
        b.assign(torch.tensor([0.5, 0.38, 0.28 - eps], dtype=m.dtype))
        inert.assign(1 - a.internal - b.internal)
        grads = [fvc.grad(f, upwind_weights(m, phi)).internal for f in fields]
        w = species_weights(m, phi, fields, grads, "balanced", steady=True)
        assert (w[:, m.n_internal_faces:] == 1).all()
        owner = torch.stack([f.internal[1] for f in fields])
        neighbour = torch.stack([f.internal[2] for f in fields])
        faces.append(w[:, 1] * owner + (1 - w[:, 1]) * neighbour)
        assert abs(float(faces[-1].sum()) - 1) < 1e-15
        # 逆向きでは勾配を右から取る。右を一様とすれば風上に戻る。
        for g in grads:
            g[2] = 0
        assert (species_weights(m, -phi, fields, grads, "balanced", steady=True)[:, 1] == 0).all()
    assert (faces[0] - faces[-1]).abs().max() < 1e-11
    assert faces[1][0] > 0.24


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("trace", [0., 1e-5])
def test_balanced_does_not_export_an_absent_species(sign, trace):
    m, a = _channel(2)
    b, inert = a.copy(), a.copy()
    phi = sign * m.Sf[:, 0]
    up, down = (0, 1) if sign > 0 else (1, 0)
    a.internal[up], a.internal[down] = trace, 0.5
    b.internal[up], b.internal[down] = 0.1, 0.2
    inert.assign(1 - a.internal - b.internal)
    fields = [a, b, inert]
    # 空の風上セルにも正の勾配がある。ほかの種の高次補正は残す。
    grads = [torch.full_like(m.C, sign * g) for g in (1., 0.2, -1.2)]
    w = species_weights(m, phi, fields, grads, "balanced", steady=True)
    y = torch.stack([f.internal for f in fields])
    face = w[:, 0] * y[:, 0] + (1 - w[:, 0]) * y[:, 1]
    assert trace <= face[0] <= 2 * trace + 1e-16
    if not trace:
        assert face[0] == 0
    assert face[1] > y[1, up]
    assert abs(float(face.sum()) - 1.) < 1e-15
    # 非定常の従来の補正には定常専用の制限を加えない。
    old = species_weights(m, phi, fields, grads, "balanced", steady=False)
    assert old[0, 0] == m.weights[0]
    matrix = fvm.div(phi, a, w[0])
    before = matrix.residual_field()
    defer_correction(matrix, correction_coefficient(phi[:1], w[0, :1]), balanced_flux=phi[:1])
    torch.testing.assert_close(matrix.residual_field(), before, rtol=0, atol=1e-15)
    assert (matrix.source == 0).all()
    assert (matrix.upper <= 0).all() and (matrix.lower <= 0).all()
    a.internal[up] += 0.03
    correction = (matrix.residual_field() - fvm.div(phi, a, w[0]).residual_field()) * m.V
    assert correction[down] < 0 < correction[up] and abs(float(correction.sum())) < 1e-15


def _smooth_error(n):
    m, y = _channel(n)
    other = y.copy()
    phi, gamma = m.Sf[:, 0], torch.full_like(m.magSf, 0.25)
    grad_w = upwind_weights(m, phi)
    for _ in range(100):
        g = fvc.grad(y, grad_w).internal
        other.internal = 1 - y.internal
        w = species_weights(m, phi, [y, other], [g, -g], "balanced", steady=True)[0]
        a = fvm.div(phi, y, w) - fvm.laplacian(gamma, y)
        if steady_residual(a) < 1e-12:
            break
        ni = m.n_internal_faces
        defer_correction(a, correction_coefficient(phi[:ni], w[:ni]), balanced_flux=phi[:ni])
        a.solve({"solver": "direct"})
    else:
        pytest.fail("fresh steady residual did not converge")
    exact = 0.2 + 0.5 * torch.expm1(4 * m.C[:, 0]) / math.expm1(4)
    return float((y.internal - exact).square().mean().sqrt())


def test_advection_diffusion_order():
    errors = [_smooth_error(n) for n in (32, 64, 128)]
    assert min(math.log2(a / b) for a, b in pairwise(errors)) > 1.9


def test_steady_returns_state_used_by_limiter(tmp_path, monkeypatch):
    from pycatalyticfoam import transport

    solver = plug_flow(tmp_path, "balanced", energy=True)
    samples = []

    def record(mesh, flux, fields, grads, name, *, steady):
        assert name == "balanced" and steady
        samples.append(solver._Y_matrix())
        return species_weights(mesh, flux, fields, grads, name, steady=steady)

    monkeypatch.setattr(transport, "species_weights", record)
    with pytest.warns(UserWarning, match="not converged"):
        logs = solver.solve_steady(limiter_strategy="balanced", max_iterations=3, freeze_limiter_after=1)
    assert len(samples) == len(logs) == 3
    assert not torch.equal(samples[0], samples[-1])
    torch.testing.assert_close(solver._Y_matrix(), samples[-1], atol=0, rtol=0)
    assert solver._frozen_weights is None
