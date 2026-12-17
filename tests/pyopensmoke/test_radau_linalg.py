import pytest
import torch

from pyopensmoke import ode


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("n", [13, 27])
def test_warp_substitution_with_pivots(dtype, n):
    from pyopensmoke import _radau_warp

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.version.cuda is None or _radau_warp._kernel(device, dtype, n) is None:
        pytest.skip("optional CUDA runtime compiler unavailable")
    gen = torch.Generator(device="cuda").manual_seed(483)
    a = torch.randn(11, n, n, device="cuda", dtype=dtype, generator=gen)
    a += 32 * torch.eye(n, device=a.device)
    a = a.roll(9, dims=1)  # row cycles, including swaps through previously swapped rows
    lu, piv = torch.linalg.lu_factor(a)
    rhs = torch.randn(11, 2 * n + 1, device=a.device, dtype=dtype, generator=gen)[:, 1::2, None]
    reference = torch.linalg.lu_solve(lu, piv, rhs)
    x = _radau_warp.lu_solve(lu, piv, rhs)
    torch.testing.assert_close(x, reference, rtol=2e-13, atol=2e-15)
    if dtype == torch.complex128:
        diagonal = torch.eye(n, device=a.device, dtype=dtype)[None].mT
        diagonal.diagonal(dim1=1, dim2=2).fill_(complex(1e308, 1e308))
        piv = torch.arange(1, n + 1, device=a.device, dtype=torch.int32)[None]
        rhs = torch.full((1, n, 1), complex(1e308, 1e308), device=a.device, dtype=dtype)
        torch.testing.assert_close(_radau_warp.lu_solve(diagonal, piv, rhs), torch.ones_like(rhs))


def test_partial_factor_reuse_and_jacobian_refresh():
    dtype = torch.float64
    b, n = 8, 3
    h = torch.ones(b, dtype=dtype)
    active = torch.ones(b, dtype=torch.bool)
    jac = torch.arange(b*n*n, dtype=dtype).reshape(b, n, n) / 100
    eye = torch.eye(n, dtype=dtype)
    cache = ode._RadauLUCache()

    def matrices():
        inv_h = eye / h[:, None, None]
        return ode.MU_REAL*inv_h-jac, ode.MU_CR*inv_h-jac, ode.MU_CI*inv_h

    cache.factor(*matrices(), h, active)
    h = h.clone()
    h[2] *= 0.75
    jac[5] *= 2
    cache.invalidate(torch.arange(b) == 5)
    active[7] = False
    h[7] *= 2
    real, re, im = matrices()
    cached, rebuilt = cache.factor(real, re, im, h, active)
    assert rebuilt
    for matrix, factors in zip((real, torch.complex(re, im)), cached):
        rhs = torch.ones(b, n, 1, dtype=matrix.dtype)
        torch.testing.assert_close(torch.linalg.lu_solve(*factors, rhs)[active],
                                   torch.linalg.solve(matrix[active], rhs[active]))
    _, rebuilt = cache.factor(*matrices(), h, active)
    assert not rebuilt


def test_reuse_option_through_solve_batch(monkeypatch):
    t1 = torch.tensor([0.0, 0.03, 0.2, 0.5], dtype=torch.float64)
    initial = torch.ones(len(t1), 2, dtype=t1.dtype)
    rate = torch.tensor([1.0, 100.0], dtype=t1.dtype)

    def rhs(t, y):
        return -rate * y.square()

    reference = ode.solve_batch(rhs, initial, 0, t1, radau_linalg="torch")
    monkeypatch.setenv("PYOPENSMOKE_RADAU_LINALG", "warp-reuse")
    result = ode.solve_batch(rhs, initial, 0, t1)
    torch.testing.assert_close(result, reference, rtol=2e-12, atol=1e-14)
