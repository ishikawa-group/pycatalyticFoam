"""バッチ Radau IIA（pyopensmoke.ode.solve_batch）を scipy と解析解で確かめる。"""

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from pyopensmoke.ode import batched_jacobian, solve_batch


def robertson(t, y, k1, k2, k3):
    """Robertson の硬い化学反応系（k はバッチ要素ごとに変えられる）。"""
    y1, y2, y3 = y[:, 0], y[:, 1], y[:, 2]
    return torch.stack([
        -k1 * y1 + k3 * y2 * y3,
        k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3,
        k2 * y2 * y2,
    ], dim=1)


def test_robertson_batch_matches_scipy():
    k1 = torch.tensor([0.04, 0.08, 0.02], dtype=torch.float64)
    k2 = torch.tensor([3e7, 1e7, 3e7], dtype=torch.float64)
    k3 = torch.tensor([1e4, 1e4, 3e4], dtype=torch.float64)
    y0 = torch.tensor([[1.0, 0.0, 0.0]] * 3, dtype=torch.float64)
    t_end = torch.tensor([40.0, 1.0, 400.0], dtype=torch.float64)  # 要素ごとに終端時刻も変える
    y, stats = solve_batch(lambda t, y: robertson(t, y, k1, k2, k3), y0, 0.0, t_end, rtol=1e-7, atol=1e-12,
                           return_stats=True)
    for b in range(3):
        ref = solve_ivp(
            lambda t, y: robertson(t, torch.tensor(y)[None], k1[b], k2[b], k3[b])[0].numpy(),
            (0.0, float(t_end[b])), [1.0, 0.0, 0.0], method="Radau", rtol=1e-11, atol=1e-16,
        ).y[:, -1]
        rel = np.abs(y[b].numpy() - ref) / (np.abs(ref) + 1e-12)
        assert rel.max() < 2e-5, (b, rel)
    assert bool((stats.n_accepted > 0).all())


def test_linear_stiff_exact_solution():
    """dy/dt = A y（固有値 -1, -1e4）を解析解と比べる。"""
    lam = torch.tensor([-1.0, -1.0e4], dtype=torch.float64)

    def rhs(t, y):
        return y * lam

    y0 = torch.tensor([[1.0, 1.0], [2.0, 0.5]], dtype=torch.float64)
    y = solve_batch(rhs, y0, 0.0, 0.5, rtol=1e-8, atol=1e-14)
    exact = y0 * torch.exp(lam * 0.5)
    assert torch.allclose(y[:, 0], exact[:, 0], rtol=1e-7)
    assert float(y[:, 1].abs().max()) < 1e-12


def test_jacobian_modes_agree():
    k1 = torch.tensor([0.04], dtype=torch.float64)
    k2 = torch.tensor([3e7], dtype=torch.float64)
    k3 = torch.tensor([1e4], dtype=torch.float64)
    y = torch.tensor([[0.9, 1e-5, 0.1]], dtype=torch.float64)
    t = torch.zeros(1, dtype=torch.float64)

    def rhs(t, y):
        return robertson(t, y, k1, k2, k3)

    J1 = batched_jacobian(rhs, t, y, "vmap")
    J2 = batched_jacobian(rhs, t, y, "jvp")
    J3 = batched_jacobian(rhs, t, y, "fd")
    assert torch.allclose(J1, J2)
    assert torch.allclose(J1, J3, rtol=1e-5, atol=1e-3)


def test_bounds_are_applied():
    """y_min で切り詰めると負の値が出ない（上流 OpenSMOKE の yMin と同じ扱い）。"""
    def rhs(t, y):
        return -1.0e3 * torch.ones_like(y)  # 線形に減少し 0 を下回る

    y0 = torch.ones(2, 1, dtype=torch.float64)
    y = solve_batch(rhs, y0, 0.0, 1.0, y_min=torch.zeros(1, dtype=torch.float64))
    assert float(y.min()) >= 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA なし")
def test_robertson_cuda():
    dev = "cuda"
    k1 = torch.tensor([0.04], dtype=torch.float64, device=dev)
    k2 = torch.tensor([3e7], dtype=torch.float64, device=dev)
    k3 = torch.tensor([1e4], dtype=torch.float64, device=dev)
    y0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    y_gpu = solve_batch(lambda t, y: robertson(t, y, k1, k2, k3), y0, 0.0, 40.0)
    y_cpu = solve_batch(lambda t, y: robertson(t, y, k1.cpu(), k2.cpu(), k3.cpu()), y0.cpu(), 0.0, 40.0)
    assert torch.allclose(y_gpu.cpu(), y_cpu, rtol=1e-10)


def test_bdf_batch_matches_scipy_bdf_step_for_step():
    """要素ごとに終端時刻が違うバッチで、scipy の BDF と同じステップ数・同じ解（丸め誤差まで）。"""
    def rob(t, y):
        return torch.stack([-0.04 * y[:, 0] + 1e4 * y[:, 1] * y[:, 2],
                            0.04 * y[:, 0] - 1e4 * y[:, 1] * y[:, 2] - 3e7 * y[:, 1] ** 2,
                            3e7 * y[:, 1] ** 2], dim=1)

    y0 = torch.tensor([[1.0, 0.0, 0.0]] * 3, dtype=torch.float64)
    t1 = torch.tensor([1.0, 40.0, 1e4], dtype=torch.float64)
    y, st = solve_batch(rob, y0, 0.0, t1, rtol=1e-8, atol=1e-12, return_stats=True, method="bdf")
    for b in range(3):
        ref = solve_ivp(lambda t, yy: rob(t, torch.tensor(yy)[None])[0].numpy(), (0, float(t1[b])), y0[b].numpy(),
                        method="BDF", rtol=1e-8, atol=1e-12)
        assert int(st.n_accepted[b]) == len(ref.t) - 1
        np.testing.assert_allclose(y[b].numpy(), ref.y[:, -1], rtol=1e-12, atol=1e-14)


def test_unsupported_ode_settings_do_not_change_method_silently():
    from pyopensmoke.bdf import solve_batch_bdf

    y0 = torch.ones((1, 1), dtype=torch.float64)
    with pytest.raises(ValueError, match="Jacobian"):
        batched_jacobian(torch.mul, y0[:, 0], y0, method="typo")
    with pytest.raises(TypeError):
        solve_batch_bdf(torch.mul, y0, 0, .1, typo=42)
    with pytest.raises(ValueError, match="radau_linalg"):
        solve_batch(torch.mul, y0, 0, .1, method="bdf", radau_linalg="reuse")


@pytest.mark.parametrize("method", ["radau", "bdf"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_nonfinite_initial_step_is_rejected_before_iteration(method, device):
    from pyopensmoke.ode import IntegrationError

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    y = torch.ones(2, 1, dtype=torch.float64, device=device)

    def rhs(t, state):
        return torch.where(t[:, None] > 0, float("nan"), -state)

    with pytest.raises(IntegrationError, match="nonfinite initial step"):
        solve_batch(rhs, y, 0., 1., method=method, max_iterations=2)
    # 区間長ゼロの行は初期刻みを使わない。
    result = solve_batch(lambda t, z: -z, y, 0., y.new_tensor([0., .1]), method=method)
    assert result[0, 0] == 1. and result[1, 0] < 1.
