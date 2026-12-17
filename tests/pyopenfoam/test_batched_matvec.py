"""化学種の行列積を融合しても、各系を同じ許容誤差まで解く。"""

import sys

import pytest
import torch

from pyopenfoam.solvers import LduAddressing, _batched_matvec, ldu_matvec_batched, solve_ldu_batched


def _system(device):
    # 256 の倍数でない行数、行ごとに異なる隣接数、非対称な係数。
    n = 269
    own = torch.arange(n - 1, device=device)
    addr = LduAddressing(torch.cat((own, own[:-2])), torch.cat((own + 1, own[:-2] + 3)), n)
    diag = torch.full((3, n), 4.0, device=device, dtype=torch.float64)
    lower = torch.full((3, len(addr.owner)), -0.75, device=device, dtype=diag.dtype)
    upper = lower * diag.new_tensor([[0.5], [1.0], [1.2]])
    exact = torch.sin(torch.arange(n, device=device, dtype=diag.dtype)[:, None] * diag.new_tensor([0, 1, 2])).T
    return addr, diag, lower, upper, exact


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_matvec_refreshes_coefficients(device):
    if device == "cuda":
        if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("requires NVIDIA CUDA SM80+")
        pytest.importorskip("triton")
    addr, diag, lower, upper, exact = _system(device)
    controls = {"batchedMatvec": "triton", "tolerance": 1e-12}
    for factor in (1.0, 0.3):
        lo = lower * factor
        b = ldu_matvec_batched(addr, diag, lo, upper, exact)
        mv = _batched_matvec(addr, diag, lo, upper, b, exact, controls)
        torch.testing.assert_close(mv(exact), b, rtol=1e-13, atol=1e-14)
        if device == "cuda":
            assert mv.__module__ == "pyopenfoam._ell"
        x, perfs = solve_ldu_batched(addr, diag, lo, upper, b, torch.zeros_like(b), controls)
        assert perfs[0].n_iterations == 0
        assert all(p.converged and p.final_residual < controls["tolerance"] for p in perfs)
        torch.testing.assert_close(x, exact, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_missing_triton_and_gradients_fall_back(monkeypatch):
    addr, diag, lower, upper, x = _system("cuda")
    controls = {"batchedMatvec": "triton"}
    monkeypatch.setitem(sys.modules, "pyopenfoam._ell", None)
    b = ldu_matvec_batched(addr, diag, lower, upper, x)
    if torch.version.cuda is not None and torch.cuda.get_device_capability()[0] >= 8:
        with pytest.warns(RuntimeWarning, match="Triton"):
            mv = _batched_matvec(addr, diag, lower, upper, b, x, controls)
        torch.testing.assert_close(mv(x), b)
    x.requires_grad_()
    mv = _batched_matvec(addr, diag, lower, upper, b, x, controls)
    assert torch.isfinite(torch.autograd.grad(mv(x).sum(), x)[0]).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_active_systems(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    addr, diag, lower, upper, exact = _system(device)
    b = ldu_matvec_batched(addr, diag, lower, upper, exact)
    controls = {"tolerance": 1e-11, "relTol": 1e-9}
    names = ["zero", "a", "b"]
    # 全部未収束、一部だけ収束済み（0 以外の初期値を含む）、全て収束済み。
    start = torch.zeros_like(b)
    start[1] = exact[1]
    for x0 in (torch.ones_like(b), torch.zeros_like(b), start, exact.contiguous()):
        args = addr, diag, lower, upper, b, x0
        ref, baseline = solve_ldu_batched(*args, controls, names)
        x, perfs = solve_ldu_batched(*args, dict(controls, batchedSystems="active"), names)
        torch.testing.assert_close(x, ref, rtol=1e-10, atol=1e-10)
        assert [p.field for p in perfs] == names
        for p, q in zip(perfs, baseline):
            assert p.converged and p.n_iterations == q.n_iterations
            assert p.initial_residual == pytest.approx(q.initial_residual)
            assert p.final_residual == pytest.approx(q.final_residual)


def test_batched_systems_accepts_only_all_or_active():
    addr, diag, lower, upper, exact = _system("cpu")
    b = ldu_matvec_batched(addr, diag, lower, upper, exact)
    args = addr, diag, lower, upper, b, torch.zeros_like(b)
    ref, _ = solve_ldu_batched(*args, {"tolerance": 1e-11})
    x, _ = solve_ldu_batched(*args, {"tolerance": 1e-11, "batchedSystems": "all"})
    torch.testing.assert_close(x, ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="batchedSystems"):
        solve_ldu_batched(*args, {"tolerance": 1e-11, "batchedSystems": "actve"})


@pytest.fixture
def fixed_reductions():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_polling_keeps_individual_stop_and_iteration_cap(device, fixed_reductions):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    addr, diag, lower, upper, exact = _system(device)
    b = ldu_matvec_batched(addr, diag, lower, upper, exact)
    for cap, start in ((3, torch.zeros_like(b)), (80, torch.zeros_like(b)), (80, exact.contiguous())):
        args = addr, diag, lower, upper, b, start
        ctrl = {"maxIter": cap, "tolerance": 1e-11, "batchedSystems": "active"}
        x, logs = solve_ldu_batched(*args, ctrl)
        other, polled = solve_ldu_batched(*args, {**ctrl, "_poll_eight": True})
        torch.testing.assert_close(other, x, rtol=0, atol=0)
        assert logs == polled
        assert max(p.n_iterations for p in logs) <= cap


@pytest.mark.gpu
def test_fused_update_matches_both_stop_branches(monkeypatch, fixed_reductions):
    if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA CUDA SM80+")
    pytest.importorskip("triton")
    from pyopenfoam import _ell

    calls = []
    original = _ell._bicg_update

    def capture(*args):
        calls.append(args[0].shape)
        return original(*args)

    monkeypatch.setattr(_ell, "_bicg_update", capture)
    addr, diag, lower, upper, exact = _system("cuda")
    b = ldu_matvec_batched(addr, diag, lower, upper, exact)
    args = addr, diag, lower, upper, b, torch.zeros_like(b)
    for systems in ("active", "all"):
        ctrl = {"tolerance": 1e-11, "batchedSystems": systems}
        x, logs = solve_ldu_batched(*args, ctrl)
        other, fused = solve_ldu_batched(*args, {**ctrl, "_fuse_update": True})
        torch.testing.assert_close(x, other, rtol=0, atol=0)
        assert logs == fused
    assert (2, 269) in calls and (3, 269) in calls


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("contiguous", [False, True])
def test_initial_norm_with_skipped_systems(device, fixed_reductions, contiguous):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    addr, diag, lower, upper, exact = _system(device)
    b = ldu_matvec_batched(addr, diag, lower, upper, exact)
    controls = {"batchedSystems": "active", "tolerance": 1e-11}
    args = diag, lower, upper, b, 0.1 * (exact.contiguous() if contiguous else exact)
    full, orig = solve_ldu_batched(addr, *args, controls)
    partial = tuple(a[1:] for a in args)
    x, perfs = solve_ldu_batched(addr, *partial, {**controls, "_initial_systems": (3, [1, 2])})
    torch.testing.assert_close(x, full[1:], rtol=0, atol=0)
    assert [p.initial_residual for p in perfs] == [p.initial_residual for p in orig[1:]]
    # 中間にゼロの系を挿入しても、元と同じ位置で縮約する。
    mid = tuple(a[[1, 0, 2]] for a in args)
    ref, refs = solve_ldu_batched(addr, *mid, controls)
    test, logs = solve_ldu_batched(addr, *(a[[0, 2]] for a in mid),
                                   {**controls, "_initial_systems": (3, [0, 2])})
    torch.testing.assert_close(test, ref[[0, 2]], rtol=0, atol=0)
    assert [p.initial_residual for p in logs] == [refs[i].initial_residual for i in (0, 2)]
    with pytest.raises(ValueError, match="initial_systems"):
        solve_ldu_batched(addr, *partial, {**controls, "_initial_systems": (1, [1, 2])})
