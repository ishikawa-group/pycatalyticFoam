"""薄層の電位 [V] を、独立に組み立てた SciPy の疎行列直接解と比較する。"""

import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from pyopenfoam.linesolve import SymmetricLduSolver
from pyopenfoam.solvers import LduAddressing


def _layers():
    # 1 mm × 100 µm × 4 µm のセル。番号順に依存しないように並べ替える。
    shape = (5, 3, 6)
    h = np.array([1e-3, 1e-4, 4e-6])
    cells = np.random.default_rng(42).permutation(np.prod(shape)).reshape(shape)
    xyz = np.column_stack(np.unravel_index(np.argsort(cells.ravel()), shape))
    sigma = np.where(xyz[:, 2] < 3, 15.0, 20000.0)  # [S/m]
    faces = []
    for axis in range(3):
        layer = np.moveaxis(cells, axis, 0)
        i, j = layer[:-1].ravel(), layer[1:].ravel()
        # 調和平均 × 面積 / 中心間距離 [S]
        g = 2 / (1 / sigma[i] + 1 / sigma[j]) * h.prod() / h[axis] ** 2
        faces.append((np.minimum(i, j), np.maximum(i, j), -g))
    o, n, lower = (np.concatenate(part) for part in zip(*faces))
    diag = -np.bincount(o, lower, cells.size) - np.bincount(n, lower, cells.size)
    # 上下面は固定電位。反応項 [S] は面内でも変化する。
    wall = np.isin(xyz[:, 2], [0, shape[2] - 1])
    diag[wall] += 2 * sigma[wall] * h.prod() / h[2] ** 2
    diag += (xyz[:, 2] == 1) * (1 + xyz[:, 0]) * 0.01
    addr = LduAddressing(torch.from_numpy(o), torch.from_numpy(n), cells.size)
    return addr, torch.from_numpy(xyz * h), torch.from_numpy(diag), torch.from_numpy(lower)


def _direct(addr, diag, lower, b):
    o, n = addr.owner.numpy(), addr.neighbour.numpy()
    idx = np.arange(addr.n_cells)
    a = coo_matrix((np.concatenate((diag, lower, lower)), (np.r_[idx, o, n], np.r_[idx, n, o])))
    return torch.from_numpy(splu(a.tocsc()).solve(b.numpy().T).T)


@pytest.mark.parametrize("mode", ["auto", "line", "jacobi"])
def test_layered_jump(mode):
    addr, centres, d, l = _layers()
    pc = SymmetricLduSolver(addr, centres, preconditioner=mode)
    pc.update(d, l)
    assert pc.preconditioner == ("separable" if mode == "auto" else mode)
    b = torch.sin(torch.arange(len(d), dtype=d.dtype))
    x0 = torch.full_like(d, 1.1)
    x, info = pc.solve(b, x0, tol=1e-11)
    assert info.converged and not info.breakdown
    torch.testing.assert_close(x, _direct(addr, d, l, b), rtol=0, atol=1e-10)
    assert torch.all(x0 == 1.1)


def _solve_updates(device):
    addr, c, d, l = _layers()
    grid = LduAddressing(addr.owner.to(device), addr.neighbour.to(device), addr.n_cells)
    pc = SymmetricLduSolver(grid, c.to(device))
    pc.update(d.to(device), l.to(device))
    # 別々の電流分布と、最初から収束している系を同時に渡す。
    b = torch.stack((torch.sin(d), torch.zeros_like(d), torch.cos(d)))
    d = d + (c[:, 2] < 8e-6) * 0.05
    pc.update(d.to(device))
    x, info = pc.solve(b.to(device), tol=1e-12)
    assert info[1].n_iterations == 0
    assert all(v.converged for v in info)
    torch.testing.assert_close(x.cpu(), _direct(addr, d, l, b), rtol=0, atol=1e-10)
    # 面係数も変更。分解を更新し、新しい真の残差で停止する。
    l = 0.93 * l
    pc.update(d.to(device), l.to(device))
    y, info = pc.solve(b.to(device), x, tol=1e-11)
    assert all(v.converged for v in info)
    torch.testing.assert_close(y.cpu(), _direct(addr, d, l, b), rtol=0, atol=1e-10)
    return y.cpu()


def test_diagonal_and_face_updates():
    _solve_updates("cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が必要")
def test_cuda_matches_cpu():
    torch.testing.assert_close(_solve_updates("cuda"), _solve_updates("cpu"), rtol=0, atol=1e-10)


def test_irregular_and_stopping():
    # 三角形を含む非構造の接続。平行な列をたどれない場合も同じ方程式を解く。
    addr = LduAddressing(torch.tensor([0, 0, 1, 1]), torch.tensor([1, 2, 2, 3]), 4)
    d = torch.full((4,), 5.0, dtype=torch.float64)
    l = torch.tensor([-1.0, -0.5, -0.25, -2.0], dtype=d.dtype)
    b = torch.arange(4, dtype=d.dtype)
    for c in (None, torch.arange(12, dtype=d.dtype).reshape(4, 3)):
        pc = SymmetricLduSolver(addr, c)
        pc.update(d, l)
        assert pc.preconditioner == "jacobi"
        x, info = pc.solve(b, max_iter=0)
        assert info.n_iterations == 0 and not info.converged
        x, info = pc.solve(b, x, max_iter=1)
        assert info.n_iterations == 1 and not info.converged
        x, info = pc.solve(b, x, tol=0, rel_tol=1e-12)
        assert info.converged and info.final_residual <= 1e-12 * info.initial_residual
        torch.testing.assert_close(x, _direct(addr, d, l, b), rtol=0, atol=1e-12)
        _, info = pc.solve(b, x)
        assert info.n_iterations == 0 and info.converged


def test_unequal_columns_and_gaps():
    # 3 セルの列に切れ目があり、隣の列は 2 セル。列間には斜めの面もある。
    c = torch.tensor([[0, 0, 1], [1, 0, 1], [0, 0, 3], [0, 0, 0], [1, 0, 0]], dtype=torch.float64)
    addr = LduAddressing(torch.tensor([0, 0, 1, 1, 3]), torch.tensor([1, 3, 2, 4, 4]), 5)
    pc = SymmetricLduSolver(addr, c)
    d = torch.tensor([6, 8, 2, 6, 8], dtype=c.dtype)
    l = torch.tensor([-1, -4, -1, -5, -1], dtype=c.dtype)
    b = torch.stack((d, 2 * l))
    pc.update(d, l)
    assert pc.preconditioner == "line"
    x, logs = pc.solve(b)
    assert all(v.converged for v in logs)
    torch.testing.assert_close(x, _direct(addr, d, l, b), rtol=0, atol=1e-12)


def test_update_contract_and_breakdown():
    addr = LduAddressing(torch.tensor([0]), torch.tensor([1]), 2)
    pc = SymmetricLduSolver(addr)
    d = torch.ones(2, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        pc.solve(d)
    with pytest.raises(ValueError):
        pc.update(d)
    with pytest.raises(ValueError):
        pc.update(d.float(), d[:1])
    # 非正定値の例。負の曲率を検出して打ち切る。
    pc.update(d, -2 * d[:1])
    x, info = pc.solve(d)
    assert info.breakdown and not info.converged
    assert torch.isfinite(x).all()


def test_flat_axis_with_rounding_noise_keeps_separable():
    """2 次元の格子（厚さ方向の中心の座標が丸め誤差だけ違う）でも、その軸を 1 つの座標と見なす。"""
    from pyopenfoam.linesolve import _coordinates

    _, centres, _, _ = _layers()
    c = centres.clone()
    c[:, 1] = 0.5e-3 + torch.randn(len(c), dtype=c.dtype) * 1e-19
    x, y, z = _coordinates(c)
    assert y.max() == 0 and x.max() == 4 and z.max() == 5


@pytest.mark.parametrize("mode", ["auto", "jacobi"])
def test_bicgstab_convection_diffusion(mode):
    """非対称（流路の向きの風上の対流 + 薄層の拡散）の式を BiCGStab で解き、直接解と比べる。"""
    from pyopenfoam.linesolve import LduBiCGStab

    addr, centres, d, l = _layers()
    o, n = addr.owner.numpy(), addr.neighbour.numpy()
    xo, xn = centres[o, 0].numpy(), centres[n, 0].numpy()
    # x 向きの流れ（質量流束 F > 0）を風上で：owner → neighbour が下流なら neighbour の行の lower に −F
    F = np.where(xn > xo, 1.0, np.where(xn < xo, -1.0, 0.0)) * 0.3 * float(np.abs(l.numpy()).max())
    lower = l.numpy() - np.maximum(F, 0.0)  # A[n, o]
    upper = l.numpy() - np.maximum(-F, 0.0)  # A[o, n]
    diag = d.numpy() + np.bincount(o, np.maximum(F, 0.0), len(d)) + np.bincount(n, np.maximum(-F, 0.0), len(d))
    lower_t, upper_t, diag_t = torch.from_numpy(lower), torch.from_numpy(upper), torch.from_numpy(diag)
    solver = LduBiCGStab(addr, centres, preconditioner=mode)
    solver.update(diag_t, lower_t, upper_t)
    b = torch.cos(torch.arange(len(d), dtype=d.dtype))
    x, info = solver.solve(b, torch.zeros_like(b), tol=1e-12, max_iter=2000)
    assert info.converged and not info.breakdown
    idx = np.arange(addr.n_cells)
    a = coo_matrix((np.concatenate((diag, lower, upper)), (np.r_[idx, n, o], np.r_[idx, o, n])))
    ref = torch.from_numpy(splu(a.tocsc()).solve(b.numpy()))
    torch.testing.assert_close(x, ref, rtol=0, atol=1e-9 * float(ref.abs().max()))
    if mode == "auto":
        assert solver.preconditioner == "separable"


def test_cross_section_cap():
    """断面のセル数が上限を超える格子は変数分離にしない（上限は既定でデバイスごと）。"""
    from pyopenfoam.linesolve import max_cross_section

    addr, centres, _, _ = _layers()  # 断面 3 × 6 = 18 セル
    assert SymmetricLduSolver(addr, centres).preconditioner == "separable"
    assert SymmetricLduSolver(addr, centres, max_cross=18).preconditioner == "separable"
    assert SymmetricLduSolver(addr, centres, max_cross=17).preconditioner == "line"
    assert max_cross_section("cpu") == 2048 and max_cross_section("cuda") > 2048


def test_refactor_policy():
    from pyopenfoam.linesolve import RefactorPolicy

    p = RefactorPolicy(every=3, growth=1.5, slack=2)
    assert p.due()
    p.record(10, True)
    assert not p.due()
    p.record(17, False)  # 1.5 × 10 + 2 = 17 以下は使い回す
    assert not p.due()
    p.record(18, False)
    assert p.due()  # 反復が増えた
    p.record(12, True)
    p.record(12, False)
    p.record(12, False)
    assert p.due() and p.count == 2  # every 回解いた
    with pytest.raises(ValueError):
        RefactorPolicy(every=0)


def test_solve_reusing_retries_with_fresh_preconditioner():
    """古い係数の前処理で収束しなければ、作り直して解き直す。"""
    from pyopenfoam.linesolve import RefactorPolicy, solve_reusing

    addr, centres, d, l = _layers()
    pc = SymmetricLduSolver(addr, centres)
    policy = RefactorPolicy()
    b = torch.sin(torch.arange(len(d), dtype=d.dtype))
    _, _, ok = solve_reusing(pc, policy, (d, l), b, tol=1e-11, max_iter=50)
    assert ok and policy.count == 1
    # 面の係数を 1/50 にする：使い回した前処理では 25 回、作り直すと 5 回。10 回で打ち切ると作り直して届く
    d2, l2 = d, l * 0.02
    x, _, ok = solve_reusing(pc, policy, (d2, l2), b, tol=1e-11, max_iter=10)
    assert ok and policy.count == 2 and policy.since == 1
    torch.testing.assert_close(x, _direct(addr, d2, l2, b), rtol=0, atol=1e-10)
    # 小さな変化なら使い回す
    _, _, ok = solve_reusing(pc, policy, (d2 * 1.001, l2), b, x, tol=1e-11, max_iter=50)
    assert ok and policy.count == 2 and policy.since == 2


def test_updates_keep_storage():
    # CUDA グラフは記録したときの番地を読むので、係数と前処理を更新しても記憶領域を変えない。
    addr, xyz, diag, lower = _layers()
    pc = SymmetricLduSolver(addr, xyz)
    pc.update(diag, lower)
    assert pc.preconditioner == "separable"
    before = pc._graph_inputs()
    b = torch.ones(addr.n_cells, dtype=diag.dtype)
    pc.update(diag * 1.1, lower * 0.9)
    assert pc._graph_inputs() == before
    x, info = pc.solve(b)
    assert info.converged
    torch.testing.assert_close(x, _direct(addr, diag * 1.1, lower * 0.9, b), rtol=0, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が必要")
def test_cuda_graph_matches_eager():
    # 決定的な演算では、反復を CUDA グラフで再生しても記録しない場合とビット単位で同じ。右辺 2 本、反復の上限が
    # 4 の倍数でない場合、係数の更新（前処理の作り直し）の後の再生も確かめる。
    addr, xyz, diag, lower = _layers()
    addr = LduAddressing(addr.owner.cuda(), addr.neighbour.cuda(), addr.n_cells)
    xyz, diag, lower = xyz.cuda(), diag.cuda(), lower.cuda()
    b = torch.stack((torch.ones_like(diag), torch.linspace(-1, 1, addr.n_cells, dtype=diag.dtype, device="cuda")))
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        results = {}
        for graph in (False, True):
            pc = SymmetricLduSolver(addr, xyz, cuda_graph=graph)
            out = []
            for k, (d, l) in enumerate(((diag, lower), (diag * 1.3, lower), (diag, lower * 0.7))):
                pc.update(d, l)
                for rhs, max_iter in ((b, 1000), (b[0], 1000), (b, 6)):
                    x, info = pc.solve(rhs, max_iter=max_iter)
                    infos = info if isinstance(info, list) else [info]
                    out.append((x.cpu(), [(i.n_iterations, i.converged, i.final_residual) for i in infos]))
            results[graph] = out
            assert not pc._graph_failed
            if graph:
                assert pc._graphs  # 記録して使った
        for (xa, ia), (xb, ib) in zip(results[False], results[True]):
            assert torch.equal(xa, xb) and ia == ib
    finally:
        torch.use_deterministic_algorithms(deterministic)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が必要")
def test_cuda_graph_bicgstab_matches_eager():
    # 非対称の行列の BiCGStab でも、反復を CUDA グラフで再生した結果が記録しない場合とビット単位で同じ
    # （初期値あり・なし、反復の上限が 4 の倍数でない場合、係数の更新の後）。
    from pyopenfoam.linesolve import LduBiCGStab

    addr, xyz, diag, lower = _layers()
    addr = LduAddressing(addr.owner.cuda(), addr.neighbour.cuda(), addr.n_cells)
    xyz, diag, lower = xyz.cuda(), diag.cuda(), lower.cuda()
    upper = lower * 1.2
    diag = diag - 0.2 * lower.new_zeros(addr.n_cells).index_add(0, addr.owner, lower)  # 対角優位を保つ
    b = torch.linspace(-1, 1, addr.n_cells, dtype=diag.dtype, device="cuda")
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        results = {}
        for graph in (False, True):
            solver = LduBiCGStab(addr, xyz, cuda_graph=graph)
            out = []
            for d, lo, up in ((diag, lower, upper), (diag * 1.3, lower, upper), (diag, lower * 0.7, upper)):
                solver.update(d, lo, up)
                for x0, max_iter in ((None, 1000), (torch.ones_like(b), 1000), (None, 6)):
                    x, info = solver.solve(b, x0, tol=1e-12, max_iter=max_iter)
                    out.append((x.cpu(), info.n_iterations, info.converged, info.final_residual))
            results[graph] = out
            assert not solver._graph_failed
            if graph:
                assert solver._graph is not None
        for a, c in zip(results[False], results[True]):
            assert torch.equal(a[0], c[0]) and a[1:] == c[1:]
    finally:
        torch.use_deterministic_algorithms(deterministic)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が必要")
def test_cuda_graph_capture_failure_falls_back():
    # 記録中に使えない演算（ホストとの同期）があると記録に失敗する。その解き手は記録せずに解き続け、
    # 同じプロセスのほかの解き手は記録して使える。
    addr, xyz, diag, lower = _layers()
    addr = LduAddressing(addr.owner.cuda(), addr.neighbour.cuda(), addr.n_cells)
    xyz, diag, lower = xyz.cuda(), diag.cuda(), lower.cuda()
    b = torch.linspace(-1, 1, addr.n_cells, dtype=diag.dtype, device="cuda")

    class Failing(SymmetricLduSolver):
        def _step(self, s, first):
            if torch.cuda.is_current_stream_capturing():
                float(s.r.sum())  # 記録中の同期は許されない
            super()._step(s, first)

    pc = Failing(addr, xyz)
    ref = SymmetricLduSolver(addr, xyz, cuda_graph=False)
    for scale in (1.0, 1.3):
        pc.update(diag * scale, lower)
        ref.update(diag * scale, lower)
        x, info = pc.solve(b)
        xr, _ = ref.solve(b)
        assert pc._graph_failed and not pc._graphs and info.converged
        torch.testing.assert_close(x, xr, rtol=0, atol=1e-12)
    other = SymmetricLduSolver(addr, xyz)
    other.update(diag, lower)
    x, info = other.solve(b)
    assert info.converged and other._graphs and not other._graph_failed


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が必要")
def test_cuda_graph_line_preconditioner():
    # 線の前処理（列ごとのブロック Jacobi）でも記録して再生した結果が記録しない場合とビット単位で同じ。
    c = torch.tensor([[0, 0, 1], [1, 0, 1], [0, 0, 3], [0, 0, 0], [1, 0, 0]], dtype=torch.float64, device="cuda")
    addr = LduAddressing(torch.tensor([0, 0, 1, 1, 3], device="cuda"), torch.tensor([1, 3, 2, 4, 4], device="cuda"), 5)
    d = torch.tensor([6, 8, 2, 6, 8], dtype=c.dtype, device="cuda")
    l = torch.tensor([-1, -4, -1, -5, -1], dtype=c.dtype, device="cuda")
    b = torch.stack((d, 2 * l))
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        out = []
        for graph in (False, True):
            pc = SymmetricLduSolver(addr, c, cuda_graph=graph)
            pc.update(d, l)
            assert pc.preconditioner == "line"
            out.append(pc.solve(b, tol=1e-14))
            if graph:
                assert pc._graphs and not pc._graph_failed
        assert torch.equal(out[0][0], out[1][0])
        assert [i.n_iterations for i in out[0][1]] == [i.n_iterations for i in out[1][1]]
    finally:
        torch.use_deterministic_algorithms(deterministic)
