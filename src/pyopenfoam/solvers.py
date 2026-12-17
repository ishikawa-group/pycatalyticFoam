"""LDU 形式の疎行列に対する線形ソルバー。

OpenFOAM と同じ LDU 形式：内部面 f（owner P < neighbour N）について
``A[P,N] = upper[f]``、``A[N,P] = lower[f]``、対角 ``diag``。

収束判定は OpenFOAM の ``lduMatrix::solver::normFactor`` と ``solverPerformance::checkConvergence`` に合わせる：
    normFactor = Σ|A x − A x̄| + Σ|b − A x̄| + 1e-20   （x̄ は x の平均）
    残差 = Σ|b − A x| / normFactor
    収束：残差 < tolerance、または relTol > 0 かつ 残差 < relTol × 初期残差

前処理は GPU でも並列に動く対角（Jacobi）のみ。DIC/DILU/GAMG を指定された場合も Jacobi で代用する
（収束先は許容誤差の範囲で同じ。反復回数は OpenFOAM と異なる）。小規模問題の検証用に疎行列の直接法も持つ。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cache, cached_property, partial

import torch

__all__ = ["LduAddressing", "SolverPerformance", "ldu_matvec", "solve_ldu"]

_SMALL = 1.0e-20


@dataclass
class SolverPerformance:
    solver: str
    field: str
    initial_residual: float
    final_residual: float
    n_iterations: int
    converged: bool
    breakdown: bool = field(default=False, init=False)

    def __str__(self) -> str:
        return (
            f"{self.solver}:  Solving for {self.field}, Initial residual = {self.initial_residual:.6g}, "
            f"Final residual = {self.final_residual:.6g}, No Iterations {self.n_iterations}"
        )


@dataclass
class LduAddressing:
    """固定格子の内部面。接続が変わった場合は新しい LduAddressing を作る。"""

    owner: torch.Tensor  # (Fi,) 内部面の owner（lowerAddr）
    neighbour: torch.Tensor  # (Fi,) 内部面の neighbour（upperAddr）
    n_cells: int

    @cached_property
    def _ell_indices(self):
        """固定格子の隣接関係。Triton を指定したときだけ作る。"""
        from ._ell import build_indices

        return build_indices(self)


def ldu_matvec(addr: LduAddressing, diag, lower, upper, x):
    """y = A x。"""
    y = diag * x
    y = y.index_add(0, addr.owner, upper * x[addr.neighbour])
    y = y.index_add(0, addr.neighbour, lower * x[addr.owner])
    return y


def _norm_factor(addr, diag, lower, upper, x, b, Ax):
    x_ref = x.mean()
    A_xref = (diag + _row_offdiag_sum(addr, lower, upper)) * x_ref
    return (torch.abs(Ax - A_xref).sum() + torch.abs(b - A_xref).sum() + _SMALL)


def _row_offdiag_sum(addr, lower, upper):
    s = torch.zeros(addr.n_cells, dtype=upper.dtype, device=upper.device)
    s = s.index_add(0, addr.owner, upper)
    s = s.index_add(0, addr.neighbour, lower)
    return s


@cache
def _substitution(requested: str, actual: str):
    warnings.warn(f"{requested} is implemented using {actual}", RuntimeWarning)


def _iterative_solver(controls, *, symmetric=False, batched=False):
    solver = str(controls.get("solver", "PBiCGStab"))
    if solver not in ("PCG", "PBiCG", "PBiCGStab", "GAMG", "smoothSolver"):
        raise NotImplementedError(f"unsupported linear solver {solver!r}")
    actual = ("PCG" if symmetric and not batched and solver in ("PCG", "GAMG", "smoothSolver")
              else "PBiCGStab")
    if solver != actual:
        _substitution(solver, actual + " with Jacobi (no multigrid or smoothing)")
    if solver not in ("GAMG", "smoothSolver") and ("smoother" in controls or "nSweeps" in controls):
        _substitution("smoother/nSweeps", actual + " without smoothing")
    pre = str(controls.get("preconditioner", "diagonal"))
    if pre in ("DIC", "DILU", "GAMG", "FDIC", "none"):
        _substitution("preconditioner " + pre, "Jacobi")
    elif pre not in ("diagonal", "Jacobi"):
        raise NotImplementedError(f"unsupported preconditioner {pre!r}")
    return actual


def solve_ldu(
    addr: LduAddressing,
    diag: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    controls: dict,
    field_name: str = "",
    symmetric: bool | None = None,
) -> tuple[torch.Tensor, SolverPerformance]:
    """1 成分の線形方程式 A x = b を解く。controls は fvSolution の solvers 辞書のエントリ。"""
    solver = str(controls.get("solver", "PBiCGStab"))
    tol = float(controls.get("tolerance", 1e-6))
    rel_tol = float(controls.get("relTol", 0.0))
    max_iter = int(controls.get("maxIter", 1000))
    min_iter = int(controls.get("minIter", 0))
    if symmetric is None:
        symmetric = bool(torch.equal(lower, upper))

    x = x0.clone()
    if solver == "diagonal":
        if torch.any(lower != 0) or torch.any(upper != 0):
            raise ValueError("diagonal solver requires zero off-diagonal coefficients")
        x = b / diag
        return x, SolverPerformance("diagonal", field_name, 0.0, 0.0, 0, True)
    if solver == "direct":
        return _solve_direct(addr, diag, lower, upper, b, x, field_name)

    Ax = ldu_matvec(addr, diag, lower, upper, x)
    r = b - Ax
    nf = _norm_factor(addr, diag, lower, upper, x, b, Ax)
    res0 = float(torch.abs(r).sum() / nf)
    name = _iterative_solver(controls, symmetric=symmetric)
    perf = SolverPerformance(name, field_name, res0, res0, 0, False)

    def converged(res: float, it: int) -> bool:
        if it < min_iter:
            return False
        return res < tol or (rel_tol > 0.0 and res < rel_tol * res0)

    if converged(res0, 0) and min_iter == 0:
        perf.converged = True
        return x, perf

    rD = 1.0 / diag  # Jacobi 前処理
    if name == "PCG":
        z = rD * r
        p = z.clone()
        rz = torch.dot(r, z)
        for it in range(1, max_iter + 1):
            Ap = ldu_matvec(addr, diag, lower, upper, p)
            alpha = rz / torch.dot(p, Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            res = float(torch.abs(r).sum() / nf)
            perf.n_iterations = it
            perf.final_residual = res
            if converged(res, it):
                perf.converged = True
                break
            z = rD * r
            rz_new = torch.dot(r, z)
            p = z + (rz_new / rz) * p
            rz = rz_new
    else:
        # 前処理付き BiCGStab（右前処理、OpenFOAM PBiCGStab と同じ形）
        r0 = r.clone()
        rho_old = torch.ones((), dtype=b.dtype, device=b.device)
        alpha = torch.ones((), dtype=b.dtype, device=b.device)
        omega = torch.ones((), dtype=b.dtype, device=b.device)
        v = torch.zeros_like(b)
        p = torch.zeros_like(b)
        for it in range(1, max_iter + 1):
            rho = torch.dot(r0, r)
            if float(torch.abs(rho)) < 1e-300:
                perf.breakdown = True
                break
            beta = (rho / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)
            y = rD * p
            v = ldu_matvec(addr, diag, lower, upper, y)
            alpha = rho / torch.dot(r0, v)
            s = r - alpha * v
            res_s = float(torch.abs(s).sum() / nf)
            if converged(res_s, it):
                x = x + alpha * y
                perf.n_iterations = it
                perf.final_residual = res_s
                perf.converged = True
                break
            z = rD * s
            t = ldu_matvec(addr, diag, lower, upper, z)
            tt = torch.dot(t, t)
            omega = torch.dot(t, s) / tt if float(tt) > 0 else torch.zeros_like(tt)
            x = x + alpha * y + omega * z
            r = s - omega * t
            rho_old = rho
            res = float(torch.abs(r).sum() / nf)
            perf.n_iterations = it
            perf.final_residual = res
            if converged(res, it):
                perf.converged = True
                break
    return x, perf


def _solve_direct(addr, diag, lower, upper, b, x, field_name):
    """疎行列の直接法（CPU の scipy）。小規模問題・検証用。"""
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    n = addr.n_cells
    o = addr.owner.cpu().numpy()
    nb = addr.neighbour.cpu().numpy()
    rows = np.concatenate([np.arange(n), o, nb])
    cols = np.concatenate([np.arange(n), nb, o])
    vals = np.concatenate([diag.cpu().numpy(), upper.cpu().numpy(), lower.cpu().numpy()])
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    xs = spla.spsolve(A.tocsc(), b.cpu().numpy())
    x_new = torch.as_tensor(xs, dtype=b.dtype, device=b.device)
    Ax = ldu_matvec(addr, diag, lower, upper, x)
    nf = _norm_factor(addr, diag, lower, upper, x, b, Ax)
    res0 = float(torch.abs(b - Ax).sum() / nf)
    res1 = float(torch.abs(b - ldu_matvec(addr, diag, lower, upper, x_new)).sum() / nf)
    return x_new, SolverPerformance("direct", field_name, res0, res1, 1, True)


def ldu_matvec_batched(addr: LduAddressing, diag, lower, upper, x):
    """y = A x を (S, C) の複数系で同時に計算する（diag (S,C)、lower/upper (S,Fi)）。"""
    y = diag * x
    y = y.index_add(1, addr.owner, upper * x[:, addr.neighbour])
    y = y.index_add(1, addr.neighbour, lower * x[:, addr.owner])
    return y


def _batched_matvec(addr, diag, lower, upper, b, x, controls):
    default = partial(ldu_matvec_batched, addr, diag, lower, upper)
    if controls.get("batchedMatvec", "triton") != "triton" or not diag.is_cuda or torch.version.cuda is None:
        return default
    # 自動微分・異なる精度や形状は通常の PyTorch で扱う。
    if (torch.cuda.get_device_capability(diag.device)[0] < 8
            or diag.dtype != torch.float64 or not diag.is_contiguous() or diag.ndim != 2 or not diag.numel()
            or diag.shape[1] != addr.n_cells or diag.numel() >= 2**31
            or any(t.requires_grad or t.is_neg() or t.device != diag.device or t.dtype != diag.dtype
                   for t in (diag, lower, upper, b, x))
            or x.shape != diag.shape or b.shape != diag.shape
            or lower.shape != (len(diag), len(addr.owner)) or upper.shape != lower.shape
            or any(t.device != diag.device or t.shape != addr.owner.shape or t.ndim != 1
                   or t.dtype not in (torch.int32, torch.int64) for t in (addr.owner, addr.neighbour))):
        return default
    try:
        from ._ell import prepare
    except (ImportError, OSError) as exc:
        if "batchedMatvec" not in controls:  # 既定のままなら黙って PyTorch に戻す
            return default
        warnings.warn(f"Triton が使えないため PyTorch の行列積を使用します: {exc}", RuntimeWarning, stacklevel=2)
        return default
    indices = addr._ell_indices
    if indices is None:
        return default
    return prepare(indices, diag, lower, upper) or default


def solve_ldu_batched(
    addr: LduAddressing,
    diag: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    controls: dict,
    names: list[str] | None = None,
) -> tuple[torch.Tensor, list[SolverPerformance]]:
    """同じ疎構造で係数の異なる S 個の系を、Jacobi 前処理付き BiCGStab で同時に解く。

    各系の収束判定（OpenFOAM の正規化残差・tolerance・relTol）は個別に行い、収束した系はその時点の解で固定する。
    逐次に解いた場合と同じ停止条件なので、解の差は許容誤差の範囲に収まる。
    行列積は既定（controls の batchedMatvec が無いか "triton"）で、CUDA の float64 なら Triton の ELLPACK 版を使う。
    面の加算順が違うので反復数が変わり得る。batchedMatvec="torch" で PyTorch。Triton 未導入、CPU、勾配計算、
    隣接セルが 12 個を超える行がある場合も PyTorch を使う。
    batchedSystems="active" は初期残差が収束判定を満たす系を反復から外す（既定の "all" は全系。外した系も
    収束判定を満たすので解は同じで、丸めの差だけ変わり得る）。反応に関わらない化学種が多い場合向け。
    初期残差・解・反復数は全系を元の順序で返す。
    """
    _iterative_solver(controls, batched=True)
    if int(controls.get("minIter", 0)) != 0:
        raise NotImplementedError("minIter requires batched_species=False")
    backend = controls.get("batchedMatvec")
    if backend not in (None, "torch", "triton"):
        raise ValueError(f"unknown batchedMatvec {backend!r}")
    systems = controls.get("batchedSystems", "all")
    if systems not in ("all", "active"):
        raise ValueError(f"batchedSystems must be all or active, not {systems!r}")
    tol = float(controls.get("tolerance", 1e-6))
    rel_tol = float(controls.get("relTol", 0.0))
    max_iter = int(controls.get("maxIter", 1000))
    S = b.shape[0]
    # CUDA の和の順序は系数だけでなく行頭のアラインメントにも依存する。
    # 初期残差だけゼロの系を元の位置に戻す。反復は元と同じ active の順。
    layout = controls.get("_initial_systems")
    indices = None
    if layout is not None:
        count, positions = layout
        if not (len(positions) == len(set(positions)) == S and all(0 <= i < count for i in positions)):
            raise ValueError("invalid _initial_systems layout")
        indices = torch.tensor(positions, device=b.device, dtype=torch.long)

    def full(a):
        if indices is None:
            return a
        return a.new_zeros((count, a.shape[1])).index_copy_(0, indices, a)

    def selected(a):
        return a if indices is None else a[indices]

    names = names or [str(k) for k in range(S)]
    x = x0.clone()
    matvec = _batched_matvec(addr, diag, lower, upper, b, x, controls)
    if backend == "triton" and isinstance(matvec, partial) and matvec.func is ldu_matvec_batched:
        _substitution("batchedMatvec triton", "torch on this input")
    Ax = matvec(x)
    r = b - Ax
    padded_x = full(x)
    if indices is not None and x0.stride(0) == 1 and x0.stride(1) > 1:
        # 転置入力を行で切り出すと clone で連続になる。元と同じ縮約順に戻す。
        padded_x = padded_x.T.contiguous().T
    x_ref = selected(padded_x.mean(dim=1, keepdim=True))
    del padded_x
    rowsum = diag.clone()
    rowsum = rowsum.index_add(1, addr.owner, upper).index_add(1, addr.neighbour, lower)
    A_xref = rowsum * x_ref
    nf = selected(full(torch.abs(Ax - A_xref)).sum(1) + full(torch.abs(b - A_xref)).sum(1)) + _SMALL
    res0 = selected(full(torch.abs(r)).sum(1)) / nf
    target = torch.full_like(res0, tol)
    if rel_tol > 0:
        target = torch.maximum(target, rel_tol * res0)
    active = res0 >= target
    rows = None
    if systems == "active":
        idx = torch.nonzero(active).flatten()
        if 0 < idx.numel() < S:
            # 初期残差と目標値は全系で計算済み。行列積は反復に必要な系の係数だけで作り直す。
            rows = idx
            S = rows.numel()
            del matvec
            diag, x, r = diag[rows], x[rows], r[rows]
            matvec = _batched_matvec(addr, diag, lower[rows], upper[rows], b[rows], x, controls)
            nf, target, active = nf[rows], target[rows], active[rows]
    iters = torch.zeros(S, dtype=torch.long, device=b.device)
    final = res0.clone() if rows is None else res0[rows]
    rD = 1.0 / diag
    r0 = r.clone()
    one = torch.ones(S, dtype=b.dtype, device=b.device)
    rho_old, alpha, omega = one.clone(), one.clone(), one.clone()
    v = torch.zeros_like(x)
    p = torch.zeros_like(x)
    it = 0
    # 収束した行の解・残差・反復数は更新しない。CPU が終了を確認する間隔だけ延ばす。
    poll = 8 if controls.get("_poll_eight", False) and b.is_cuda else 1
    update = None
    if controls.get("_fuse_update", False) and x.is_contiguous() and r.is_contiguous():
        update = getattr(matvec, "_bicg_update", None)
    while (it % poll or bool(active.any())) and it < max_iter:
        it += 1
        a = active[:, None]
        rho = (r0 * r).sum(1)
        safe = torch.abs(rho) > 1e-300
        beta = torch.where(safe, (rho / rho_old) * (alpha / omega), torch.zeros_like(rho))
        p = torch.where(a, r + beta[:, None] * (p - omega[:, None] * v), p)
        y = rD * p
        v_new = matvec(y)
        denom = (r0 * v_new).sum(1)
        alpha_new = torch.where(torch.abs(denom) > 1e-300, rho / denom, torch.zeros_like(rho))
        s = r - alpha_new[:, None] * v_new
        res_s = torch.abs(s).sum(1) / nf
        conv_s = active & (res_s < target)
        z = rD * s
        t = matvec(z)
        tt = (t * t).sum(1)
        omega_new = torch.where(tt > 0, (t * s).sum(1) / torch.where(tt > 0, tt, one), torch.zeros_like(tt))
        # 更新：収束済みは固定、s で収束したものは x_s、それ以外は x_full
        upd = active & ~conv_s
        if update is None:
            x_s = x + alpha_new[:, None] * y
            x_full = x_s + omega_new[:, None] * z
            r_full = s - omega_new[:, None] * t
            res_full = torch.abs(r_full).sum(1) / nf
            x = torch.where(conv_s[:, None], x_s, torch.where(upd[:, None], x_full, x))
            r = torch.where(upd[:, None], r_full, r)
            v = torch.where(a, v_new, v)
        else:
            x, r, v, abs_r = update(x, r, v, y, z, s, t, v_new, alpha_new, omega_new, active, conv_s)
            res_full = abs_r.sum(1) / nf
        final = torch.where(conv_s, res_s, torch.where(upd, res_full, final))
        iters = torch.where(active, iters + 1, iters)
        rho_old = torch.where(active, rho, rho_old)
        alpha = torch.where(active, alpha_new, alpha)
        omega = torch.where(active, omega_new, omega)
        active = upd & (res_full >= target) & safe
    if rows is not None:
        x = x0.index_copy(0, rows, x)
        final = res0.index_copy(0, rows, final)
        S = b.shape[0]
        iters = iters.new_zeros(S).index_copy_(0, rows, iters)
    res0_l, final_l, it_l = res0.tolist(), final.tolist(), iters.tolist()
    perfs = [
        # maxIter=0 では一度も解かなかったこと自体は収束の根拠にならない。
        SolverPerformance("PBiCGStab(batched)", names[k], res0_l[k], final_l[k], it_l[k],
                          final_l[k] < max(tol, rel_tol * res0_l[k]))
        for k in range(S)
    ]
    # 最終回で safe が偽になった系も、単なる maxIter 到達と区別する。
    # active は初期収束分を除いた添字のまま。未達のときだけ CPU へ読む。
    if it and any(not p.converged for p in perfs):
        indices = range(S) if rows is None else rows.tolist()
        for k, running in zip(indices, active.tolist()):
            if not running and not perfs[k].converged:
                perfs[k].breakdown = True
    return x, perfs
