"""硬い常微分方程式のバッチ積分（Radau IIA 5 次、バッチ要素ごとに刻み幅を制御）。

scipy.integrate._ivp.radau（Radau IIA, Hairer & Wanner の方式）を、バッチ次元を持つ PyTorch 実装に移植した。
各バッチ要素（＝ CFD の各セルの反応器）は独立に刻み幅・ニュートン反復・誤差判定を行い、
全要素が終端時刻に達するまでまとめて反復する。ヤコビアンは自動微分（前進モード）で計算する。

上流 catalyticFoam は OpenSMOKE++ の BDF（MultiValueSolver）を使い、解を [y_min, y_max] に切り詰める。
ここでは採用した各ステップの解を同じ範囲に切り詰める。

---------------------------------------------------------------------------
Portions of this file are derived from SciPy (scipy/integrate/_ivp/radau.py, common.py):

Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided
that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
   following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
   following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or
   promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from .compiling import CompiledWithFallback


class IntegrationError(RuntimeError):
    """全要素を指定した終了時刻まで積分できなかった。"""


# --- Radau IIA の係数（scipy と同じ） -------------------------------------
S6 = 6 ** 0.5
C = np.array([(4 - S6) / 10, (4 + S6) / 10, 1.0])
E = np.array([-13 - 7 * S6, -13 + 7 * S6, -1.0]) / 3
MU_REAL = 3 + 3 ** (2 / 3) - 3 ** (1 / 3)
MU_COMPLEX = (3 + 0.5 * (3 ** (1 / 3) - 3 ** (2 / 3))) - 0.5j * (3 ** (5 / 6) + 3 ** (7 / 6))
T_MAT = np.array([
    [0.09443876248897524, -0.14125529502095421, 0.03002919410514742],
    [0.25021312296533332, 0.20412935229379994, -0.38294211275726192],
    [1, 1, 0]])
TI_MAT = np.array([
    [4.17871859155190428, 0.32768282076106237, 0.52337644549944951],
    [-4.17871859155190428, -0.32768282076106237, 0.47662355450055044],
    [0.50287263494578682, -2.57192694985560522, 0.59603920482822492]])
TI_REAL = TI_MAT[0]
TI_COMPLEX = TI_MAT[1] + 1j * TI_MAT[2]
P_MAT = np.array([
    [13 / 3 + 7 * S6 / 3, -23 / 3 - 22 * S6 / 3, 10 / 3 + 5 * S6],
    [13 / 3 - 7 * S6 / 3, -23 / 3 + 22 * S6 / 3, 10 / 3 - 5 * S6],
    [1 / 3, -8 / 3, 10 / 3]])
NEWTON_MAXITER = 6
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
EPS = np.finfo(float).eps



# --- ループ本体の純粋な演算（fuse=True のとき torch.compile でまとめる。結果は融合しない場合と丸め誤差の範囲で同じ） ---
MU_CR, MU_CI = float(MU_COMPLEX.real), float(MU_COMPLEX.imag)


def _predict(t, h, t_old, h_prev, Q, y_old, y, have_sol, J, eye, Cc, TIm, atol_t, rtol: float):
    """ニュートン法の初期値（前ステップの密出力からの外挿）と、LU 分解する行列の実部・虚部。"""
    x = (t[:, None] + h[:, None] * Cc[None, :] - t_old[:, None]) / h_prev[:, None]  # (B, 3)
    powers = torch.stack([x, x * x, x * x * x], dim=1)  # (B, 3(order), 3(stage))
    Z0 = torch.einsum("bnk,bks->bsn", Q, powers) + y_old[:, None, :] - y[:, None, :]
    Z0 = torch.where(have_sol[:, None, None], Z0, torch.zeros_like(Z0))
    scale = atol_t + y.abs() * rtol
    hinv = (1.0 / h)[:, None, None]
    M_real = (MU_REAL * hinv) * eye - J
    Mc_re = (MU_CR * hinv) * eye - J
    Mc_im = (MU_CI * hinv) * eye
    W = torch.einsum("ij,bjn->bin", TIm, Z0)
    return Z0, scale, M_real, Mc_re, Mc_im, W


def _newton_residual(F, W, h, ti_real, ti_cr, ti_ci):
    """選点系の右辺（実部の式と、複素の式の実部・虚部）。"""
    hinv = (1.0 / h)[:, None]
    f_real = torch.einsum("i,bin->bn", ti_real, F) - (MU_REAL * hinv) * W[:, 0]
    a_r = torch.einsum("i,bin->bn", ti_cr, F)
    a_i = torch.einsum("i,bin->bn", ti_ci, F)
    f_cr = a_r - (MU_CR * W[:, 1] - MU_CI * W[:, 2]) * hinv
    f_ci = a_i - (MU_CR * W[:, 2] + MU_CI * W[:, 1]) * hinv
    return f_real, f_cr, f_ci


def _newton_update(dW_real, dWc_r, dWc_i, scale, W, Z, Tm, rate, dW_norm_old, iterating, k_left: float,
                   newton_tol: float):
    """ニュートン反復 1 回分の更新と、収束・発散の判定（scipy solve_collocation_system）。"""
    dW = torch.stack([dW_real, dWc_r, dWc_i], dim=1)
    dW_norm = _rms(dW / scale[:, None, :])
    new_rate = dW_norm / dW_norm_old
    has_rate = ~torch.isnan(dW_norm_old)
    rate = torch.where(iterating & has_rate, new_rate, rate)
    diverge = iterating & has_rate & ((rate >= 1) | (rate ** k_left / (1 - rate) * dW_norm > newton_tol))
    iterating = iterating & ~diverge
    W = torch.where(iterating[:, None, None], W + dW, W)
    Z = torch.where(iterating[:, None, None], torch.einsum("ij,bjn->bin", Tm, W), Z)
    conv_now = iterating & ((dW_norm == 0) | (has_rate & (rate / (1 - rate) * dW_norm < newton_tol)))
    iterating = iterating & ~conv_now
    dW_norm_old = torch.where(iterating, dW_norm, dW_norm_old)
    return W, Z, rate, dW_norm_old, iterating, conv_now


def _error_rhs(y, Z, h, fy, Ec, atol_t, rtol: float):
    y_new = y + Z[:, 2]
    ZE = torch.einsum("i,bin->bn", Ec, Z) / h[:, None]
    scale_e = atol_t + torch.maximum(y.abs(), y_new.abs()) * rtol
    return y_new, ZE, fy + ZE, scale_e


def _step_factor(error_norm, err_old, h_abs, h_abs_old, n_iter):
    """刻み幅の倍率（scipy predict_factor）と安全係数。"""
    safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter.to(error_norm.dtype))
    use_two = ~torch.isnan(err_old) & ~torch.isnan(h_abs_old) & (error_norm != 0)
    multiplier = torch.where(use_two, h_abs / h_abs_old * (err_old / error_norm) ** 0.25, torch.ones_like(h_abs))
    factor = torch.clamp(multiplier, max=1.0) * torch.where(error_norm > 0, error_norm ** -0.25,
                                                             torch.full_like(error_norm, float("inf")))
    return safety, factor


def _accept_pre(accept, recompute_jac, safety, factor, Z, Pm, Q, y, y_new, lo, hi, t, h, t1, y_old, t_old, h_prev,
                have_sol):
    """採用した要素の状態を進める（右辺の再評価の前まで）。"""
    fac = torch.clamp(safety * factor, max=MAX_FACTOR)
    fac = torch.where(~recompute_jac & (fac < 1.2), torch.ones_like(fac), fac)
    y_acc = torch.minimum(torch.maximum(y_new, lo), hi)
    a1 = accept[:, None]
    Q = torch.where(accept[:, None, None], torch.einsum("bsn,sk->bnk", Z, Pm), Q)
    y_old = torch.where(a1, y, y_old)
    t_old = torch.where(accept, t, t_old)
    h_prev = torch.where(accept, h, h_prev)
    have_sol = have_sol | accept
    y = torch.where(a1, y_acc, y)
    t = torch.where(accept, t + h, t)
    t = torch.where(accept & (t1 - t <= 0), t1, t)
    return fac, Q, y_old, t_old, h_prev, have_sol, y, t


_FUSED: dict = {}


def _blocks(fuse: bool) -> dict:
    """ループ本体の関数群。fuse=True ならコンパイル版（プロセス内で 1 回だけ作る）。"""
    plain = {"predict": _predict, "residual": _newton_residual, "update": _newton_update, "error": _error_rhs,
             "factor": _step_factor, "accept": _accept_pre}
    if not fuse:
        return plain
    if not _FUSED:
        _FUSED.update({k: CompiledWithFallback(v, f"Radau 反復の {k}", dynamic=True) for k, v in plain.items()})
    return _FUSED

@dataclass
class OdeStats:
    n_iterations: int = 0  # バッチ全体の反復回数（最も遅い要素で決まる）
    n_rhs: int = 0  # 右辺の評価回数（バッチ単位）
    n_jac: int = 0  # ヤコビアンの評価回数（バッチ単位）
    n_jac_elements: int = 0  # ヤコビアンを計算した要素の延べ数
    n_lu: int = 0  # Radau では実数・複素数の分解を行ったバッチの組数
    n_accepted: torch.Tensor | None = None  # (B,) 要素ごとの採用ステップ数
    n_rejected: torch.Tensor | None = None
    failed: torch.Tensor | None = None  # (B,) 刻み幅が小さくなりすぎた要素


def _rms(x: torch.Tensor) -> torch.Tensor:
    """要素ごとの RMS ノルム（最後の 1〜2 次元をまとめる）。"""
    flat = x.reshape(x.shape[0], -1)
    return torch.sqrt((flat * flat).mean(dim=1))


class _RadauLUCache:
    """Keep both pivoted factorizations for cells whose h and J are exactly unchanged."""

    def __init__(self):
        self.h = None
        self.dirty = None
        self.factors = None

    def invalidate(self, mask):
        self.dirty = mask if self.dirty is None else self.dirty | mask

    def factor(self, real, cre, cim, h, active):
        rows = None
        if self.h is not None:
            changed = h != self.h
            if self.dirty is not None:
                changed = changed | self.dirty
            rows = torch.nonzero(active & changed).flatten()
        self.h = h
        self.dirty = None
        if rows is not None and not rows.numel():
            return self.factors, False
        # Gathering and scattering most of a batch costs more than a dense refactorization.
        if rows is None or rows.numel() * 2 >= h.numel():
            self.factors = (torch.linalg.lu_factor(real), torch.linalg.lu_factor(torch.complex(cre, cim)))
        else:
            for old, matrix in zip(self.factors, (real[rows], torch.complex(cre[rows], cim[rows]))):
                lu, piv = torch.linalg.lu_factor(matrix)
                old.LU.index_copy_(0, rows, lu)
                old.pivots.index_copy_(0, rows, piv)
        return self.factors, True


_WARNED = set()


def _warn_once(message: str) -> None:
    if message not in _WARNED:
        _WARNED.add(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def batched_jacobian(rhs: Callable, t: torch.Tensor, y: torch.Tensor, method: str = "auto", *,
                     column_chunk_size: int | None = None) -> torch.Tensor:
    """各要素のヤコビアン J[b] = ∂f_b/∂y_b → (B, n, n)。

    要素どうしは独立なので、方向 e_i を全要素に同時に与えた前進モード微分 1 回で第 i 列が得られる。
    `method="auto"` は vmap(jvp) を試し、使えなければ列ごとの jvp、さらに失敗すれば差分にする。
    column_chunk_size は一度に vmap する列数。auto で 1 を指定すると列ごとの jvp から始める。
    """
    if method == "analytic":
        raise ValueError("use reactor.integrate(jacobian='analytic') with a known mechanism")
    if method not in ("auto", "jvp", "vmap", "fd"):
        raise ValueError(f"unknown Jacobian method {method!r}")
    if column_chunk_size is not None and column_chunk_size < 1:
        raise ValueError("column_chunk_size must be positive")
    n = y.shape[1]
    eye = torch.eye(n, dtype=y.dtype, device=y.device)

    def column(v):
        return torch.func.jvp(lambda yy: rhs(t, yy), (y,), (v.expand_as(y),))[1]

    if method == "vmap" or (method == "auto" and column_chunk_size != 1):
        try:
            cols = torch.func.vmap(column, chunk_size=column_chunk_size)(eye)  # (n, B, n)
            return cols.permute(1, 2, 0)
        except Exception as exc:
            if method == "vmap":
                raise
            _warn_once(f"vmap でヤコビアンを計算できないため列ごとの jvp に切り替える: {exc!r}")
    if method in ("auto", "jvp"):
        try:
            return torch.stack([column(eye[i]) for i in range(n)], dim=2)
        except Exception as exc:
            if method == "jvp":
                raise
            _warn_once(f"自動微分でヤコビアンを計算できないため中心差分に切り替える: {exc!r}")
    # 中心差分（自動微分が使えない右辺のための予備。刻みは eps^(1/3)·max(|y|, 1e-8)）
    cols = []
    for i in range(n):
        h = EPS ** (1.0 / 3.0) * torch.clamp(y[:, i].abs(), min=1e-8)
        yp = y.clone()
        ym = y.clone()
        yp[:, i] = yp[:, i] + h
        ym[:, i] = ym[:, i] - h
        cols.append((rhs(t, yp) - rhs(t, ym)) / (2.0 * h[:, None]))
    return torch.stack(cols, dim=2)


def solve_batch(
    rhs: Callable,
    y0: torch.Tensor,
    t0,
    t1,
    rtol: float = 1e-7,
    atol=1e-12,
    y_min: torch.Tensor | None = None,
    y_max: torch.Tensor | None = None,
    first_step=None,
    max_iterations: int = 100000,
    jacobian: str = "auto",
    return_stats: bool = False,
    rhs_rows: Callable | None = None,
    fuse: bool = False,
    jacobian_rows: Callable | None = None,
    rhs_tiled: Callable | None = None,
    method: str = "radau",
    radau_linalg: str | None = None,
):
    """dy/dt = rhs(t, y) を t0 → t1 までバッチで積分し、y(t1) を返す。

    Parameters
    ----------
    rhs : callable(t (B,), y (B, n)) -> (B, n)。行どうしが独立で、純粋な torch 演算であること。
    y0 : (B, n) 初期値。
    t0, t1 : スカラーまたは (B,)。
    rtol, atol : 許容誤差（scipy と同じ定義、atol はスカラーまたは (n,)）。
    y_min, y_max : (n,) または (B, n)。採用したステップの解をこの範囲に切り詰める（上流 OpenSMOKE と同じ扱い）。
    rhs_rows : callable(t (b,), y (b, n), rows (b,)) -> (b, n)。バッチの一部の行 rows だけの右辺。
        与えると、ヤコビアンを更新が必要な要素だけで計算する（要素ごとのパラメータを持つ右辺向け）。
    fuse : ループ本体の純粋な演算を torch.compile でまとめる（GPU で演算の起動回数を減らす）。
    jacobian_rows : callable(t (b,), y (b, n), rows (b,)) -> (b, n, n)。rhs_rows と組で使うヤコビアン
        （例：前進モード微分をコンパイルしたもの）。省略すると rhs_rows を ``batched_jacobian`` で微分する。
    rhs_tiled : callable(t (k·B,), y (k·B, n)) -> (k·B, n)。要素ごとのパラメータを k 回繰り返した右辺
        （行 j·B + b が要素 b）。与えると、選点の 3 段の右辺を 1 回の呼び出しで評価する（演算の起動回数が 1/3）。
    method : "radau"（Radau IIA、5 次）か "bdf"（可変次数 BDF、``bdf.solve_batch_bdf``）。
    radau_linalg : "torch", "warp"（CUDA の専用代入）, "reuse"（h, J が同じセルの LU 再利用）,
        "warp-reuse"（併用）。省略時は環境変数 PYOPENSMOKE_RADAU_LINALG、未設定時は "torch"。
    """
    if jacobian not in ("auto", "jvp", "fd", "vmap", "analytic"):
        raise ValueError(f"unknown Jacobian method {jacobian!r}")
    if jacobian_rows is not None and rhs_rows is None:
        raise ValueError("jacobian_rows requires rhs_rows")
    if method == "bdf":
        if radau_linalg is not None:
            raise ValueError("radau_linalg does not apply to BDF")
        from .bdf import solve_batch_bdf

        return solve_batch_bdf(rhs, y0, t0, t1, rtol=rtol, atol=atol, y_min=y_min, y_max=y_max, first_step=first_step,
                               max_iterations=max_iterations, jacobian=jacobian, return_stats=return_stats,
                               rhs_rows=rhs_rows, jacobian_rows=jacobian_rows)
    if method != "radau":
        raise ValueError("method must be 'radau' or 'bdf'")
    if radau_linalg is None:
        radau_linalg = os.environ.get("PYOPENSMOKE_RADAU_LINALG", "torch")
    if radau_linalg not in ("torch", "warp", "reuse", "warp-reuse"):
        raise ValueError("radau_linalg must be 'torch', 'warp', 'reuse' or 'warp-reuse'")
    substitute = torch.linalg.lu_solve
    if radau_linalg in ("warp", "warp-reuse"):
        from ._radau_warp import lu_solve as substitute
    lu_cache = _RadauLUCache() if radau_linalg in ("reuse", "warp-reuse") else None
    lu_solve = substitute
    if lu_cache is not None:
        def solve_with_cached_factors(lu, pivots, rhs):
            nonlocal lu_cache
            if rhs.requires_grad:
                # Backward for the RHS also saves LU, even when LU has no gradient.
                lu_cache = None
            return substitute(lu, pivots, rhs)

        lu_solve = solve_with_cached_factors
    y = y0.clone()
    B, n = y.shape
    dtype, device = y.dtype, y.device
    t0 = torch.as_tensor(t0, dtype=dtype, device=device).expand(B).clone()
    t1 = torch.as_tensor(t1, dtype=dtype, device=device).expand(B).clone()
    direction = torch.sign(t1 - t0)
    if bool((direction < 0).any()):
        raise ValueError("t1 < t0 の積分には未対応")
    atol_t = torch.as_tensor(atol, dtype=dtype, device=device)
    rtol = float(rtol)
    newton_tol = max(10 * EPS / rtol, min(0.03, rtol ** 0.5))

    Tm = torch.as_tensor(T_MAT, dtype=dtype, device=device)
    TIm = torch.as_tensor(TI_MAT, dtype=dtype, device=device)
    ti_real = torch.as_tensor(TI_REAL, dtype=dtype, device=device)
    Cc = torch.as_tensor(C, dtype=dtype, device=device)
    Ec = torch.as_tensor(E, dtype=dtype, device=device)
    Pm = torch.as_tensor(P_MAT, dtype=dtype, device=device)
    eye = torch.eye(n, dtype=dtype, device=device)
    ti_cr = torch.as_tensor(TI_MAT[1], dtype=dtype, device=device)
    ti_ci = torch.as_tensor(TI_MAT[2], dtype=dtype, device=device)
    blk = _blocks(fuse)
    big = torch.finfo(dtype).max
    lo_t = (y_min.to(dtype=dtype, device=device) if y_min is not None
            else torch.full((n,), -big, dtype=dtype, device=device)).expand(B, n).contiguous()
    hi_t = (y_max.to(dtype=dtype, device=device) if y_max is not None
            else torch.full((n,), big, dtype=dtype, device=device)).expand(B, n).contiguous()

    stats = OdeStats()

    def f(t, yy):
        stats.n_rhs += 1
        return rhs(t, yy)

    t = t0.clone()
    fy = f(t, y)

    # --- 初期刻み（scipy select_initial_step、order = 3） ---
    if first_step is None:
        interval = t1 - t
        scale = atol_t + y.abs() * rtol
        d0 = _rms(y / scale)
        d1 = _rms(fy / scale)
        h0 = torch.where((d0 < 1e-5) | (d1 < 1e-5), torch.full_like(d0, 1e-6), 0.01 * d0 / d1)
        h0 = torch.minimum(h0, interval)
        f1 = f(t + h0, y + h0[:, None] * fy)
        d2 = _rms((f1 - fy) / scale) / h0
        big = torch.maximum(d1, d2)
        h1 = torch.where((d1 <= 1e-15) & (d2 <= 1e-15), torch.clamp(h0 * 1e-3, min=1e-6),
                         (0.01 / big) ** (1.0 / 4.0))
        h_abs = torch.minimum(torch.minimum(100 * h0, h1), interval)
    else:
        h_abs = torch.as_tensor(first_step, dtype=dtype, device=device).expand(B).clone()

    # NaN は最小刻みとの比較もすり抜け、時刻が進まないまま反復上限に達する。
    if bool(((t < t1) & ~torch.isfinite(h_abs)).any()):
        raise IntegrationError("nonfinite initial step size")

    def jacobian_for(mask, J_old):
        """mask の要素だけヤコビアンを更新する。"""
        if lu_cache is not None:
            lu_cache.invalidate(mask)
        stats.n_jac += 1
        stats.n_jac_elements += int(mask.sum())
        if rhs_rows is None:
            J_new = batched_jacobian(f, t, y, jacobian)
            return J_new if J_old is None else torch.where(mask[:, None, None], J_new, J_old)
        # rhs_rows があれば最初のヤコビアンもそれで取る（rhs がコンパイル済みでも前進モード微分は元の右辺で行う）
        rows = torch.nonzero(mask).squeeze(1)
        if jacobian_rows is not None:  # 呼び出し側が用意した（コンパイル済みの）ヤコビアン
            J_sub = jacobian_rows(t[rows], y[rows], rows)
        else:
            J_sub = batched_jacobian(lambda tt, yy: rhs_rows(tt, yy, rows), t[rows], y[rows], jacobian)
        return J_sub if J_old is None else J_old.index_copy(0, rows, J_sub)

    J = jacobian_for(torch.ones(B, dtype=torch.bool, device=device), None)
    current_jac = torch.ones(B, dtype=torch.bool, device=device)
    h_abs_old = torch.full((B,), float("nan"), dtype=dtype, device=device)
    err_old = torch.full((B,), float("nan"), dtype=dtype, device=device)
    h_start = h_abs.clone()  # ステップ開始時の提案刻み（scipy の self.h_abs）
    rejected = torch.zeros(B, dtype=torch.bool, device=device)
    have_sol = torch.zeros(B, dtype=torch.bool, device=device)
    Q = torch.zeros(B, n, 3, dtype=dtype, device=device)
    y_old = y.clone()
    t_old = t.clone()
    h_prev = torch.ones(B, dtype=dtype, device=device)
    done = t >= t1
    failed = torch.zeros(B, dtype=torch.bool, device=device)
    n_acc = torch.zeros(B, dtype=torch.long, device=device)
    n_rej = torch.zeros(B, dtype=torch.long, device=device)

    for it in range(max_iterations):
        active = ~done & ~failed
        if not bool(active.any()):
            break
        stats.n_iterations += 1
        min_step = 10 * torch.abs(torch.nextafter(t, torch.full_like(t, float("inf"))) - t)
        too_small = active & (h_abs < min_step)
        failed = failed | too_small
        active = active & ~too_small
        if not bool(active.any()):
            break

        t_new = torch.minimum(t + h_abs, t1)
        h = torch.where(active, t_new - t, torch.ones_like(t))  # 非アクティブ要素は h = 1（計算は捨てる）
        h_abs = torch.where(active, h, h_abs)

        # ニュートン法の初期値と LU 分解（要素ごとに h が違う）
        Z0, scale, M_real, Mc_re, Mc_im, W = blk["predict"](t, h, t_old, h_prev, Q, y_old, y, have_sol, J, eye, Cc,
                                                             TIm, atol_t, rtol)
        if lu_cache is not None and (M_real.requires_grad or Mc_re.requires_grad or Mc_im.requires_grad):
            # Autograd may retain these factors for backward, so never overwrite them.
            lu_cache = None
        if lu_cache is None:
            LU_real = torch.linalg.lu_factor(M_real)
            LU_complex = torch.linalg.lu_factor(torch.complex(Mc_re, Mc_im))
            stats.n_lu += 1
        else:
            (LU_real, LU_complex), rebuilt = lu_cache.factor(M_real, Mc_re, Mc_im, h, active)
            stats.n_lu += int(rebuilt)

        # --- 選点系のニュートン反復（scipy solve_collocation_system） ---
        Z = Z0
        iterating = active.clone()
        converged = torch.zeros(B, dtype=torch.bool, device=device)
        n_iter = torch.zeros(B, dtype=torch.long, device=device)
        rate = torch.full((B,), float("nan"), dtype=dtype, device=device)
        dW_norm_old = torch.full((B,), float("nan"), dtype=dtype, device=device)
        for k in range(NEWTON_MAXITER):
            if not bool(iterating.any()):
                break
            if rhs_tiled is not None:  # 3 段を縦に積んで 1 回で評価する
                stats.n_rhs += 3
                F = rhs_tiled((t[None, :] + h[None, :] * Cc[:, None]).reshape(3 * B),
                              (y[None, :, :] + Z.transpose(0, 1)).reshape(3 * B, n)).reshape(3, B, n).transpose(0, 1)
            else:
                F = torch.stack([f(t + h * Cc[i], y + Z[:, i]) for i in range(3)], dim=1)  # (B, 3, n)
            finite = torch.isfinite(F).reshape(B, -1).all(dim=1)
            stop_nonfinite = iterating & ~finite
            iterating = iterating & finite
            F = torch.where(finite[:, None, None], F, torch.zeros_like(F))
            n_iter = torch.where(iterating | stop_nonfinite, n_iter + 1, n_iter)
            f_real, f_cr, f_ci = blk["residual"](F, W, h, ti_real, ti_cr, ti_ci)
            dW_real = lu_solve(*LU_real, f_real[..., None])[..., 0]
            dW_cplx = lu_solve(*LU_complex, torch.complex(f_cr, f_ci)[..., None])[..., 0]
            W, Z, rate, dW_norm_old, iterating, conv_now = blk["update"](
                dW_real, dW_cplx.real.contiguous(), dW_cplx.imag.contiguous(), scale, W, Z, Tm, rate, dW_norm_old,
                iterating, float(NEWTON_MAXITER - k), newton_tol)
            converged = converged | conv_now

        not_conv = active & ~converged
        # 収束しなかった要素：ヤコビアンが古ければ更新して同じ h で再試行、新しければ h を半分に
        need_jac = not_conv & ~current_jac
        if bool(need_jac.any()):
            J = jacobian_for(need_jac, J)
            current_jac = current_jac | need_jac
        halve = not_conv & ~need_jac
        h_abs = torch.where(halve, 0.5 * h_abs, h_abs)

        # --- 誤差の推定 ---
        conv = active & converged
        y_new, ZE, err_rhs, scale_e = blk["error"](y, Z, h, fy, Ec, atol_t, rtol)
        error = lu_solve(*LU_real, err_rhs[..., None])[..., 0]
        error_norm = _rms(error / scale_e)
        refine = conv & rejected & (error_norm > 1)
        if bool(refine.any()):
            f_err = f(t, y + error)
            error2 = lu_solve(*LU_real, (f_err + ZE)[..., None])[..., 0]
            error_norm = torch.where(refine, _rms(error2 / scale_e), error_norm)
        safety, factor = blk["factor"](error_norm, err_old, h_abs, h_abs_old, n_iter)

        reject = conv & (error_norm > 1)
        h_abs = torch.where(reject, h_abs * torch.clamp(safety * factor, min=MIN_FACTOR), h_abs)
        rejected = rejected | reject
        n_rej = n_rej + reject.long()

        accept = conv & ~reject
        if bool(accept.any()):
            recompute_jac = accept & (n_iter > 2) & (rate > 1e-3)
            fac, Q, y_old, t_old, h_prev, have_sol, y, t = blk["accept"](
                accept, recompute_jac, safety, factor, Z, Pm, Q, y, y_new, lo_t, hi_t, t, h, t1, y_old, t_old,
                h_prev, have_sol)
            f_new = f(t, y)
            fy = torch.where(accept[:, None], f_new, fy)
            if bool(recompute_jac.any()):
                J = jacobian_for(recompute_jac, J)
            current_jac = torch.where(accept, recompute_jac, current_jac)
            h_abs_old = torch.where(accept, h_start, h_abs_old)
            err_old = torch.where(accept, error_norm, err_old)
            h_abs = torch.where(accept, h * fac, h_abs)
            h_start = torch.where(accept, h_abs, h_start)
            rejected = torch.where(accept, torch.zeros_like(rejected), rejected)
            n_acc = n_acc + accept.long()
            done = done | (accept & (t >= t1))
    else:
        raise IntegrationError(f"solve_batch: {max_iterations} 回の反復で終わらなかった")

    stats.n_accepted = n_acc
    stats.n_rejected = n_rej
    stats.failed = failed
    if bool(failed.any()):
        raise IntegrationError(f"solve_batch: {int(failed.sum())} 要素で刻み幅が小さくなりすぎた")
    return (y, stats) if return_stats else y
