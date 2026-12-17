"""バッチの BDF 法（可変次数 1〜5 の NDF、scipy.integrate.BDF の写し）。

``solve_batch(..., method="bdf")`` から呼ばれる。要素（セル）ごとに独立に刻み幅・次数・ヤコビアン・LU 分解を持つ。
Radau IIA（``ode.solve_batch``）と比べた特徴：

- 1 ステップの手間が小さい：ニュートン反復 1 回に右辺 1 回と実数の前進後退代入 1 回（Radau は 3 段の右辺と、実数・
  複素数の 2 つの系）。LU 分解は刻み幅か次数を変えたときだけ（scipy と同じく、次数 + 1 ステップは同じ刻みを保つ）。
- ステップ数は多い（次数が低い分）。上流 OpenSMOKE++ の反応器も BDF 系。

scipy との違い：採用したステップの解を y_min / y_max に切り詰め（Radau 側と同じ OpenSMOKE 流）、差分表の 0 行目も
切り詰めた値にする。ヤコビアンはニュートン法が収束しないときだけ作り直す（scipy と同じ）。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

MAX_ORDER = 5
NEWTON_MAXITER = 4
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
EPS = np.finfo(float).eps

_KAPPA = np.array([0, -0.1850, -1 / 9, -0.0823, -0.0415, 0])
_GAMMA = np.hstack((0, np.cumsum(1 / np.arange(1, MAX_ORDER + 1))))
_ALPHA = (1 - _KAPPA) * _GAMMA
_ERROR_CONST = _KAPPA * _GAMMA + 1 / np.arange(1, MAX_ORDER + 2)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((x * x).mean(dim=-1))


def _R(order: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """scipy の compute_R を要素ごとに：(B, K, K)、K = MAX_ORDER + 1。次数を超える部分は単位行列。"""
    K = MAX_ORDER + 1
    dtype, device = factor.dtype, factor.device
    i = torch.arange(1, K, dtype=dtype, device=device)[:, None]
    j = torch.arange(1, K, dtype=dtype, device=device)[None, :]
    M = torch.zeros(factor.shape[0], K, K, dtype=dtype, device=device)
    M[:, 1:, 1:] = (i - 1 - factor[:, None, None] * j) / i
    M[:, 0, :] = 1.0
    R = torch.cumprod(M, dim=1)
    ii = torch.arange(K, device=device)
    block = (ii[None, :, None] <= order[:, None, None]) & (ii[None, None, :] <= order[:, None, None])
    return torch.where(block, R, torch.eye(K, dtype=dtype, device=device).expand_as(R))


def _change_D(D: torch.Tensor, order: torch.Tensor, factor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mask の要素だけ刻み幅を factor 倍したときの差分表に直す（scipy の change_D）。"""
    K = MAX_ORDER + 1
    f = torch.where(mask, factor, torch.ones_like(factor))
    RU = _R(order, f) @ _R(order, torch.ones_like(f))
    top = RU.transpose(1, 2) @ D[:, :K]
    out = D.clone()
    out[:, :K] = torch.where(mask[:, None, None], top, D[:, :K])
    return out


def _take(D: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """D (B, M, n) の各要素で行 idx[b] を取る → (B, n)。"""
    return D.gather(1, idx.clamp(0, D.shape[1] - 1)[:, None, None].expand(-1, 1, D.shape[2]))[:, 0]


def _put(D: torch.Tensor, idx: torch.Tensor, val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mask の要素だけ D[b, idx[b]] = val[b]。"""
    cur = _take(D, idx)
    new = torch.where(mask[:, None], val, cur)
    return D.scatter(1, idx.clamp(0, D.shape[1] - 1)[:, None, None].expand(-1, 1, D.shape[2]), new[:, None])


def solve_batch_bdf(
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
    jacobian_rows: Callable | None = None,
):
    """dy/dt = rhs(t, y) を t0 → t1 まで BDF でバッチ積分する（引数の意味は ``ode.solve_batch`` と同じ）。"""
    from .ode import IntegrationError, OdeStats, batched_jacobian

    y = y0.clone()
    B, n = y.shape
    dtype, device = y.dtype, y.device
    t0 = torch.as_tensor(t0, dtype=dtype, device=device).expand(B).clone()
    t1 = torch.as_tensor(t1, dtype=dtype, device=device).expand(B).clone()
    if bool((t1 < t0).any()):
        raise ValueError("t1 < t0 の積分には未対応")
    atol_t = torch.as_tensor(atol, dtype=dtype, device=device)
    rtol = float(rtol)
    newton_tol = max(10 * EPS / rtol, min(0.03, rtol ** 0.5))
    gamma = torch.as_tensor(_GAMMA, dtype=dtype, device=device)
    alpha = torch.as_tensor(_ALPHA, dtype=dtype, device=device)
    error_const = torch.as_tensor(_ERROR_CONST, dtype=dtype, device=device)
    eye = torch.eye(n, dtype=dtype, device=device)
    big = torch.finfo(dtype).max
    lo = (y_min.to(dtype=dtype, device=device) if y_min is not None
          else torch.full((n,), -big, dtype=dtype, device=device)).expand(B, n)
    hi = (y_max.to(dtype=dtype, device=device) if y_max is not None
          else torch.full((n,), big, dtype=dtype, device=device)).expand(B, n)
    stats = OdeStats()

    def f(t, yy):
        stats.n_rhs += 1
        return rhs(t, yy)

    def jacobian_for(mask, t_at, y_at, J_old):
        stats.n_jac += 1
        stats.n_jac_elements += int(mask.sum())
        if rhs_rows is None:
            J_new = batched_jacobian(f, t_at, y_at, jacobian)
            return J_new if J_old is None else torch.where(mask[:, None, None], J_new, J_old)
        rows = torch.nonzero(mask).squeeze(1)
        if jacobian_rows is not None:
            J_sub = jacobian_rows(t_at[rows], y_at[rows], rows)
        else:
            J_sub = batched_jacobian(lambda tt, yy: rhs_rows(tt, yy, rows), t_at[rows], y_at[rows], jacobian)
        return J_sub if J_old is None else J_old.index_copy(0, rows, J_sub)

    t = t0.clone()
    fy = f(t, y)
    interval = t1 - t
    if first_step is None:  # scipy select_initial_step（誤差推定の次数 1）
        scale = atol_t + y.abs() * rtol
        d0 = _rms(y / scale)
        d1 = _rms(fy / scale)
        h0 = torch.where((d0 < 1e-5) | (d1 < 1e-5), torch.full_like(d0, 1e-6), 0.01 * d0 / d1)
        h0 = torch.minimum(h0, interval)
        f1 = f(t + h0, y + h0[:, None] * fy)
        d2 = _rms((f1 - fy) / scale) / h0
        bigd = torch.maximum(d1, d2)
        h1 = torch.where((d1 <= 1e-15) & (d2 <= 1e-15), torch.clamp(h0 * 1e-3, min=1e-6), (0.01 / bigd) ** 0.5)
        h_abs = torch.minimum(torch.minimum(100 * h0, h1), interval)
    else:
        h_abs = torch.minimum(torch.as_tensor(first_step, dtype=dtype, device=device).expand(B).clone(), interval)

    # NaN は最小刻みとの比較もすり抜け、時刻が進まないまま反復上限に達する。
    if bool(((t < t1) & ~torch.isfinite(h_abs)).any()):
        raise IntegrationError("nonfinite initial step size")

    D = torch.zeros(B, MAX_ORDER + 3, n, dtype=dtype, device=device)
    D[:, 0] = y
    D[:, 1] = fy * h_abs[:, None]
    order = torch.ones(B, dtype=torch.long, device=device)
    n_equal = torch.zeros(B, dtype=torch.long, device=device)
    J = jacobian_for(torch.ones(B, dtype=torch.bool, device=device), t, y, None)
    current_jac = torch.ones(B, dtype=torch.bool, device=device)
    LU = torch.zeros(B, n, n, dtype=dtype, device=device)
    piv = torch.ones(B, n, dtype=torch.int32, device=device)
    lu_valid = torch.zeros(B, dtype=torch.bool, device=device)
    done = t >= t1
    failed = torch.zeros(B, dtype=torch.bool, device=device)
    n_acc = torch.zeros(B, dtype=torch.long, device=device)
    n_rej = torch.zeros(B, dtype=torch.long, device=device)
    rows_k = torch.arange(MAX_ORDER + 1, device=device)

    for _ in range(max_iterations):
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

        # 区間の終わりを越えるなら、刻みを縮めて差分表を直す
        over = active & (t + h_abs > t1)
        if bool(over.any()):
            fac = torch.where(over, (t1 - t) / h_abs, torch.ones_like(t))
            D = _change_D(D, order, fac, over)
            n_equal = torch.where(over, torch.zeros_like(n_equal), n_equal)
            lu_valid = lu_valid & ~over
            h_abs = torch.where(over, t1 - t, h_abs)
        t_new = torch.where(over, t1, t + h_abs)
        h = torch.where(active, t_new - t, torch.ones_like(t))
        h_abs = torch.where(active, h, h_abs)

        in_order = rows_k[None, :] <= order[:, None]  # (B, K)
        y_pred = (D[:, : MAX_ORDER + 1] * in_order[:, :, None]).sum(1)
        scale = atol_t + rtol * y_pred.abs()
        g = torch.where(in_order & (rows_k[None, :] >= 1), gamma[rows_k][None, :], torch.zeros_like(h)[:, None])
        a_ord = alpha[order]
        psi = (D[:, : MAX_ORDER + 1] * g[:, :, None]).sum(1) / a_ord[:, None]
        c = h / a_ord

        need_lu = active & ~lu_valid
        if bool(need_lu.any()):
            rows = torch.nonzero(need_lu).squeeze(1)
            LU_sub, piv_sub = torch.linalg.lu_factor(eye - c[rows, None, None] * J[rows])
            LU = LU.index_copy(0, rows, LU_sub)
            piv = piv.index_copy(0, rows, piv_sub)
            lu_valid = lu_valid | need_lu
            stats.n_lu += 1

        # ニュートン法（scipy solve_bdf_system）
        d = torch.zeros_like(y)
        y_new = y_pred.clone()
        dy_norm_old = torch.full((B,), float("nan"), dtype=dtype, device=device)
        iterating = active.clone()
        converged = torch.zeros(B, dtype=torch.bool, device=device)
        n_iter = torch.zeros(B, dtype=torch.long, device=device)
        for k in range(NEWTON_MAXITER):
            if not bool(iterating.any()):
                break
            fv = f(t_new, y_new)
            finite = torch.isfinite(fv).all(dim=1)
            iterating = iterating & finite
            fv = torch.where(finite[:, None], fv, torch.zeros_like(fv))
            dy = torch.linalg.lu_solve(LU, piv, (c[:, None] * fv - psi - d)[..., None])[..., 0]
            dy_norm = _rms(dy / scale)
            have_rate = torch.isfinite(dy_norm_old)
            rate = dy_norm / dy_norm_old
            diverge = iterating & have_rate & ((rate >= 1) | (rate ** (NEWTON_MAXITER - k) / (1 - rate) * dy_norm > newton_tol))
            iterating = iterating & ~diverge
            y_new = torch.where(iterating[:, None], y_new + dy, y_new)
            d = torch.where(iterating[:, None], d + dy, d)
            conv_now = iterating & ((dy_norm == 0) | (have_rate & (rate / (1 - rate) * dy_norm < newton_tol)))
            converged = converged | conv_now
            n_iter = torch.where(conv_now, torch.full_like(n_iter, k + 1), n_iter)
            iterating = iterating & ~conv_now
            dy_norm_old = torch.where(iterating, dy_norm, dy_norm_old)

        not_conv = active & ~converged
        need_jac = not_conv & ~current_jac  # ヤコビアンが古ければ作り直して同じ刻みで再試行
        if bool(need_jac.any()):
            J = jacobian_for(need_jac, t_new, y_pred, J)
            current_jac = current_jac | need_jac
            lu_valid = lu_valid & ~need_jac
        halve = not_conv & ~need_jac  # 新しいヤコビアンでも収束しなければ刻みを半分に
        if bool(halve.any()):
            h_abs = torch.where(halve, 0.5 * h_abs, h_abs)
            D = _change_D(D, order, torch.full_like(h_abs, 0.5), halve)
            n_equal = torch.where(halve, torch.zeros_like(n_equal), n_equal)
            lu_valid = lu_valid & ~halve

        conv = active & converged
        safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter.to(dtype))
        scale2 = atol_t + rtol * y_new.abs()
        error_norm = _rms(error_const[order][:, None] * d / scale2)
        reject = conv & (error_norm > 1)
        if bool(reject.any()):  # 収束はしたので LU はそのまま（scipy と同じ）
            fac = torch.clamp(safety * error_norm ** (-1.0 / (order.to(dtype) + 1)), min=MIN_FACTOR)
            h_abs = torch.where(reject, h_abs * fac, h_abs)
            D = _change_D(D, order, fac, reject)
            n_equal = torch.where(reject, torch.zeros_like(n_equal), n_equal)
            n_rej = n_rej + reject.long()

        accept = conv & ~reject
        if bool(accept.any()):
            y_acc = torch.minimum(torch.maximum(y_new, lo), hi)
            t = torch.where(accept, t_new, t)
            y = torch.where(accept[:, None], y_acc, y)
            # 差分表の更新：D[q+2] = d − D[q+1]、D[q+1] = d、D[i] += D[i+1]（i = q … 0）
            Dn = _put(D, order + 2, d - _take(D, order + 1), accept)
            Dn = _put(Dn, order + 1, d, accept)
            for i in range(MAX_ORDER, -1, -1):
                m = accept & (i <= order)
                Dn[:, i] = torch.where(m[:, None], Dn[:, i] + Dn[:, i + 1], Dn[:, i])
            Dn[:, 0] = torch.where(accept[:, None], y_acc, Dn[:, 0])
            D = Dn
            n_equal = torch.where(accept, n_equal + 1, n_equal)
            current_jac = current_jac & ~accept
            n_acc = n_acc + accept.long()
            done = done | (accept & (t >= t1))

            # 次数と刻みの見直し（同じ刻みで 次数 + 1 ステップ進んだ要素）
            sel = accept & ~done & (n_equal >= order + 1)
            if bool(sel.any()):
                inf = torch.full_like(error_norm, float("inf"))
                err_m = torch.where(order > 1, _rms(error_const[order - 1][:, None] * _take(D, order) / scale2), inf)
                err_p = torch.where(order < MAX_ORDER,
                                    _rms(error_const[(order + 1).clamp(max=MAX_ORDER)][:, None]
                                         * _take(D, order + 2) / scale2), inf)
                norms = torch.stack([err_m, error_norm, err_p], dim=1)
                expo = order.to(dtype)[:, None] + torch.arange(3, dtype=dtype, device=device)[None, :]
                factors = norms ** (-1.0 / expo)
                delta = torch.argmax(factors, dim=1) - 1
                new_order = (order + delta).clamp(1, MAX_ORDER)
                fac = torch.clamp(safety * factors.max(dim=1).values, max=MAX_FACTOR)
                h_abs = torch.where(sel, h_abs * fac, h_abs)
                D = _change_D(D, new_order, fac, sel)
                order = torch.where(sel, new_order, order)
                n_equal = torch.where(sel, torch.zeros_like(n_equal), n_equal)
                lu_valid = lu_valid & ~sel
    else:
        raise IntegrationError(f"solve_batch_bdf: {max_iterations} 回の反復で終わらなかった")

    stats.n_accepted = n_acc
    stats.n_rejected = n_rej
    stats.failed = failed
    if bool(failed.any()):
        raise IntegrationError(f"solve_batch_bdf: {int(failed.sum())} 要素で刻み幅が小さくなりすぎた")
    return (y, stats) if return_stats else y
