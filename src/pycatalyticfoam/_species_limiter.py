"""主対流用。化学種を行、内部面を列とした補正係数を計算する。"""

import torch

from pyopenfoam.schemes import upwind_weights


def _divide_or_zero(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # 呼び出し側では分母が 0 なら分子も 0。一律の微量種しきい値を設けない。
    return a / torch.where(b == 0, 1.0, b)


def _balanced(delta: torch.Tensor, slope: torch.Tensor, ceiling: torch.Tensor | None = None) -> torch.Tensor:
    """同符号の van Albada を線形補間までに制限し、面ごとに補正流束の総和を 0 にする。"""
    product = slope * delta
    square = slope.square()
    # a = slope / delta とすると、a > 0 で min(1, (a²+a)/(a²+1))。
    raw = _divide_or_zero(square + product, square + delta.square())
    limit = torch.where(product > 0, raw.clamp_max(1.0), 0.0)
    if ceiling is not None:
        limit = torch.minimum(limit, ceiling)
    # φ (w_up − w_linear) は全種共通なので和の比較から消せる。
    # MULES::limitSumCorr と同じく、絶対値の総和が大きい側だけを縮める。
    correction = limit * delta
    pos = correction.clamp_min(0).sum(dim=0)
    neg = (-correction).clamp_min(0).sum(dim=0)
    total = torch.minimum(pos, neg)
    return limit * torch.where(delta > 0, _divide_or_zero(total, pos), _divide_or_zero(total, neg))


def species_weights(mesh, flux, fields, grads, strategy: str, *, steady: bool = False) -> torch.Tensor:
    """主対流の owner 重み (種数, 全面数)。境界は通常どおりパッチ場に任せる。"""
    p, n = mesh.own_int, mesh.neighbour
    ni = mesh.n_internal_faces
    up = torch.where(flux[:ni] >= 0, p, n)
    direction = mesh.C[n] - mesh.C[p]
    delta = torch.stack([f.internal[n] - f.internal[p] for f in fields])
    slope = torch.stack([(direction * g[up]).sum(-1) for g in grads])
    if strategy != "balanced":
        raise ValueError(f"unknown species limiter {strategy!r}")
    w = upwind_weights(mesh, flux).expand(len(fields), -1).clone()
    ceiling = None
    if steady:
        # 面への正の増分は風上の Y まで。風上が空なら対流で持ち出せない。
        # 符号ごとの総和を合わせる前に制限すれば、他の種まで風上に戻さずに済む。
        donor = torch.stack([f.internal[up] for f in fields]).clamp_min(0)
        increment = (w[:, :ni] - mesh.weights[:ni]) * delta
        restrict = increment > donor
        ceiling = torch.where(restrict, donor / torch.where(restrict, increment, 1.0), 1.0)
    limit = _balanced(delta, slope, ceiling)
    w[:, :ni] = torch.lerp(w[:, :ni], mesh.weights[:ni], limit)
    return w


def transient_correction(mesh, flux, fields, weights, rho_old, dt, *, limit):
    """風上を陰に残し、BA との差だけを遅らせる。内部面の補正流量 [kg/s] と風上重みを返す。

    limit=True のとき、セルごとに補正による流出を時間項の既知の質量までに制限する。全種共通の面係数で
    BA のゼロ和を保つ。対流単独の右辺を非負にする制限で、拡散・反応の有界性は別問題。
    """
    ni = mesh.n_internal_faces
    p, n = mesh.own_int, mesh.neighbour
    up = upwind_weights(mesh, flux)
    delta = torch.stack([f.internal[n] - f.internal[p] for f in fields])
    corr = flux[:ni] * (up[:ni] - weights[:, :ni]) * delta
    if not limit:
        return up, corr
    available = torch.stack([f.old.internal for f in fields]) * (rho_old * mesh.V / dt)
    outgoing = torch.zeros_like(available)
    outgoing.index_add_(1, p, corr.clamp_min(0))
    outgoing.index_add_(1, n, (-corr).clamp_min(0))
    ratio = torch.where(outgoing > available, _divide_or_zero(available, outgoing).clamp_min(0), 1.)
    scale = torch.where(corr > 0, ratio[:, p], torch.where(corr < 0, ratio[:, n], 1.)).amin(dim=0)
    return up, corr * scale
