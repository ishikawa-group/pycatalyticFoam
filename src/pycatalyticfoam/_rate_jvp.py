"""組成に関する正味反応速度の前進微分。1 次、2 次の積に限る。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pair(C, DC, slot, cell, row, valid, S: tl.constexpr):
    # slot S は定数 1、それより大きい添字は化学種ごとの二乗。
    squared = slot > S
    col = tl.where(squared, slot - S - 1, slot)
    use = valid & (col != S)
    c = tl.load(C + cell * S + col, use, 1.)
    dc = tl.load(DC + row * S + col, use, 0.)
    return tl.where(squared, c * c, c), tl.where(squared, c * dc + dc * c, dc)


@triton.jit
def _product(C, DC, IDX, cell, row, rxn, valid, NR: tl.constexpr, S: tl.constexpr, N: tl.constexpr):
    first = tl.load(IDX + rxn, valid, S)
    p, dp = _pair(C, DC, first, cell, row, valid, S)
    for k in tl.static_range(1, N):
        slot = tl.load(IDX + k * NR + rxn, valid, S)
        c, dc = _pair(C, DC, slot, cell, row, valid, S)
        dp = dp * c + p * dc
        p = p * c
    return dp


@triton.jit
def _rates(C, DC, IFWD, IREV, REV, RATIO, K, DM, NET, BASE, IDX, OUT, B, NM: tl.constexpr, NR: tl.constexpr,
           S: tl.constexpr, NF: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // NR
    cell = row % B
    rxn = i % NR
    offset = cell * NR + rxn
    valid = row < B * S
    forward = _product(C, DC, IFWD, cell, row, rxn, valid, NR, S, NF)
    backward = _product(C, DC, IREV, cell, row, rxn, valid, NR, S, NB)
    rev = tl.load(REV + rxn, valid, False)
    reverse = tl.where(rev, backward * tl.load(RATIO + offset, valid, 0.), 0.)
    # 補正のない反応の速度定数は温度のみの関数。組成方向の微分は 0。
    j = tl.load(IDX + rxn, valid, -1)
    dk = tl.load(BASE + offset, valid, 0.) * tl.load(DM + row * NM + j, valid & (j >= 0), 0.)
    dr = ((forward - reverse) * tl.load(K + offset, valid, 0.)
          + tl.load(NET + offset, valid, 0.) * dk)
    tl.store(OUT + i, dr, valid)


def tangent(c, dc, left, right, rev, ratio, k, dmod, net, base, mapping):
    """d[(正反応の濃度積 − 逆反応の濃度積 × 逆反応係数) × 補正後の速度定数]。
    形は (組成の微分方向, セル, 反応)。積と和を別々に丸め、濃度 0 でも割り算をしない。
    """
    b, s = c.shape
    nr = k.shape[1]
    result = c.new_empty((s, b, nr))
    with torch.cuda.device(c.device):
        _rates[(triton.cdiv(result.numel(), 256),)](
            c.contiguous(), dc.contiguous(), left, right, rev.contiguous(), ratio.contiguous(),
            k.contiguous(), dmod.contiguous(), net.contiguous(), base.contiguous(), mapping, result,
            b, dmod.shape[2], nr, s, len(left), len(right), 256,
            enable_fp_fusion=False,
        )
    return result
