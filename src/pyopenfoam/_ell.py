"""化学種をまとめた CUDA の行列積。固定幅の ELLPACK に収まる格子向け。"""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _matvec(diag, weights, cols, x, out, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    cell = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    species = tl.program_id(1)
    row = species * N + cell
    valid = cell < N
    y = tl.load(diag + row, valid, 0.) * tl.load(x + row, valid, 0.)
    for k in tl.static_range(K):
        col = tl.load(cols + k * N + cell, valid, -1)
        w = tl.load(weights + (species * K + k) * N + cell, valid, 0.)
        y += w * tl.load(x + species * N + col, valid & (col >= 0), 0.)
    tl.store(out + row, y, valid)


@triton.jit
def _update_vectors(x, r, v, y, z, s, t, v_new, alpha, omega, active, conv_s,
                    xo, ro, vo, abs_r, N: tl.constexpr, BLOCK: tl.constexpr):
    cell = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = tl.program_id(1)
    row = i * N + cell
    valid = cell < N
    a = tl.load(active + i)
    done = tl.load(conv_s + i)
    w = tl.load(omega + i)
    old = tl.load(x + row, valid, 0.)
    xs = old + tl.load(alpha + i) * tl.load(y + row, valid, 0.)
    xf = xs + w * tl.load(z + row, valid, 0.)
    rf = tl.load(s + row, valid, 0.) - w * tl.load(t + row, valid, 0.)
    tl.store(xo + row, tl.where(a, tl.where(done, xs, xf), old), valid)
    tl.store(ro + row, tl.where(a & ~done, rf, tl.load(r + row, valid, 0.)), valid)
    tl.store(vo + row, tl.where(a, tl.load(v_new + row, valid, 0.), tl.load(v + row, valid, 0.)), valid)
    tl.store(abs_r + row, tl.abs(rf), valid)


def _bicg_update(x, r, v, y, z, s, t, v_new, alpha, omega, active, conv_s):
    """連続な (系, セル) のみ。積と和を別々に丸め、ノルムの縮約順も PyTorch のままにする。"""
    batch, n = x.shape
    out = tuple(torch.empty_like(x) for _ in range(4))
    with torch.cuda.device(x.device):
        _update_vectors[(triton.cdiv(n, 256), batch)](
            x, r, v, y, z, s, t, v_new, alpha, omega, active, conv_s, *out, n, 256, enable_fp_fusion=False
        )
    return out


def build_indices(addr):
    """同じセル内では upper、lower の順に面番号を保つ。末尾の 0 係数で不足分を埋める。"""
    n = addr.n_cells
    owner = addr.owner.cpu().numpy()
    neighbour = addr.neighbour.cpu().numpy()
    rows = np.concatenate((owner, neighbour))
    if not len(rows) or rows.min() < 0 or rows.max() >= n:
        return None
    counts = np.bincount(rows, minlength=n)
    width = int(counts.max())
    if width > 12:  # 多面体の最大面数が大きい格子では余白が大きくなりすぎる
        return None
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    slot = np.arange(len(rows)) - (counts.cumsum() - counts)[rows]
    faces = np.full((width, n), len(order), dtype=np.int64)
    cols = np.full((width, n), -1, dtype=np.int32)
    faces[slot, rows] = order
    cols[slot, rows] = np.concatenate((neighbour, owner))[order]
    return torch.as_tensor(faces, device=addr.owner.device), torch.as_tensor(cols, device=addr.owner.device)


def prepare(indices, diag, lower, upper):
    """面と隣接セルの対応だけを共有し、係数は線形方程式を解くたびに詰め直す。"""
    faces, cols = indices
    width, n = faces.shape
    batch = diag.shape[0]
    if batch * width * n >= 2**31 or batch > 65535:
        return None
    weights = torch.cat((upper, lower, diag.new_zeros((batch, 1))), dim=1)[:, faces].contiguous()

    def multiply(x):
        out = torch.empty_like(diag)
        with torch.cuda.device(diag.device):
            _matvec[(triton.cdiv(n, 256), batch)](
                diag, weights, cols, x.contiguous(), out, n, width, 256, enable_fp_fusion=False
            )
        return out

    multiply._bicg_update = _bicg_update
    return multiply
