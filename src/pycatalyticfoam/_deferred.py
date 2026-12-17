"""定常反復用。高次対流を含む元の式の残差と、増分だけに加える面の項。"""

import torch

from pyopenfoam.matrix import FvMatrix
from pyopenfoam.solvers import _norm_factor, ldu_matvec


def steady_residual(matrix: FvMatrix) -> torch.Tensor:
    """疑似時間項・遅延補正を入れる前のスカラー方程式の OpenFOAM 初期残差。"""
    addr, x = matrix.addressing, matrix.psi.internal
    diag, b = matrix.D(), matrix._full_source()
    ax = ldu_matvec(addr, diag, matrix.lower, matrix.upper, x)
    return (b - ax).abs().sum() / _norm_factor(addr, diag, matrix.lower, matrix.upper, x, b, ax)


def correction_coefficient(flux: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """内部面での風上との差に、増分の振動を抑える 1.5 |φ| を足す。"""
    return (flux.clamp_min(0) - flux * weights) + 1.5 * flux.abs()


def defer_correction(matrix: FvMatrix, coeff: torch.Tensor, *, balanced_flux: torch.Tensor | None = None) -> None:
    """面に c_P δY_P − c_N δY_N を等量逆符号で加える。δY = Y_new − Y_k がゼロなら消える。

    通常は c_P = c_N = c。定常 BA で風下の Y が高い面では、風上セルの右辺から
    c (Y_down − Y_up) を引くと空のセルでも負になる。その面では風下側の係数を
    c_up Y_up / Y_down とする。両側の旧値に掛けた項が等しくなり、右辺は 0 になる。
    """
    m, y = matrix.mesh, matrix.psi.internal
    p, n = m.own_int, m.neighbour
    u, v = y[p], y[n]
    cp = cn = coeff
    rhs = coeff * (u - v)
    if balanced_flux is not None:
        rising = balanced_flux * (v - u) > 0
        larger = torch.maximum(u, v)
        # 風上との差を d とすると、面の制限から d (Y_down − Y_up) ≤ |φ| Y_up。
        # 主対流分は c_up = d + |φ| で c_down ≥ d となり、非対角項が正にならない。
        # 通常の 1.5 |φ| のうち余分な 0.5 |φ| は外す。Jc と拡散の係数はそのまま含める。
        up = coeff - 0.5 * balanced_flux.abs()
        smaller = torch.minimum(u, v)
        down = up * smaller / torch.where(rising, larger, 1.0)
        # φ − wφ の桁落ちで、上限の面では実際の非対角係数が down をわずかに超え得る。
        # そのときは行列側の値を使い、旧値での相殺を保つよう風上側も合わせる。
        offdiag = torch.where(u > v, matrix.lower, matrix.upper)
        adjust = rising & (smaller > 0) & (offdiag > down)
        up = torch.where(adjust, offdiag * larger / torch.where(adjust, smaller, 1.0), up)
        down = torch.where(adjust, offdiag, down)
        cp = torch.where(rising, torch.where(u > v, down, up), coeff)
        cn = torch.where(rising, torch.where(v > u, down, up), coeff)
        rhs = torch.where(rising, 0.0, rhs)
    matrix.lower -= cp
    matrix.upper -= cn
    matrix.diag.index_add_(0, p, cp).index_add_(0, n, cn)
    matrix.source.index_add_(0, p, rhs).index_add_(0, n, -rhs)
