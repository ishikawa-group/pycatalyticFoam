"""Eigen の Householder QR（R 因子）を numpy で写したもの。

上流 `chemComp` は EOA の Cholesky 因子 L^T を ``qr.matrixQR().triangularView<Upper>()`` で取る。
`qrFactorization` の 3 種は Eigen の 3 つの分解に対応する。

- ``"NoPivoting"`` → ``Eigen::HouseholderQR``（qrType 2）
- ``"Partial"``    → ``Eigen::ColPivHouseholderQR``（qrType 1、列ピボット）
- ``"Full"``       → ``Eigen::FullPivHouseholderQR``（qrType 0、行列とも最大要素ピボット）

EOA では M P = Q R の列置換を戻し、元の座標系の因子 R P^T を使う。
"""
from __future__ import annotations

import numpy as np

QR_TYPES = {"Full": 0, "Partial": 1, "NoPivoting": 2}
_TINY = np.finfo(np.float64).tiny  # std::numeric_limits<double>::min()
_EPS = np.finfo(np.float64).eps


def _make_householder_in_place(x: np.ndarray) -> tuple[float, float]:
    """``makeHouseholderInPlace``：x[1:] に essential を書き、(tau, beta) を返す。"""
    c0 = float(x[0])
    tail = x[1:]
    tail_sq = float(tail @ tail) if tail.size else 0.0
    if tail_sq <= _TINY:
        tail[:] = 0.0
        return 0.0, c0
    beta = float(np.sqrt(c0 * c0 + tail_sq))
    if c0 >= 0.0:
        beta = -beta
    tail /= (c0 - beta)
    return (beta - c0) / beta, beta


def _apply_householder_on_the_left(block: np.ndarray, essential: np.ndarray, tau: float) -> None:
    """``applyHouseholderOnTheLeft``：block ← (I - tau v v^T) block、v = [1; essential]。"""
    if block.shape[1] == 0:
        return
    if block.shape[0] == 1:
        block *= (1.0 - tau)
        return
    if tau != 0.0:
        tmp = essential @ block[1:, :]
        tmp += block[0, :]
        block[0, :] -= tau * tmp
        block[1:, :] -= tau * np.outer(essential, tmp)


def _householder_unpivoted(m: np.ndarray) -> None:
    rows, cols = m.shape
    for k in range(min(rows, cols)):
        tau, beta = _make_householder_in_place(m[k:, k])
        m[k, k] = beta
        _apply_householder_on_the_left(m[k:, k + 1:], m[k + 1:, k], tau)


def _householder_colpiv(m: np.ndarray, perm: np.ndarray) -> None:
    rows, cols = m.shape
    size = min(rows, cols)
    norms_updated = np.linalg.norm(m, axis=0)
    norms_direct = norms_updated.copy()
    downdate_threshold = np.sqrt(_EPS)
    for k in range(size):
        j = k + int(np.argmax(norms_updated[k:]))
        if j != k:
            m[:, [k, j]] = m[:, [j, k]]
            perm[[k, j]] = perm[[j, k]]
            norms_updated[[k, j]] = norms_updated[[j, k]]
            norms_direct[[k, j]] = norms_direct[[j, k]]
        tau, beta = _make_householder_in_place(m[k:, k])
        m[k, k] = beta
        _apply_householder_on_the_left(m[k:, k + 1:], m[k + 1:, k], tau)
        for jj in range(k + 1, cols):
            if norms_updated[jj] != 0.0:
                temp = abs(m[k, jj]) / norms_updated[jj]
                temp = (1.0 + temp) * (1.0 - temp)
                temp = max(temp, 0.0)
                temp2 = temp * (norms_updated[jj] / norms_direct[jj]) ** 2
                if temp2 <= downdate_threshold:
                    norms_direct[jj] = np.linalg.norm(m[k + 1:, jj])
                    norms_updated[jj] = norms_direct[jj]
                else:
                    norms_updated[jj] *= np.sqrt(temp)


def _householder_fullpiv(m: np.ndarray, perm: np.ndarray) -> None:
    rows, cols = m.shape
    size = min(rows, cols)
    precision = _EPS * size
    biggest = 0.0
    for k in range(size):
        corner = np.abs(m[k:, k:])
        # Eigen の maxCoeff は列優先で走査し、最初の最大を採る
        flat = int(np.argmax(corner.T))
        c, r = divmod(flat, corner.shape[0])
        r += k
        c += k
        biggest_in_corner = abs(m[r, c])
        if k == 0:
            biggest = biggest_in_corner
        if biggest_in_corner <= biggest * precision:  # isMuchSmallerThan → 残りは手付かず
            break
        if r != k:
            m[[k, r], k:] = m[[r, k], k:]
        if c != k:
            m[:, [k, c]] = m[:, [c, k]]
            perm[[k, c]] = perm[[c, k]]
        tau, beta = _make_householder_in_place(m[k:, k])
        m[k, k] = beta
        _apply_householder_on_the_left(m[k:, k + 1:], m[k + 1:, k], tau)


def qr_r(matrix: np.ndarray, qr_type: int | str = 0) -> np.ndarray:
    """Eigen の ``matrixQR().triangularView<Upper>()`` に相当する上三角 R を返す。"""
    return _qr_factor(matrix, qr_type, restore=False)


def _qr_factor(matrix: np.ndarray, qr_type: int | str, *, restore: bool = True) -> np.ndarray:
    """restore=True なら元の列順で F^T F = M^T M となる因子を返す。行置換は直交変換に含まれる。"""
    if isinstance(qr_type, str):
        qr_type = QR_TYPES[qr_type]
    m = np.array(matrix, dtype=np.float64, order="C", copy=True)
    perm = np.arange(m.shape[1])
    if qr_type == 0:
        _householder_fullpiv(m, perm)
    elif qr_type == 1:
        _householder_colpiv(m, perm)
    elif qr_type == 2:
        if m.shape[0] >= m.shape[1]:
            # Eigen HouseholderQR と LAPACK dgeqrf は同じ Householder（符号規約も同じ）→ 速い LAPACK を使う
            return np.linalg.qr(m, mode="r")
        _householder_unpivoted(m)
    else:
        raise ValueError(f"qr_type は 0/1/2: {qr_type}")
    r = np.triu(m)
    return r[:, np.argsort(perm)] if restore else r
