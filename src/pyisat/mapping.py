"""写像勾配 A = ∂R(φ)/∂φ（上流 `solver/isat/mappingGradient4OpenFOAM.h` と `numericalJacobian4ISAT.H`）。

ヤコビアンは右辺 f(y) の前進差分（Buzzi の刻み）を、全列・全セル分まとめて 1 回の右辺呼び出しで評価する。
A は陰的 Euler の伝播行列 (I - Δt J)^-1 を部分段ごとに掛けたもの。

``convention``:

- ``"upstream"``：上流の呼び出しを再現する。上流は
  ``calcMappingGradient(φ, Rφ, A, sF, luSolver, (tf-t0), numberSubSteps, &ode)`` と呼ぶが、関数の引数順は
  ``(…, typeSolver, nsubsteps, dt, ode)`` なので、nsubsteps = (unsigned)(tf-t0)（Δt < 1 s なら 0）、
  dt = numberSubSteps（既定 1.0 s）になっている。さらに J は行だけ sF 倍する（J_ij·sF_i）。
- ``"consistent"``：関数の意図どおり nsubsteps = numberSubSteps、dt = 実際の Δt とし、
  スケールは相似変換 S J S^-1（J_ij·sF_i/sF_j）にする。sF がすべて 1 なら後者の違いはない。
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

# OpenSMOKE++ の定数（OpenSMOKEStdInclude.h / OpenSMOKEFunctions.hpp）
OPENSMOKE_TINY_FLOAT = float(np.float32(1.175494351e-38))
OPENSMOKE_MACH_EPS_DOUBLE = 2.0 ** -52
ZERO_DER = math.sqrt(OPENSMOKE_TINY_FLOAT)
ETA2 = math.sqrt(OPENSMOKE_MACH_EPS_DOUBLE)
TOLR = 1.0e-7
TOLA = 1.0e-12

RhsRows = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""``f(y_rows (M,n), cell (M,)) -> dy/dt (M,n)``。cell は各行が属するバッチ内のセル番号。"""


def jacobian_steps(y: torch.Tensor) -> torch.Tensor:
    """`numericalJacobian` の刻み dy（y と同形）。"""
    ay = y.abs()
    error_weight = 1.0 / (TOLA + TOLR * ay)
    hJ = ETA2 * torch.maximum(y, 1.0 / error_weight).abs()
    hJf = 1.0 / error_weight
    hJ = torch.maximum(hJ, hJf).clamp_min(ZERO_DER)
    return torch.minimum(hJ, 1.0e-3 + 1.0e-3 * ay)


def numerical_jacobian(f: RhsRows, y: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """前進差分の J_ij = ∂f_i/∂y_j（スケールなし）を (B,n,n) で返す。右辺は 1 回（B·(n+1) 行）だけ呼ぶ。"""
    B, n = y.shape
    dy = jacobian_steps(y)
    Y = y[:, None, :].repeat(1, n + 1, 1)
    idx = torch.arange(n, device=y.device)
    Y[:, idx + 1, idx] = Y[:, idx + 1, idx] + dy
    F = f(Y.reshape(B * (n + 1), n), cell.repeat_interleave(n + 1)).reshape(B, n + 1, n)
    # 上流は実際の差 (y+dy)-y ではなく dy で割る
    Jt = (F[:, 1:, :] - F[:, :1, :]) / dy[:, :, None]  # Jt[b,k,i] = ∂f_i/∂y_k
    return Jt.transpose(1, 2).contiguous()


def mapping_gradient(f: RhsRows, phi0: torch.Tensor, phiF: torch.Tensor, sF: torch.Tensor, dt: float,
                     number_substeps: int, cell: torch.Tensor, convention: str = "consistent") -> torch.Tensor:
    """`calcMappingGradient` のバッチ版。φ はスケール済み（φ = y·sF）。戻り値 A (B,n,n)。

    LU は torch.linalg.solve（部分ピボット）。``luFactorization Full`` との差は丸め誤差だけ。
    """
    if convention == "upstream":
        nsub = int(dt) if dt >= 0 else 0  # double → unsigned int の切り捨て
        dt_eff = float(number_substeps)
    elif convention == "consistent":
        nsub = int(number_substeps)
        dt_eff = float(dt)
    else:
        raise ValueError(f"convention は upstream / consistent: {convention}")
    B, n = phi0.shape
    omega0 = phi0 / sF
    omegaF = phiF / sF
    if nsub == 0:
        points = [omega0]
        h = dt_eff
    else:
        points = [omega0 + (omegaF - omega0) * (k / nsub) for k in range(1, nsub + 1)]
        h = dt_eff / nsub
    m = len(points)
    J = numerical_jacobian(f, torch.cat(points, dim=0), cell.repeat(m)).reshape(m, B, n, n)
    if convention == "upstream":
        J = J * sF[:, None]
    else:
        J = J * sF[:, None] / sF[None, :]
    eye = torch.eye(n, dtype=phi0.dtype, device=phi0.device).expand(B, n, n)
    A = eye.clone()
    for k in range(m):
        A = torch.linalg.solve(eye - J[k] * h, A)
    return A


def flow_map_gradient(direct_rows: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], y0: torch.Tensor,
                      sF: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """右辺が無いときの代替：直接積分そのものを前進差分して A = S (∂y1/∂y0) S^-1 を作る（上流にはない）。"""
    B, n = y0.shape
    dy = jacobian_steps(y0)
    Y = y0[:, None, :].repeat(1, n + 1, 1)
    idx = torch.arange(n, device=y0.device)
    Y[:, idx + 1, idx] = Y[:, idx + 1, idx] + dy
    Y1 = direct_rows(Y.reshape(B * (n + 1), n), cell.repeat_interleave(n + 1)).reshape(B, n + 1, n)
    G = ((Y1[:, 1:, :] - Y1[:, :1, :]) / dy[:, :, None]).transpose(1, 2)
    return G * sF[:, None] / sF[None, :]
