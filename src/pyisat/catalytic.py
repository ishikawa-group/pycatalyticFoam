"""catalyticFoam の ISAT 化学（`solver/isat/chemistryHeterogeneous_ISAT.H` / `chemistryHomogeneous_ISAT.H`）。

pyopensmoke に依存しない。反応器は呼び出し側が 2 つの関数で渡す。

- ``direct(dt, y0 (B,n)[, params]) -> y1 (B,n)``：直接積分（DI）。上流同様、正規化前の解を返すこと。
- ``rhs(y (M,n)[, params]) -> dy/dt (M,n)``：写像勾配の数値ヤコビアン用の右辺（上流 ``GetEquations``）。
  省略すると DI そのものを差分して勾配を作る（上流にはない代替。DI を n+1 回分まとめて呼ぶ）。

``params`` はセルごとの、組成ベクトルに含まれない量（定圧なら p と触媒面積、定容なら V と面積など）。
テンソル（先頭次元 B）・その dict/tuple・None を受け付け、行の取り出しに合わせて同じ添字で切って渡す。
**ISAT の表はこれらを見ていない**（上流も同じ）。p や面積がセルごとに大きく違う場合（sphere の面）は、
同じ φ でも写像が違うのに検索で当たってしまう点に注意。

組成ベクトル y（スケール前、反応器の状態そのもの）:

- 不均一（触媒セル）: ``[Y_1..Y_NG, m = ρV, Γ_1..Γ_NP, z_1..z_NS, T]``（NEQ = NG+1+NP+NS+1）
- 均一（触媒に接しないセル）: ``[Y_1..Y_NG, T]``

表は φ = y·sF（sF = 1/scalingFactors）で引き、戻すときは上流どおり
検索で当たれば y1 = max(R(φ), 0)/sF、DI なら DI の解そのもの（R(φ) は max(y1,0)·sF で表に入れる）。
正規化（`normalizeMassAndSiteFractions`）は呼び出し側で全セルに行うこと。

セルの処理順序：上流はセルを 1 つずつ「検索 → 外れたら DI → grow か add → cleanAndBalance」と進めるので、
結果は処理順に依存する（前のセルで追加された葉で後のセルが当たる）。``mode="replay"``（既定）は
(1) 凍結した表に対して副作用なしで検索だけ行い、外れると予想したセルを 1 回のバッチ DI でまとめて積分し、
(2) セル順に本物の検索 → grow/add → cleanAndBalance をやり直す。(2) で予想が外れたセル
（前のセルの追加で当たるようになった）は DI を捨てて検索結果を使い、逆に当たらなくなったセルは
その場で 1 セルだけ DI する。DI がバッチに依らなければ結果は ``mode="sequential"``（上流そのもの）と一致する。
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .isat import ISAT
from .mapping import flow_map_gradient, mapping_gradient
from .options import IsatPhaseOptions


def heterogeneous_names(gas_species: Sequence[str], site_species: Sequence[str], n_site_phases: int = 1) -> list[str]:
    """不均一の組成ベクトルの成分名（``mass``, ``gamma:<i>``, ``T`` を含む）。"""
    return [*gas_species, "mass", *[f"gamma:{i}" for i in range(n_site_phases)], *site_species, "T"]


def homogeneous_names(gas_species: Sequence[str]) -> list[str]:
    return [*gas_species, "T"]


def _take(params: Any, idx: torch.Tensor) -> Any:
    if params is None:
        return None
    if isinstance(params, torch.Tensor):
        return params[idx] if params.dim() > 0 else params
    if isinstance(params, dict):
        return {k: _take(v, idx) for k, v in params.items()}
    if isinstance(params, (tuple, list)):
        return type(params)(_take(v, idx) for v in params)
    return params


@dataclass
class IsatStepStats:
    """1 回の ``integrate_batch`` の内訳。"""

    cells: int = 0
    retrieved: int = 0
    grown: int = 0
    added: int = 0
    direct: int = 0           # 実際に DI した行数（捨てた分を含む）
    direct_wasted: int = 0    # 予想は外れ・本番は当たり → DI を捨てた
    direct_fallback: int = 0  # 予想は当たり・本番は外れ → 1 セルだけ DI
    time_retrieve: float = 0.0
    time_direct: float = 0.0
    time_gradient: float = 0.0
    time_grow_add: float = 0.0
    time_total: float = 0.0
    extra: dict = field(default_factory=dict)


class IsatChemistry:
    """ISAT で包んだ化学ソルバ（不均一・均一共通）。

    Parameters
    ----------
    isat:
        `ISAT`（``scale_factor`` は scalingErrors）。
    scaling_factors:
        φ = y·sF の sF（= 1/scalingFactors の値）。
    direct, rhs:
        モジュール先頭の説明を参照。
    number_substeps:
        ``numberSubSteps``。
    mapping_convention:
        ``"consistent"``（既定）か ``"upstream"``。`pyisat.mapping` 参照。
    mode:
        ``"replay"``（既定、DI をバッチ化）か ``"sequential"``（上流どおり 1 セルずつ）。
    chunk_size:
        replay の 1 回の先読み幅（None で全セル）。表が空に近いうちの無駄な DI を抑えたいときに小さくする。
    speculative_gradients:
        replay で、外れると予想した全セルの写像勾配も先にまとめて計算する（GPU 向け。grow に回ったセルの分は捨てる）。
    """

    def __init__(self, isat: ISAT, scaling_factors, direct: Callable, rhs: Callable | None = None, *,
                 number_substeps: int = 1, mapping_convention: str = "consistent", mode: str = "replay",
                 chunk_size: int | None = None, speculative_gradients: bool = False):
        if mode not in ("replay", "sequential"):
            raise ValueError(f"mode は replay / sequential: {mode}")
        if mapping_convention not in ("consistent", "upstream"):
            raise ValueError(f"mapping_convention は consistent / upstream: {mapping_convention}")
        self.isat = isat
        self.sF = np.asarray(scaling_factors, dtype=np.float64).copy()
        if self.sF.shape != (isat.n,):
            raise ValueError(f"scaling_factors の長さ {self.sF.shape} != n={isat.n}")
        self.direct = direct
        self.rhs = rhs
        self.number_substeps = int(number_substeps)
        self.mapping_convention = mapping_convention
        self.mode = mode
        self.chunk_size = chunk_size
        self.speculative_gradients = speculative_gradients
        self.last_stats = IsatStepStats()
        self.totals = IsatStepStats()

    @classmethod
    def from_options(cls, opts: IsatPhaseOptions, scaling_factors, scaling_errors, direct: Callable,
                     rhs: Callable | None = None, *, clock=None, seed: int | None = 0, **kwargs) -> IsatChemistry:
        """`readOptions_ISAT_*.H` と同じ設定で ISAT を作る（``opts`` は `read_isat_options` の 1 ブロック）。"""
        se = np.asarray(scaling_errors, dtype=np.float64)
        isat = ISAT(se, opts.tolerance, se.shape[0], clock=clock, seed=seed).configure(opts)
        return cls(isat, scaling_factors, direct, rhs, number_substeps=opts.numberSubSteps, **kwargs)

    # --- 呼び出しの薄い包み ---
    def _call_direct(self, dt: float, y: torch.Tensor, params: Any, idx: torch.Tensor) -> torch.Tensor:
        sub = _take(params, idx)
        return self.direct(dt, y) if params is None else self.direct(dt, y, sub)

    def _rows_rhs(self, params: Any, cells: torch.Tensor) -> Callable:
        def f(y_rows: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
            idx = cells[cell]
            return self.rhs(y_rows) if params is None else self.rhs(y_rows, _take(params, idx))
        return f

    def _rows_direct(self, dt: float, params: Any, cells: torch.Tensor) -> Callable:
        def g(y_rows: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
            return self._call_direct(dt, y_rows, params, cells[cell])
        return g

    def _gradients(self, dt: float, phi0: np.ndarray, phiF: np.ndarray, cells: torch.Tensor, params: Any,
                   like: torch.Tensor) -> np.ndarray:
        """セル cells（バッチ内番号）の写像勾配 A (k,n,n) を numpy で返す。"""
        sF = torch.as_tensor(self.sF, dtype=like.dtype, device=like.device)
        p0 = torch.as_tensor(phi0, dtype=like.dtype, device=like.device).reshape(-1, self.isat.n)
        pF = torch.as_tensor(phiF, dtype=like.dtype, device=like.device).reshape(-1, self.isat.n)
        local = torch.arange(p0.shape[0], device=like.device)
        with torch.no_grad():
            if self.rhs is not None:
                A = mapping_gradient(self._rows_rhs(params, cells), p0, pF, sF, dt, self.number_substeps, local,
                                     self.mapping_convention)
            else:
                A = flow_map_gradient(self._rows_direct(dt, params, cells), p0 / sF, sF, local)
        return A.detach().cpu().numpy().astype(np.float64)

    # --- 本体 ---
    def integrate_batch(self, dt: float, y0: torch.Tensor, params: Any = None) -> torch.Tensor:
        """B セルを [0, dt] 進める。y0 (B,n) はスケール前の組成ベクトル。戻り値も同形（同じ device/dtype）。"""
        t_start = time.perf_counter()
        y0 = torch.as_tensor(y0)
        if y0.dim() != 2 or y0.shape[1] != self.isat.n:
            raise ValueError(f"y0 は (B,{self.isat.n}): {tuple(y0.shape)}")
        B, n = y0.shape
        st = IsatStepStats(cells=B)
        sF = self.sF
        phi = y0.detach().cpu().numpy().astype(np.float64) * sF
        out = np.empty((B, n))
        isat = self.isat
        device = y0.device
        chunk = int(self.chunk_size) if (self.mode == "replay" and self.chunk_size) else max(B, 1)

        for c0 in range(0, B, chunk):
            c1 = min(B, c0 + chunk)
            cache: dict[int, np.ndarray] = {}
            grad_cache: dict[int, np.ndarray] = {}
            if self.mode == "replay":
                t0 = time.perf_counter()
                miss = [i for i in range(c0, c1) if not isat.retrieve(phi[i], peek=True)[0]]
                st.time_retrieve += time.perf_counter() - t0
                if miss:
                    t0 = time.perf_counter()
                    idx = torch.as_tensor(miss, device=device)
                    with torch.no_grad():
                        y1 = self._call_direct(dt, y0[idx], params, idx)
                    y1 = y1.detach().cpu().numpy().astype(np.float64)
                    st.direct += len(miss)
                    st.time_direct += time.perf_counter() - t0
                    for k, i in enumerate(miss):
                        cache[i] = y1[k]
                    if self.speculative_gradients:
                        t0 = time.perf_counter()
                        rphi = np.maximum(y1, 0.0) * sF
                        A = self._gradients(dt, phi[miss], rphi, idx, params, y0)
                        for k, i in enumerate(miss):
                            grad_cache[i] = A[k]
                        st.time_gradient += time.perf_counter() - t0

            for i in range(c0, c1):
                t0 = time.perf_counter()
                found, leaf = isat.retrieve(phi[i])
                if found:
                    rphi = isat.interpol(phi[i], leaf)
                    out[i] = np.maximum(rphi, 0.0) / sF
                    st.retrieved += 1
                    st.time_retrieve += time.perf_counter() - t0
                    if i in cache:
                        st.direct_wasted += 1
                else:
                    st.time_retrieve += time.perf_counter() - t0
                    y1i = cache.get(i)
                    if y1i is None:
                        t0 = time.perf_counter()
                        idx = torch.as_tensor([i], device=device)
                        with torch.no_grad():
                            y1i = self._call_direct(dt, y0[idx], params, idx)
                        y1i = y1i.detach().cpu().numpy().astype(np.float64)[0]
                        st.direct += 1
                        if self.mode == "replay":
                            st.direct_fallback += 1
                        st.time_direct += time.perf_counter() - t0
                    rphi = np.maximum(y1i, 0.0) * sF
                    t0 = time.perf_counter()
                    grown = isat.grow(phi[i], rphi, leaf)
                    st.time_grow_add += time.perf_counter() - t0
                    if grown:
                        st.grown += 1
                    else:
                        A = grad_cache.get(i)
                        if A is None:
                            t0 = time.perf_counter()
                            A = self._gradients(dt, phi[i], rphi, torch.as_tensor([i], device=device),
                                                params, y0)[0]
                            st.time_gradient += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        isat.add(phi[i], rphi, A, leaf)
                        st.added += 1
                        st.time_grow_add += time.perf_counter() - t0
                    out[i] = y1i
                t0 = time.perf_counter()
                isat.clean_and_balance()
                st.time_grow_add += time.perf_counter() - t0

        st.time_total = time.perf_counter() - t_start
        self.last_stats = st
        tot = self.totals
        for name in ("cells", "retrieved", "grown", "added", "direct", "direct_wasted", "direct_fallback",
                     "time_retrieve", "time_direct", "time_gradient", "time_grow_add", "time_total"):
            setattr(tot, name, getattr(tot, name) + getattr(st, name))
        return torch.from_numpy(out).to(dtype=y0.dtype, device=device)
