"""気相を固定した触媒表面の被覆率の計算とサイト制約。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import torch


@dataclass
class _GroupState:
    reactor: object
    cells: torch.Tensor
    Y: torch.Tensor
    mass: torch.Tensor
    Gamma: torch.Tensor
    z: torch.Tensor
    T: torch.Tensor
    prm: torch.Tensor  # 定圧なら p、定容なら体積（反応器の右辺の第 3 引数）
    area: torch.Tensor
    radau_graph: bool = False

    def select(self, rows: torch.Tensor) -> _GroupState:
        return _GroupState(self.reactor, self.cells[rows], self.Y[rows], self.mass[rows], self.Gamma[rows],
                           self.z[rows], self.T[rows], self.prm[rows], self.area[rows], self.radau_graph)


def _z_slice(reactor) -> slice:
    start = reactor.ng + 1 + reactor.np_
    return slice(start, start + reactor.ns)


def coverage_rate(st: _GroupState, z: torch.Tensor) -> torch.Tensor:
    r = st.reactor
    y = r.pack(st.Y, st.mass, st.Gamma, z, st.T)
    return r.rhs(torch.zeros_like(st.T), y, st.prm, st.area)[:, _z_slice(r)]


def _coverage_rhs(st, reuse_rates):
    r = st.reactor
    if reuse_rates:
        return r.coverage_rhs(st.Y, st.mass, st.Gamma, st.T, st.prm)

    def rhs(t, zz):
        y = r.pack(st.Y, st.mass, st.Gamma, zz, st.T)
        return r.rhs(t, y, st.prm, st.area)[:, _z_slice(r)]

    return rhs


def _site_constraints(surface, z, J, rhs):
    """各相で最大の被覆率の行を Σdθ = 0 で置き換える。J と右辺は作業用で上書きする。"""
    # θ は占有サイトの分率（濃度は Γθ/σ）。σ は既に dz/dt に掛かっている。
    b = torch.arange(z.shape[0], device=z.device)
    scale = J.abs().amax(dim=(1, 2)).clamp_min(1.0)[:, None]
    for phase in range(surface.n_phases):
        mask = surface.site_phase == phase
        row = z.masked_fill(~mask, -1.0).argmax(dim=1)
        J[b, row] = mask * scale
        rhs[b, row] = 0.0


def _project_sites(surface, z):
    """負の試行値を切り、相ごとに合計を 1 にする。"""
    z = z.clamp_min(0.0)
    if surface.n_phases == 1:
        return z / z.sum(dim=1, keepdim=True)
    phase = surface.site_phase
    sums = torch.stack([(z * (phase == i)).sum(dim=1) for i in range(surface.n_phases)], dim=1)
    return z / sums[:, phase]


def _site_upper_bounds(st):
    """気相を固定する区間の開始時に限り、供給源のない保存元素を含む被覆率の上限を 0 にする。"""
    r = st.reactor
    if getattr(r, "_carriers", None) is None:
        return torch.ones_like(st.z)
    y0 = r.pack(st.Y, st.mass, st.Gamma, st.z, st.T)
    return r._bound_by_elements(y0, torch.ones_like(y0))[:, _z_slice(r)]


def _trace_rows(st, trace):
    """微量の元素だけで別の定常解に飛び得る行は、初期値から時間積分して枝を選ぶ。"""
    r = st.reactor
    if trace <= 0 or getattr(r, "_carriers", None) is None:
        return torch.zeros(len(st.z), dtype=torch.bool, device=st.z.device)
    y0 = r.pack(st.Y, st.mass, st.Gamma, st.z, st.T)
    present = (y0 != 0).to(y0.dtype) @ r._carriers
    resolved = (y0.abs() > trace).to(y0.dtype) @ r._carriers
    return ((present > 0) & (resolved == 0)).any(dim=1)


def _newton_coverages(st, tol, reuse_rates, stats=None, max_iter=20, trace: float = 0.0,
                      *, _coverage_rhs, batched_jacobian):
    """減衰付き Newton 法。収束した行を確定し、特異・非有限・未収束の行番号を返す。

    trace は積分への切り替えにのみ用いる。微量でも存在する元素の被覆率は拘束しない。
    """
    surface = st.reactor.mech.surface
    z = _project_sites(surface, st.z)
    absent = _site_upper_bounds(st) == 0
    batch = z.shape[0]
    rows = torch.arange(batch, device=z.device)
    failed = torch.ones(batch, dtype=torch.bool, device=z.device)
    rhs = _coverage_rhs(st, reuse_rates)
    t = torch.zeros_like(st.T)
    x = z
    for step in range(max_iter + 1):
        f = rhs(t, x)
        residual = f.abs().amax(dim=1)
        done = residual < tol
        if step == 0 and stats is not None:
            stats["coverage_initial"] = stats.get("coverage_initial", 0) + int(done.sum())
        if step:
            z[rows] = x
        failed[rows] = ~done
        if step == max_iter:
            break
        # 収束後のセルはヤコビアンも線形解も不要。気相のパラメータも同じ行に絞る。
        active = torch.nonzero(~done & torch.isfinite(residual)).flatten()
        if not active.numel():
            break
        if active.numel() < rows.numel():
            rows = rows[active]
            x, f, t, absent = x[active], f[active], t[active], absent[active]
            rhs = _coverage_rhs(st.select(rows), reuse_rates)
        J = batched_jacobian(rhs, t, x)
        b = -f
        _site_constraints(surface, x, J, b)
        delta, info = torch.linalg.solve_ex(J, b)
        # 1 回で 1 種の分率を 0.2 より大きく動かさない。解の近くでは全ステップ。
        damping = 0.2 / delta.abs().amax(dim=1, keepdim=True).clamp_min(0.2)
        trial = _project_sites(surface, (x + damping * delta).masked_fill(absent, 0.0))
        x = trial.masked_fill((info != 0)[:, None], float("nan"))
    fallback = torch.nonzero(failed | _trace_rows(st, trace)).flatten()
    if stats is not None:
        stats["coverage_cells"] = stats.get("coverage_cells", 0) + batch
        stats["coverage_radau"] = stats.get("coverage_radau", 0) + fallback.numel()
        stats["coverage_steps"] = max(stats.get("coverage_steps", 0), step)
    return z, fallback


def _prepare_graph_state(st):
    """被覆率依存の CHEMKIN 機構では、記録中に bool(mask.any()) で同期しないようにする。"""
    surface = st.reactor.mech.surface
    kin = getattr(surface, "kinetics", None)
    if kin is None or kin.kind == "ubiqep" or not bool(kin.coverage_dependent.any()):
        return st
    # 他の群や次の反復にマスクを持ち越さず、元の機構には書き込まない。
    reactor = copy.copy(st.reactor)
    reactor.mech = copy.copy(reactor.mech)
    reactor.mech.surface = copy.copy(surface)
    reactor.mech.surface._fixed_rate_masks = surface._rate_masks()
    return replace(st, reactor=reactor)


def _capture_radau_stages(rhs, t, z):
    """気相を固定した区間内だけ選点の右辺を再生する。微分と収束判定は通常の経路に残す。"""
    # 3 段をまとめて B を 3B にすると行列積の丸めが変わり得る。同じ B のまま 3 回呼ぶ。
    main = torch.cuda.current_stream(z.device)
    stream = torch.cuda.Stream(device=z.device)
    x = z.contiguous().clone()
    clock = t.clone()
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        for _ in range(3):
            rhs(clock, x)
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        try:
            result = rhs(clock, x)
        finally:
            graph.capture_end()
    main.wait_stream(stream)
    result.record_stream(main)

    def stages(times, states):
        # 再生のたびに同じ出力領域を上書きする。次の段の前に取り出す。
        values = []
        for ti, zi in zip(times.chunk(3), states.chunk(3)):
            clock.copy_(ti)
            x.copy_(zi)
            graph.replay()
            values.append(result.clone())
        return torch.cat(values)

    return stages


def _integrate_coverages(st, tol, rtol, atol, first_chunk, max_time, method, max_steps, reuse_rates,
                         *, _coverage_rhs, solve_batch, stats=None):
    z = st.z.clone()
    ns = z.shape[1]
    lo = torch.zeros(ns, dtype=z.dtype, device=z.device)
    hi = _site_upper_bounds(st)
    graph = (st.radau_graph and method == "radau" and reuse_rates and z.is_cuda
             and not any(x.requires_grad for x in (z, st.Y, st.mass, st.Gamma, st.T, st.prm)))
    rhs = _coverage_rhs(_prepare_graph_state(st) if graph else st, reuse_rates)
    t0 = torch.zeros_like(st.T)
    res = float(rhs(t0, z).abs().max())
    chunk, elapsed = first_chunk, 0.0
    stages = None
    if graph and res >= tol:
        stages = _capture_radau_stages(rhs, t0, z)
    while res >= tol and elapsed < max_time:
        try:
            z = solve_batch(rhs, z, 0.0, chunk, rtol=rtol, atol=atol, y_min=lo, y_max=hi, method=method,
                            max_iterations=max_steps, rhs_tiled=stages)
        except RuntimeError as exc:  # 収まらなければ今の値で返す（外側の反復で気相が変われば落ち着く）
            if stats is not None:
                stats.setdefault("integration_error", str(exc))
            break
        elapsed += chunk
        chunk *= 10.0
        res = float(rhs(t0, z).abs().max())
    return z, res
