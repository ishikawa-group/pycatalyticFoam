"""定常解：流れを止めたまま、化学種（と温度）の輸送と反応を連立させて定常状態を直接求める。

定常の化学種と被覆率の式、および従来の温度式は次のとおり。

- 気相の化学種 i（全セル）：∇·(φ Y_i) − ∇·(ρ D_i ∇Y_i) + ∇·(J_c Y_i) = ρ f_i
- 温度（エネルギー式が on のとき）：c_p ∇·(φ T) − ∇·(λ ∇T) + (拡散の運ぶエンタルピー) = ρ c_p f_T
- 触媒の被覆率 k（壁のセル）：dθ_k/dt = 0

f は反応の速さ dY/dt、dT/dt：壁のセルはバッチ反応器（表面反応＋気相反応）、それ以外のセルは気相反応の
反応器の右辺そのもの（非定常の化学の段階が積分する式）。分割の誤差が無いので、答えは時間刻みに依らない。ただし、非定常の Δt → 0 と比較するには空間離散化もそろえる必要がある。
既定の定常 BA で整合拡散と拡散熱輸送が有効なら、温度式には全エンタルピーの保存形を使う。
非定常では従来の温度式を使う。

解き方（疑似時間の陰解法）：反復ごとに

1. 被覆率を、気相の組成と温度を止めたまま dθ/dt = 0 にする（壁のセルごとの小さな式。既定は前の被覆率からの
   Newton 法で、最初の反復と、Newton 法で解けないか大きく動いたセルは時間積分する。``solve_steady`` を参照）。
2. 反応の速さ f と、その x = (Y, T) についての微分 J を求める。壁のセルは被覆率の応答込み：
   J = ∂f/∂x − ∂f/∂θ (∂f_θ/∂θ)^{-1} ∂f_θ/∂x（各サイト相の Σθ = 1 の行で ∂f_θ/∂θ の特異性を外す）。
   陰に入れる対角 D̂ ≤ 0：化学種は J_ii と、消費される種の f_i/Y_i（Patankar 型。Y が負にならない）のうち
   負で大きい方（正なら 0。H(s) で覆われた面の H2 のように次数が負だと J_ii は正）、温度は min(J_TT, 0)。
3. 輸送の段階：疑似時間 Δτ の化学種の式と温度の式を 1 回ずつ解く（化学種ごとに別々）。反応は
   f + D̂ (x − x_k) で入れる。解と x_k の差を δ* とする。
4. 反応の段階（触媒の無いセル）：3 で陽に残った反応の結びつき（J の非対角：化学種どうし、化学種と温度）の
   残差 r = ρV J_off δ* を、セルごとの B = diag(輸送の行列の対角) − ρV J_off で解いて δ* に足す
   （輸送 → セルごとの連立、の 2 段の前処理。ラジカルや発熱の速い結びつきを陰に解く）。連立させるのは、
   どこかのセルで質量分率が block_min 以上の化学種と温度。壁のセルは温度の行と列だけ（化学種どうしの被覆率の
   応答込みの結びつきを隣を止めたセルごとに解くと、拡散による O2 の供給と表面の消費の釣り合いを崩して収束が遅れる。
   温度は連立させないと、発熱を陽に・消費を陰に入れることになり温度が行き過ぎる）。
   負になった化学種（−1e-12 より下）は、その式では反応の速さを 0 より下へ線形に延ばし（0 へ戻す）、この段の
   結びつきには 0 より上の変化だけを渡す（速さは濃度を 0 で切って計算するので、0 より下では平ら）。
5. Δτ は残差が減る割合で大きくしていく（SER）。4 で連立させる J の正の固有値（反応だけなら増えていく向き）と
   J_TT > 0（発熱の自己加速）があるセルでは、局所的に Δτ λ ≤ 1/2 に抑え、1 反復の発熱 Δτ|f_T| も max_dT
   までに抑える（局所時間刻み）。

どの段も、x_k が定常解なら δ = 0 になる（3 の初期残差が定常残差そのもの）。答えは D̂・4 の有無・Δτ に依らず、
収束の速さだけが変わる。

既定の "balanced" は主対流に化学種別の van Albada を使い、補正流束の総和を面ごとに 0 にする。
"balanced" と "deferred" では重みを毎回更新し、疑似時間項や増分の補正を加える前の定常残差で収束を判定する。

"freeze" では制限関数の切り替わりで残差が下がらなくなると重みを固定する。固定したまま収束したら
今の解で重みを作り直してもう 1 回解く。線形ソルバの初期残差の分子では疑似時間項が消え、正規化には残る。

範囲：流れ（U・p・φ）は固定（ρ は組成と温度で更新する。流れへの戻しは ``run_steady`` の連成）。気相反応と
エネルギー式に対応。includeDpDt は未対応（非定常と同じ）。ISAT は使わない（時間積分をしないため）。
発熱で着火する系では、着火した解と着火しない解の両方があり得る。この解法は初期状態から疑似時間で進んで
着いた解を返す（どちらの解かは最高温度などで確かめる。非定常計算と一致するかは検証による）。
"""

from __future__ import annotations

import math
import time as _time
import warnings
from dataclasses import dataclass, field

import torch

from pyopensmoke.ode import batched_jacobian, solve_batch

from . import _overrides, _speed, coverage, defaults
from ._gas_jacobian import GasJacobian
from .convergence import Stage
from .coverage import _coverage_rhs, _GroupState, _site_constraints, _z_slice
from .transient import StepLog

# 既存の検証スクリプトが steady から参照する名前。
coverage_rate = coverage.coverage_rate
_project_sites = coverage._project_sites


@dataclass
class SteadyLog:
    iteration: int
    pseudo_dt: float
    residual: float  # 化学種の式の定常残差（OpenFOAM の正規化した初期残差の最大）
    surface_residual: float  # max |dθ/dt| [1/s]（被覆率を緩和した後）
    wall_time: float
    monitors: dict = field(default_factory=dict)  # T_residual、T_max、局所 Δτ を抑えたセル数など


def _group_state(solver, g) -> _GroupState:
    topo = g.topology
    cells = topo.cells
    reactor = solver._group_reactor(g)
    Y = solver._Y_matrix()[cells].clamp(min=0.0)  # 反復中の小さな負の値は反応器に渡さない
    Gamma = g.mechanism.surface.site_density.to(Y)[None].expand(Y.shape[0], -1).clone()
    prm = solver.p.internal[cells] if reactor.constant_pressure else topo.volume
    return _GroupState(reactor, cells, Y, topo.volume * solver.rho.cells[cells], Gamma,
                       solver._theta_on_faces(topo.first_face)[:, g.site_index], solver.T.internal[cells], prm,
                       topo.area, _speed.enabled(solver, "radau_graph"))


def _newton_coverages(st, tol, reuse_rates, stats=None, max_iter=20, trace: float = 0.0):
    # 計測用に差し替えられる関数は呼び出し時に渡す。
    return coverage._newton_coverages(st, tol, reuse_rates, stats, max_iter, trace,
                                      _coverage_rhs=_coverage_rhs, batched_jacobian=batched_jacobian)


def relax_coverages(st: _GroupState, tol: float, rtol: float, atol: float, first_chunk: float = 1e-4,
                    max_time: float = 1e4, method: str = "radau",
                    max_steps: int = 2000, *, reuse_rates: bool = True, stats=None,
                    newton_max_change: float | None = 0.02) -> tuple[torch.Tensor, float]:
    """気相を止めて max|dθ/dt| < tol [1/s] まで緩和する。newton は失敗したセルだけ Radau に戻す。

    newton_max_change：Newton 法の解が初期値からこれより大きく動いたセル（max|Δθ|）も Radau に戻す。
    複数の定常解がある系で、安定な解が消える点の近くや初期値から遠い所で、Newton 法は不安定な解に
    収束し得る（CO/O2 の Rh で確認）。None で戻さない。
    気相と被覆率の両方に無い保存元素の表面種だけを 0 に保つ。微量（atol 以下）の供給だけがある場合、
    Newton 法で別の解に飛ぶのを避けるため元の被覆率から積分する。
    """
    if method == "newton":
        z, rows = _newton_coverages(st, tol, reuse_rates, stats, trace=atol)
        if newton_max_change is not None:
            jump = (z - st.z).abs().amax(dim=1)
            far = torch.nonzero(~(jump <= newton_max_change)).flatten()  # NaN も戻す
            merged = torch.unique(torch.cat([rows, far]))
            if stats is not None:
                stats["coverage_radau"] = stats.get("coverage_radau", 0) + merged.numel() - rows.numel()
            rows = merged
        if rows.numel():
            # Newton の試行値から積分すると別の定常解に移る恐れがある。元の初期値を使う。
            sub = st.select(rows)
            zr, _ = _integrate_coverages(sub, tol, rtol, atol, first_chunk, max_time, "radau", max_steps,
                                         reuse_rates, stats)
            # Radau の値は相ごとの合計を 1 に直さない（Radau だけで解くときと同じ）。合計のずれは 1e-11 程度でも、
            # 速い吸脱着のある面（例題の H2/Rh、573 K）では割り直すだけで max|dθ/dt| が 2e-8 から 1e-4 に跳ね、
            # 外側の反復が収束と判定できなくなっていた。
            z[rows] = zr
        res = _coverage_rhs(st, reuse_rates)(torch.zeros_like(st.T), z).abs().max()
        return z, float(res.nan_to_num(nan=float("inf")))

    return _integrate_coverages(st, tol, rtol, atol, first_chunk, max_time, method, max_steps, reuse_rates, stats)


def _integrate_coverages(st, tol, rtol, atol, first_chunk, max_time, method, max_steps, reuse_rates, stats):
    return coverage._integrate_coverages(st, tol, rtol, atol, first_chunk, max_time, method, max_steps,
                                         reuse_rates, _coverage_rhs=_coverage_rhs, solve_batch=solve_batch, stats=stats)


def wall_linearization(st: _GroupState, z: torch.Tensor, energy: bool = False, *,
                       phase_constraints: bool = False,
                       jacobian: GasJacobian | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """壁のセルの反応の速さ f (B, n) と、x = (Y, T)（energy=False なら Y だけ）についての微分 J (B, n, n)。

    被覆率 z は準定常（気相の x が変わると被覆率も応じる）として、その応答を含める（モジュールの説明の 2）。
    """
    r = st.reactor
    ng, zs = r.ng, _z_slice(r)
    xi = list(range(ng)) + ([r.n_equations - 1] if energy else [])
    xi_t = torch.tensor(xi, device=z.device)
    y = r.pack(st.Y, st.mass, st.Gamma, z, st.T)
    t = torch.zeros_like(st.T)
    f = r.rhs(t, y, st.prm, st.area)
    if jacobian is not None and r.homogeneous_reactions:
        J = jacobian(r, t, y, st.prm, st.area)
    else:
        J = batched_jacobian(lambda tt, yy: r.rhs(tt, yy, st.prm, st.area), t, y)
    J_xx = J[:, xi_t][:, :, xi_t]
    J_xz = J[:, xi_t, zs]
    J_zx = J[:, zs][:, :, xi_t].clone()
    J_zz = J[:, zs, zs].clone()
    if phase_constraints:
        _site_constraints(r.mech.surface, z, J_zz, J_zx)
    else:
        # 従来の時間積分経路での線形化は維持する（単一相・全 σ=1 なら上と同じ）。
        row = torch.argmax(z, dim=1)
        b = torch.arange(z.shape[0], device=z.device)
        scale = J_zz.abs().amax(dim=(1, 2)).clamp(min=1.0)
        J_zz[b, row] = r.mech.surface.occupancies.to(J)[None] * scale[:, None]
        J_zx[b, row] = 0.0
    dz_dx = -torch.linalg.solve(J_zz, J_zx)
    return f[:, xi_t], J_xx + J_xz @ dz_dx


def linearized_source(st: _GroupState, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """被覆率 z（準定常）での dY/dt (B, NG) と、その Y についての微分の対角 (B, NG)（被覆率の応答込み）。"""
    f, J = wall_linearization(st, z, energy=False)
    return f, torch.diagonal(J, dim1=1, dim2=2)


def gas_linearization(solver, cells: torch.Tensor, energy: bool, *,
                      jacobian: GasJacobian | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """触媒の無いセルの気相反応の速さ f (B, n) と、x = (Y, T) についての微分 J (B, n, n)。"""
    r = solver._hom_reactor_obj()
    ng = solver.n_species
    Y = solver._Y_matrix()[cells].clamp(min=0.0)
    T = solver.T.internal[cells]
    prm = solver.p.internal[cells] if r.constant_pressure else solver.rho.cells[cells]
    y = torch.cat([Y, T[:, None]], dim=1)
    t = torch.zeros_like(T)
    f = r.rhs(t, y, prm)
    J = (jacobian or GasJacobian("auto"))(r, t, y, prm)
    n = ng + int(energy)
    return f[:, :n], J[:, :n, :n]


def implicit_coefficient(f: torch.Tensor, d: torch.Tensor, Y: torch.Tensor, y_floor: float = 1e-20) -> torch.Tensor:
    """陰に入れる係数 D ≤ 0：対角 d と、消費（f < 0）の f/Y のうち小さい方（モジュールの説明の 2）。"""
    patankar = torch.where((f < 0) & (Y > y_floor), f / Y.clamp(min=y_floor), torch.zeros_like(f))
    return torch.minimum(torch.minimum(d, patankar), torch.zeros_like(d))


def _clamp_composition(solver) -> None:
    """負の質量分率を 0 にして、不活性種を 1 − Σ に合わせる（非定常の化学種の式の後と同じ）。"""
    total = torch.zeros_like(solver.Y[0].internal)
    for i, y in enumerate(solver.Y):
        if i == solver.inert_index:
            continue
        y.internal = y.internal.clamp(min=0.0)
        y.correct_boundary_conditions()
        total = total + y.internal
    yin = solver.Y[solver.inert_index]
    yin.internal = (1.0 - total).clamp(min=0.0)
    yin.correct_boundary_conditions()


@dataclass
class _Linearization:
    cells: torch.Tensor  # 反応するセル（重複なし）(R,)
    f: torch.Tensor  # (R, n)
    J: torch.Tensor  # (R, n, n)
    surface_residual: float
    coverages: list  # 触媒の組ごとの (g, z)
    stats: dict = field(default_factory=dict)


def _linearize(solver, groups, gas_cells, energy: bool, surface_tol: float, coverage_method: str,
               reuse_rates: bool = True, phase_constraints: bool | None = None,
               newton_max_change: float | None = 0.02, gas_jacobian=None, wall_jacobians=None) -> _Linearization:
    ode = solver.settings.ode_heterogeneous
    parts = []
    covs = []
    stats = {}
    r_surf = 0.0
    for i, g in enumerate(groups):
        st = _group_state(solver, g)
        z, rs = relax_coverages(st, surface_tol, ode.rel_tolerance, ode.abs_tolerance, method=coverage_method,
                                reuse_rates=reuse_rates, stats=stats, newton_max_change=newton_max_change)
        if not math.isfinite(rs):
            stats["nonfinite_surface"] = True
        r_surf = max(r_surf, rs)
        if phase_constraints is None:
            phase_constraints = coverage_method == "newton"
        wall_jac = wall_jacobians[i] if wall_jacobians is not None else None
        f, J = wall_linearization(st, z, energy, phase_constraints=phase_constraints, jacobian=wall_jac)
        parts.append((st.cells, f, J))
        covs.append((g, z))
    if gas_cells is not None and gas_cells.numel():
        f, J = gas_linearization(solver, gas_cells, energy, jacobian=gas_jacobian)
        parts.append((gas_cells, f, J))
    allc = torch.cat([c for c, _, _ in parts])
    cells, inv = torch.unique(allc, return_inverse=True)  # 2 つの触媒の組に接するセルは速さを足す
    n = parts[0][1].shape[1]
    f = torch.zeros(cells.numel(), n, dtype=parts[0][1].dtype, device=allc.device)
    J = torch.zeros(cells.numel(), n, n, dtype=f.dtype, device=f.device)
    f.index_add_(0, inv, torch.cat([p[1] for p in parts]))
    J.index_add_(0, inv, torch.cat([p[2] for p in parts]))
    return _Linearization(cells, f, J, r_surf, covs, stats)


def _reduced_jacobian(J, Dhat, ng: int, inert: int, active: list, energy: bool):
    """反応の段階で連立させる変数（多く存在する化学種と温度）についての Ĵ (R, k, k)。

    不活性種は 1 − Σ なので変数から外し、その列を他の化学種の列から引く。対角は輸送の段階で陰に入れた D̂。
    微量種（質量分率が block_min 未満）は外す：壁のセルの被覆率の応答込みの微分は、吸着と脱離がつり合った
    微量種では大きな数の差になって桁が残らず、連立させると反復が発散する（対角だけの扱いなら問題ない）。
    """
    cols = torch.tensor(active + ([ng] if energy else []), device=J.device, dtype=torch.long)
    ns = len(active)
    Jr = J[:, cols][:, :, cols].clone()
    Jr[:, :, :ns] -= J[:, cols, inert][:, :, None]
    diag = Dhat[:, cols].clone()
    if energy:  # 温度の対角は J_TT そのもの（正の自己加速も連立の中で、反応物の減りと一緒に陰に解く）
        diag[:, -1] = torch.diagonal(J, dim1=1, dim2=2)[:, ng]
    Jr.diagonal(dim1=1, dim2=2).copy_(diag)
    return cols, Jr


def _gas_below_cutoff(J, cutoff):
    """正の重み v で対角相似変換した行列の Gershgorin 円板がすべて閾値より左にあるか。"""
    diag = J.diagonal(dim1=1, dim2=2)
    off = J.abs()
    off.diagonal(dim1=1, dim2=2).zero_()
    # 最後の変数は温度 [K]。質量分率 1 あたり約 1 万 K の 2 のべき乗で始め、行和で重みを調整する。
    # 初期値の 1% を残し、非対角項の寄与が閾値までの差の半分に収まるよう 2 回調整。
    # 重みは探索用。最後に全行で J_ii + Σ_{j≠i} |J_ij| v_j / v_i < cutoff を確認する。
    unit = torch.ones_like(diag)
    unit[:, -1] = 8192.
    gap = cutoff[:, None] - diag
    safe_gap = torch.where(gap > 0, gap, 1.)
    weights = unit
    for _ in range(2):
        weights = 0.01 * unit + 2. * (off * weights[:, None, :]).sum(2) / safe_gap
    radius = (off * weights[:, None, :]).sum(2) / weights
    # 閾値の 10% と、スケーリング前の丸めを見込む。非有限値・極端な重みは除外しない。
    norm = (off.sum(2) + diag.abs()).amax(1)
    guard = 256 * torch.finfo(J.dtype).eps * J.size(1) * norm
    return ((cutoff > 0) & torch.isfinite(cutoff) & (weights.amax(1) <= 1.e8)
            & ((diag + radius) < (0.9 * cutoff - guard)[:, None]).all(1))


def _growth_bound(J, gas, cutoff, *, screen_gas=False):
    """Δτ をさらに制限し得るセルだけ最大実部を求める。cutoff > 0 は既存の刻み制限。

    壁では化学種の対角 d_i ≤ 0、温度との結合 a,b、温度の対角 c の矢じり行列。
    固有値 λ の実部 x > cutoff なら λ = c + Σ a_i b_i / (λ − d_i) より
    x ≤ c + Σ max(a_i b_i, 0) / (cutoff − d_i)。複素根でも成立する。
    上限が cutoff 以下なら刻みは変わらない。気相は screen_gas のときだけ別の上限を調べる。
    """
    diag = J.diagonal(dim1=1, dim2=2)
    prod = J[:, :-1, -1] * J[:, -1, :-1]
    bound = diag[:, -1] + (prod.clamp_min(0) / (cutoff[:, None] - diag[:, :-1])).sum(1)
    # 非有限・閾値近傍・対角の符号条件を満たさない行も従来どおり解く。
    margin = 64 * torch.finfo(J.dtype).eps * (cutoff + diag[:, -1].abs() + bound.abs())
    skip = (~gas & (diag[:, :-1] <= 0).all(1) & (cutoff > 0) & torch.isfinite(bound)
            & (bound < cutoff - margin))
    # 固有値計算のバッチサイズを変えると、残した行列でも丸めが動き得る。
    # 壁を含む全セルで上限が証明できたときだけ一括で省き、他は従来と同じ行を解く。
    if (screen_gas and J.dtype == torch.float64 and J.size(1) <= 16
            and bool((skip | (gas & _gas_below_cutoff(J, cutoff))).all())):
        return torch.zeros_like(cutoff)
    rows = torch.nonzero(~skip).flatten()
    result = torch.zeros_like(cutoff)
    if rows.numel():
        result[rows] = torch.linalg.eigvals(J[rows]).real.amax(dim=1).clamp_min(0)
    return result


def _block_correction(solver, cols, Jr, Dr, dstar, rc, rho, energy: bool, active: list) -> torch.Tensor:
    """反応の段階の補正 (R, n)（モジュールの説明の 4）。温度の行は c_p で割った形（輸送の行列は c_p 倍）。

    Jr − diag(Dr) が輸送の段階で陽に残した部分（化学種の対角は D̂ と同じなので 0、温度の対角は J_TT の正の部分）。
    """
    ns = len(active)
    off = Jr.clone()
    off.diagonal(dim1=1, dim2=2).sub_(Dr)
    xr = dstar[:, cols]
    rhoV = rho * solver.mesh.V[rc]
    r = rhoV[:, None] * (off @ xr[:, :, None]).squeeze(-1)
    diag = torch.stack([solver._species_diag[i][rc] for i in active]
                       + ([solver._energy_diag[rc] / solver.cp.cells[rc]] if energy else []), dim=1)
    B = -rhoV[:, None, None] * off
    B.diagonal(dim1=1, dim2=2).copy_(diag)
    corr = torch.linalg.solve(B, r)
    corr = torch.where(torch.isfinite(corr).all(dim=1, keepdim=True), corr, torch.zeros_like(corr))
    out = torch.zeros_like(dstar)
    out[:, cols] = corr
    out[:, solver.inert_index] = -corr[:, :ns].sum(dim=1)
    return out


def _isothermal_cache_fits(solver, fraction: float = 0.25) -> bool:
    """等温の物性の再利用で持ち続ける二成分拡散係数の逆数（(セル＋境界面) × 化学種数² の実数）が、
    開始時の GPU の空きメモリの fraction 以下のときだけ再利用する。

    使わない場合も毎反復作り直すだけで、答えは同じ。化学種の多い機構の大きな格子で、
    この保持のために他の計算がメモリ不足になるのを防ぐ。
    """
    m = solver.mesh
    if torch.device(m.device).type != "cuda":
        return True
    n = m.n_cells + m.n_faces - m.n_internal_faces
    need = n * solver.n_species ** 2 * torch.finfo(m.dtype).bits // 8
    free, _ = torch.cuda.mem_get_info(m.device)
    return need <= fraction * free


def _limiter_options(limiter_strategy, diffusion_damping, squared_steady_ser):
    if limiter_strategy is None:
        limiter_strategy = defaults._ACTIVE.limiter_strategy
    if limiter_strategy not in ("freeze", "deferred", "balanced"):
        raise ValueError("limiter_strategy must be 'freeze', 'deferred' or 'balanced'")
    auto = defaults._ACTIVE.transport(limiter_strategy)
    if diffusion_damping is None:
        diffusion_damping = auto.diffusion_damping
    if squared_steady_ser is None:
        squared_steady_ser = auto.squared_steady_ser
    if not 0 <= diffusion_damping < math.inf:
        raise ValueError("diffusion_damping must be finite and non-negative")
    if diffusion_damping and limiter_strategy == "freeze":
        raise ValueError("diffusion_damping requires a limiter_strategy with deferred correction")
    if squared_steady_ser and limiter_strategy == "freeze":
        raise ValueError("squared_steady_ser requires a limiter_strategy with deferred correction")
    return limiter_strategy, diffusion_damping, squared_steady_ser


def _resolve_enthalpy(solver, strategy: str, requested: bool | None) -> bool:
    """定常の輸送方式と整合拡散を決めた後で、温度式の形を選ぶ。"""
    if requested is not None and not isinstance(requested, bool):
        raise TypeError("conservative_enthalpy must be a bool or None")
    pm = solver.pm
    supported = bool(pm.energy_equation and pm.mass_diffusion_in_energy_equation
                     and solver.consistent_diffusion and strategy == "balanced")
    if requested is None:
        return defaults._ACTIVE.conservative_enthalpy and supported
    if requested and not supported:
        raise ValueError("conservative_enthalpy requires energy, mass diffusion in energy, "
                         "consistent_diffusion and balanced species transport")
    return requested


def solve_steady(solver, max_iterations: int = 500, tol: float = 1e-6, surface_tol: float = 1e-6,
                 pseudo_dt: float | None = None, growth: float = 2.0, max_pseudo_dt: float = 1e3,
                 coverage_method: str = "newton", stall_iterations: int = 5, freeze_limiter_after: int = 50,
                 max_refreshes: int = 3, max_dT: float = 50.0, coupled: bool = True, block_min: float = 1e-6,
                 callback=None,
                 write: bool = False, reuse_rates: bool = True,
                 newton_max_change: float | None = 0.02, gas_jacobian: str | None = None,
                 *, limiter_strategy: str | None = None,
                 diffusion_damping: float | None = None, squared_steady_ser: bool | None = None,
                 conservative_enthalpy: bool | None = None, _stage: Stage | None = None) -> list[SteadyLog]:
    """流れを止めて化学種・温度と被覆率の定常解を求める（モジュールの説明）。反復の記録を返す。

    conservative_enthalpy=None（既定）はエネルギー式、拡散熱輸送、整合拡散が有効で
    limiter_strategy が "balanced" のときだけ、種の対流と同じ面流量で全エンタルピーの保存式を組む。
    True は条件を満たさない場合に ValueError、False は従来の温度式。選択結果は各反復の
    monitors["conservative_enthalpy"] に記録する。
    温度を未知量とし、対流の線形化と疑似時間項にはセル比熱を用いる。整合拡散と拡散熱輸送が必要。
    pseudo_dt：最初の疑似時間刻み [s]（既定は今の Δt とクーラン数 1 の Δt の大きい方）。反復ごとに残差の比（最大 growth 倍）で大きくする。
    reuse_rates：各反復で気相を固定した被覆率の右辺を作る（既定）。被覆率依存の速度定数は毎回計算する。
    gas_jacobian：気相反応を含む反応器の微分（壁のセルを含む）。None は既定表に従う。
    "mass_action" は、全列の vmap が GPU のメモリに
    収まらないときにセルを分割し、1, 2 次の濃度積を化学種ごとの二乗の表から作る（積の順序は元と同じ）。
    "auto" は従来の一括 vmap で、OOM 後に列ごとの jvp。"cache" は OOM 後の経路を記憶。"cells" はセル、"columns" は列を分割する。
    "analytic"（既定）は気相を解析微分し、壁では表面項の自動微分を加える。
    いずれも微分は毎反復更新する。"mass_action" は H100 MIG の決定的モードで、GRI＋Pt の 23.5 万セル（2.7 倍速）ほかで "auto" とビット一致を
    確かめた。分割の幅で行列積の丸めが変わる機種があり得るので、ほかの GPU・機構では一致は保証しない。
    CUDA 倍精度の定常計算では gas_species_jvp と screen_gas_eigenvalues が既定で有効。
    gas_species_jvp は mass_action の定圧・発熱気相の組成微分だけに使う。analytic は組成列も温度列も自前で計算する。
    screen_gas_eigenvalues は screen_eigenvalues が有効なとき、analytic を含む各方式で気相セルの固有値上限に使う。
    solver._steady_speed で該当する名前に False を指定すると個別に無効にできる。
    coverage_method："newton"（既定）は前の被覆率から定常方程式を直接解き、
    未収束のセルだけ元の初期値から Radau で積分する。"radau"、"bdf" は全セルを時間積分する。
    newton でも各呼び出しの最初の反復は Radau で積分する
    （初期の被覆率、たとえば裸の面からの Newton 法は、複数の定常解がある系で不安定な解に収束し得る。
    CO/O2 の Rh で確認）。その後も、1 回で被覆率が newton_max_change より大きく動いたセルは Radau に戻す
    （安定な解が消える点の近くで不安定な解に移るのを防ぐ。relax_coverages を参照）。
    各反復の monitors に対象セル数 coverage_cells、初期収束数 coverage_initial、Radau に戻した数
    coverage_radau、触媒の組の中で最大の Newton 反復数 coverage_steps を記録する。
    輸送の段階で化学種をまとめて解く BiCGStab は、fvSolution の Yi・YiFinal に batchedSystems の指定が無ければ
    active（初期残差が収束判定を満たす化学種を反復から外す。``solve_ldu_batched``）。全化学種を反復するには
    batchedSystems all;。非定常の時間ステップの既定は all のまま。
    tol：化学種と温度の定常残差、surface_tol：max|dθ/dt| [1/s]。すべてを下回り線形解も収束したら終わる（max_iterations で
    終わらなければ警告）。残差は線形ソルバの初期残差なので、fvSolution の Yi・T の tolerance より小さくしない
    （初期残差がそれを下回ると解かずに止まり、残差はそれ以上下がらない。上流の例題は T が 1e-7）。
    limiter_strategy、diffusion_damping、squared_steady_ser の None は既定表と選んだ方式に従う。
    limiter_strategy="freeze"：最小の残差が stall_iterations 回続けて 1 割以上下がらないか、freeze_limiter_after 回を
    超えたら固定する。固定したまま収束した後の作り直しは max_refreshes 回まで（超えたら警告して終わる）。
    "deferred"（試験用）：毎回、全種共通の重みを作り直し、化学種の対流の高次部分を遅延補正で扱う。
    固定・作り直しの設定は使わない。組成を非負にして、疑似時間項と増分の補正を除いた式で判定する。
    収束時・上限時とも残差を測った場を返す。重みが不連続に変わる場合などは未収束の警告を確認すること。
    "balanced"（既定）：遅延補正と同じ判定で、主対流 div(phi,Yi_h) に種別の van Albada を使い、
    風上から面への正の増分を風上の Y までに制限して、面ごとに正負の補正流束を釣り合わせる。
    grad(Yi) と div(Jc,Yi) は設定どおり。
    セル値の有界性までは保証しない。
    diffusion_damping：遅延補正を使う方式で、内部面の二点拡散係数の指定倍を
    化学種の増分だけに加える。拡散補正流束の反復ごとの振動を抑え、定常残差の式は変えない。
    squared_steady_ser：遅延補正を使う方式で、疑似時間項を含まない
    定常残差 max(Yi, T) の比の二乗で疑似時間刻みを更新する。倍率の上下限と停止条件は同じ。
    max_dT [K]：1 反復の発熱 Δτ|f_T| の上限（セルごとの Δτ で抑える）。反応の段階（モジュールの説明の 4）で連立させるのは、どこかのセルで
    質量分率が block_min 以上の化学種と温度（``_reduced_jacobian``）。coupled=False で反応の段階を省く
    （対角だけを陰に入れる。比較用）。
    """
    limiter_strategy, diffusion_damping, squared_steady_ser = _limiter_options(
        limiter_strategy, diffusion_damping, squared_steady_ser)
    deferred = limiter_strategy != "freeze"
    pm = solver.pm
    energy = bool(pm.energy_equation)
    hom = bool(pm.homogeneous_reactions)
    het = bool(pm.heterogeneous_reactions and pm.catalytic_walls)
    if not (het or hom):
        raise ValueError("steady mode needs heterogeneous reactions on a catalytic wall or homogeneous reactions")
    conservative_enthalpy = _resolve_enthalpy(solver, limiter_strategy, conservative_enthalpy)
    if energy and pm.include_dpdt:
        raise NotImplementedError("includeDpDt on is not supported yet")
    if solver.settings.isat_heterogeneous.enabled or (hom and solver.settings.isat_homogeneous.enabled):
        warnings.warn("steady mode does not use ISAT (it does not integrate the chemistry over a time step)",
                      stacklevel=2)
    if not getattr(solver, "_initialized", False):
        solver.initialize()
    if pseudo_dt is None:  # 今の Δt と、クーラン数 1 の Δt の大きい方（再開直後の小さな Δt から始めない）
        co = solver.courant_number()
        pseudo_dt = max(float(solver.dt), float(solver.dt) / co if co > 0 else 0.0)
    dtau = float(pseudo_dt)
    dt_saved = solver.dt
    m = solver.mesh
    ng = solver.n_species
    groups = solver.catalyst_groups() if het else []
    gas_cells = solver.topology.non_catalytic_cells if hom else None
    if gas_jacobian is None:
        gas_jacobian = defaults._ACTIVE.gas_jacobian
    gas_jac = GasJacobian(gas_jacobian, species_jvp=_speed.enabled(solver, "gas_species_jvp"))
    screen_gas = hom and _speed.enabled(solver, "screen_gas_eigenvalues")
    wall_jac = [GasJacobian(gas_jacobian) for _ in groups] if hom and gas_jacobian != "auto" else None
    stage = _stage if _stage is not None else Stage("chemistry")
    if limiter_strategy == "balanced" and stage.cycle == 0:
        _overrides.log_balanced(solver, steady=True)
    stage.tolerances = {"Yi": tol, "surface": surface_tol}
    if energy:
        stage.tolerances["T"] = tol
    logs: list[SteadyLog] = []
    res_prev = None
    best, since_best = float("inf"), 0
    frozen, fresh, refreshes = False, False, 0
    dtau_freeze = dtau
    screen_eigenvalues = energy and _speed.enabled(solver, "screen_eigenvalues")
    reuse_iso = (not energy and callback is None and pm.diffusivity_model == "multi-component"
                 and _speed.enabled(solver, "reuse_isothermal") and _isothermal_cache_fits(solver))
    solver._isothermal_cache = {} if reuse_iso else None
    solver._skip_zero_species = block_min > 0 and _speed.enabled(solver, "skip_zero_species")
    solver._transport_cache = {} if callback is None and _speed.enabled(solver, "reuse_transport") else None
    t_start = _time.perf_counter()
    solver._clamp_species = False  # 反復中の小さな負の値（制限関数の重みを固定した影響）は切らずに収束させる
    transport_options = {"deferred": True} if deferred else {}
    species_options = transport_options.copy()
    if conservative_enthalpy:
        species_options["conservative_enthalpy"] = True
    if diffusion_damping:
        species_options["diffusion_damping"] = diffusion_damping
    if limiter_strategy == "balanced":
        species_options["species_limiter"] = limiter_strategy
    try:
        for it in range(1, max_iterations + 1):
            stage.iterations = it
            if deferred:
                _clamp_composition(solver)
            solver.update_properties()
            # newton でも最初の反復は時間積分で、初期の被覆率から実際にたどり着く安定な解に移す
            method = "radau" if coverage_method == "newton" and it == 1 else coverage_method
            lin = _linearize(solver, groups, gas_cells, energy, surface_tol, method, reuse_rates,
                             phase_constraints=coverage_method == "newton", newton_max_change=newton_max_change,
                             gas_jacobian=gas_jac, wall_jacobians=wall_jac)
            if "integration_error" in lin.stats:
                stage.fail("coverage_integration", lin.stats.pop("integration_error"))
            if lin.stats.pop("nonfinite_surface", False):
                stage.fail("nonfinite", "surface")
            for g, z in lin.coverages:  # 触媒面の値（気相は今のセルの値、被覆率は緩和した値）
                cells = g.topology.cells
                solver._write_group_faces(g, solver._Y_matrix()[cells], z, solver.T.internal[cells])
            rc = lin.cells
            rho = solver.rho.cells[rc]
            Yraw = solver._Y_matrix()[rc]
            Yr = Yraw.clamp(min=0.0)
            d = torch.diagonal(lin.J, dim1=1, dim2=2)
            Dhat = d.clone()
            Dhat[:, :ng] = implicit_coefficient(lin.f[:, :ng], d[:, :ng], Yr)
            # 負になった質量分率（反復中の小さな負の値）：反応の速さは濃度を 0 で切って計算するので、0 より下では
            # 平らで、f は Y = 0 の値、微分 J は 0 の右側の値。Y_k の周りの線形化 f + J (Y − Y_k) のままだと、0 へ
            # 戻るだけの変化に消費と発熱を見込む（栓流のエネルギー式ありで、壁のセルの O2 が −5e-7 のまま、陰の係数
            # J_ii = −4.5e4 1/s に押さえられて 1 反復 0.5 % しか戻らず、温度の行には起こらない発熱が入って、残差が
            # 1e-6 で止まった）。その化学種の式では速さを 0 より下へ線形に延ばし（f_i ← f_i + D̂_i Y_i：0 へ戻す。
            # J_ii > 0 なら D̂_i = 0 で延ばさない）、反応の段階の結びつきには 0 より上の変化だけを渡す。丸めの大きさ
            # （無い化学種の ±1e-20 程度）は除く
            negY = torch.where(Yraw < -1e-12, Yraw, torch.zeros_like(Yraw))
            if bool((negY < 0).any()):
                lin.f[:, :ng] = lin.f[:, :ng] + Dhat[:, :ng] * negY
            if energy:
                Dhat[:, ng] = d[:, ng].clamp(max=0.0)
            # 局所 Δτ：連立させる Ĵ の正の固有値と、陽に扱う J_TT > 0（発熱の自己加速）について Δτ λ ≤ 1/2
            lam = d[:, ng].clamp(min=0.0) if energy else torch.zeros_like(rho)
            # 反応の段階で連立させる結びつき：触媒の無いセル（気相反応）は化学種どうしと温度のすべて。壁のセルは
            # 温度の行と列だけ（発熱は組成で、反応は温度で決まる：発熱を陽に、消費を陰に入れると、消費されない
            # 反応物の分まで発熱して温度が行き過ぎる）。壁のセルの化学種どうし（被覆率の応答込み）は連立させない：
            # 隣のセルを止めたセルごとの連立では、拡散による O2 の供給と表面の消費の釣り合いを崩して収束が遅れる
            # （対角だけで 25 反復のところ 60 反復で 7e-2）
            gas = torch.zeros(m.n_cells, dtype=torch.bool, device=m.device)
            if gas_cells is not None:
                gas[gas_cells] = True
            gas_r = gas[rc]
            cols = torch.zeros(0, dtype=torch.long, device=m.device)
            if coupled and (energy or bool(gas_r.any())):
                ymax = solver._Y_matrix().abs().amax(dim=0)
                active = [i for i in range(ng) if i != solver.inert_index and float(ymax[i]) >= block_min]
                cols, Jr = _reduced_jacobian(lin.J, Dhat, ng, solver.inert_index, active, energy)
                if cols.numel() > 1:
                    ns = len(active)
                    wall_r = ~gas_r
                    if bool(wall_r.any()):  # 壁のセル：化学種どうしの非対角を落とす
                        keep = torch.ones(cols.numel(), cols.numel(), dtype=torch.bool, device=m.device)
                        keep[:ns, :ns] = torch.eye(ns, dtype=torch.bool, device=m.device)
                        Jr = torch.where(wall_r[:, None, None] & ~keep[None], torch.zeros_like(Jr), Jr)
                    ok = torch.isfinite(Jr).all(dim=(1, 2))
                    Jr = torch.where(ok[:, None, None], Jr, torch.zeros_like(Jr))
                    # J_TT は連立の中で陰に解くので、上限は連立させる Ĵ の正の固有値だけで決める
                    if screen_eigenvalues:
                        cutoff = lam.clamp_min(0.5 / dtau)
                        if max_dT is not None:
                            cutoff = torch.maximum(cutoff, lin.f[:, ng].abs() / (2.0 * max_dT))
                        lam = torch.maximum(lam, _growth_bound(Jr, gas_r, cutoff, screen_gas=screen_gas))
                    else:
                        lam = torch.maximum(lam, torch.linalg.eigvals(Jr).real.amax(dim=1).clamp(min=0.0))
            if energy and max_dT is not None:
                # 1 反復の発熱 Δτ|f_T| を max_dT までに抑える局所 Δτ（OpenFOAM の局所時間刻みの alphaTemp と同じ
                # 考え）。δ をあとから縮めるのではなく Δτ を縮める：縮めると反応物の減り方まで止まり、発熱だけが
                # 続いて温度が上がり続けた（栓流で 1,700 K 超）
                lam = torch.maximum(lam, lin.f[:, ng].abs() / (2.0 * max_dT))
            dtau_c = dtau / torch.clamp(2.0 * dtau * lam, min=1.0)
            dt_cells = torch.full((m.n_cells,), dtau, dtype=m.dtype, device=m.device)
            dt_cells[rc] = dtau_c
            S = torch.zeros(m.n_cells, ng, dtype=m.dtype, device=m.device)
            D = torch.zeros_like(S)
            S[rc] = rho[:, None] * lin.f[:, :ng]
            D[rc] = rho[:, None] * Dhat[:, :ng]
            if energy:
                cp = solver.cp.cells[rc]
                S_T = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
                D_T = torch.zeros_like(S_T)
                S_T[rc] = rho * cp * lin.f[:, ng]
                D_T[rc] = rho * cp * Dhat[:, ng]
            # 3. 輸送の段階：ステップの初めの値を「前の時刻の値」に
            solver.dt = dt_cells
            for y in solver.Y:
                y.store_old_time()
            solver.T.store_old_time()
            solver.rho_old = solver.rho.cells.clone()
            x0 = solver._Y_matrix()[rc].clone()
            T0 = solver.T.internal[rc].clone()
            solver._species_source = (S, D)
            solver._energy_source = (S_T, D_T) if energy else None
            log = StepLog(time=solver.time, delta_t=dtau, courant=0.0)
            try:
                convection = solver.solve_species(True, log, **species_options)
                if conservative_enthalpy:
                    transport_options["enthalpy_convection"] = convection
                solver.solve_energy(True, log, **transport_options)
            finally:
                solver._species_source = None
                solver._energy_source = None
                solver.dt = dt_saved
            if deferred:
                res_Y = log.monitors["steady_Yi"]
                res_T = log.monitors["steady_T"] if energy else 0.0
            else:
                res_Y = float(log.residuals["Yi"])
                res_T = float(log.residuals.get("T", 0.0)) if energy else 0.0
            res = max(res_Y, res_T)
            r_surf = lin.surface_residual
            stage.observe(log, iteration=it)
            stage.residuals = {"Yi": res_Y, "surface": r_surf}
            if energy:
                stage.residuals["T"] = res_T
            if not all(map(math.isfinite, stage.residuals.values())):
                stage.fail("nonfinite")
            converged = res_Y < tol and res_T < tol and r_surf < surface_tol
            # 固定した重みの更新判定は変えず、終了候補の回に線形解が未達なら次の増分を使う。
            if converged and (not frozen or fresh) and stage.pending_linear_field is not None:
                converged = False
            return_old = deferred and (converged or it == max_iterations)
            if return_old:
                # θ と残差は輸送前の Y, T に対応する。最後の未検査の増分は適用しない。
                for vf in [*solver.Y, solver.T]:
                    vf.assign(vf.old.internal.clone())
            # 4. 反応の段階：輸送の段階の後に残る残差 r = ρV (J̃ − D̂) δ*（陰に入れなかった反応の結びつき）を、
            #    セルごとの B = diag(輸送の行列の対角) − ρV (J̃ の非対角) で解いて足す
            dstar = solver._Y_matrix()[rc] - x0
            if energy:
                dstar = torch.cat([dstar, (solver.T.internal[rc] - T0)[:, None]], dim=1)
            delta = dstar
            if cols.numel() > 1 and not return_old:
                dpos = dstar.clone()  # 結びつきに渡す変化：負だった化学種は 0 より上の分だけ
                dpos[:, :ng] = torch.where(negY < 0, (x0 + dstar[:, :ng]).clamp(min=0.0), dstar[:, :ng])
                delta = dstar + _block_correction(solver, cols, Jr, Dhat[:, cols], dpos, rc, rho, energy, active)
            Yt = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
            for i, y in enumerate(solver.Y):
                if i != solver.inert_index:
                    y.internal = y.internal.index_copy(0, rc, x0[:, i] + delta[:, i])
                    y.correct_boundary_conditions()
                    Yt = Yt + y.internal
            yin = solver.Y[solver.inert_index]
            yin.internal = (1.0 - Yt).clamp(min=0.0)
            yin.correct_boundary_conditions()
            if energy:
                solver.T.internal = solver.T.internal.index_copy(0, rc, T0 + delta[:, ng])
                solver.T.correct_boundary_conditions()
            for g in groups:  # 触媒面の気相の値（と温度）はセルの値（化学の後と同じ扱い）
                cells = g.topology.cells
                solver._write_group_faces(g, solver._Y_matrix()[cells], None,
                                          solver.T.internal[cells] if energy else None)
            monitors = {"limited_cells": int((dtau_c < dtau).sum()),
                        "conservative_enthalpy": conservative_enthalpy, **lin.stats}
            if energy:
                monitors.update(T_residual=res_T, T_max=float(solver.T.internal.max()))
            entry = SteadyLog(it, dtau, res_Y, r_surf, _time.perf_counter() - t_start, monitors)
            logs.append(entry)
            if callback is not None:
                callback(solver, entry)
            if solver.verbose:
                extra = f" T residual={res_T:.3e} Tmax={monitors['T_max']:.1f}K" if energy else ""
                print(f"steady iter {it}: dtau={dtau:.3g}s Yi residual={res_Y:.3e}{extra} "
                      f"surface residual={r_surf:.3e} 1/s limited cells={monitors['limited_cells']}")
            if stage.interrupted:
                stage.stop("interrupted", False)
                break
            if converged:
                if not frozen or fresh:
                    stage.stop("tolerance", True)
                    break
                if refreshes >= max_refreshes:
                    stage.stop("limiter_switching", False)
                    if _stage is None:
                        warnings.warn(f"steady: convection limiter weights still switching after {refreshes} refreshes; "
                                      "returning the solution for the last frozen weights", stacklevel=2)
                    break
                solver._frozen_weights = {}  # 今の解で重みを作り直す（次の反復の初期残差で整合を確かめる）
                refreshes += 1
                fresh = True
                # 新しい重みの問題は大きな Δτ のまま始めない（1 歩目で行き過ぎ、発熱の結びつきで温度が跳ぶ）：
                # 固定したときの Δτ からやり直す
                dtau, res_prev = dtau_freeze, None
                continue
            fresh = False
            if res < 0.9 * best:
                best, since_best = res, 0
            else:
                since_best += 1
            if not deferred and not frozen and (since_best >= stall_iterations or it >= freeze_limiter_after):
                solver._frozen_weights = {}
                frozen = True
                dtau_freeze = dtau
            # 定常残差の二乗は刻みの更新専用。無効時は疑似時間項を含む線形系の初期残差を使う。
            if squared_steady_ser:
                ser = res * res
            else:
                ser = max(log.residuals.values()) if deferred else res
            if res_prev is not None and ser > 0:
                dtau = min(max_pseudo_dt, dtau * min(growth, max(0.5, res_prev / ser)))
            res_prev = ser
        else:
            stage.stop("max_iterations", False)
            if logs and _stage is None:
                last = logs[-1]
                warnings.warn(f"steady: not converged in {max_iterations} iterations (residual {res:.2e}, surface "
                              f"residual {last.surface_residual:.2e} 1/s; tol {tol:g}, surface_tol {surface_tol:g}); "
                              "returning the last iterate", stacklevel=2)
    except (torch.linalg.LinAlgError, FloatingPointError) as exc:
        if _stage is None:
            raise
        stage.fail("numerical_error", str(exc))
        stage.stop("interrupted", False)
    finally:
        solver.dt = dt_saved
        solver._frozen_weights = None
        solver._transport_cache = None
        solver._skip_zero_species = False
        solver._clamp_species = True
        if reuse_iso:
            solver._finish_isothermal()
        _clamp_composition(solver)
        if energy:
            solver.update_properties()
    solver.steady_history = logs
    if write:
        solver.write()
    return logs
