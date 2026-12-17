"""バッチ反応器（演算子分割の反応ステップで各セルを閉じた反応器として積分する）。

移植元：catalyticFoam `solver/ode/BatchReactor{Heterogeneous,Homogeneous}Constant{Pressure,Volume}.C` の
`Equations`、`chemistryHeterogeneous_DI.H` / `chemistryHomogeneous_DI.H`（初期値・上下限）、
`userDefinedFunctions.H` の `normalizeMassAndSiteFractions` / `normalizeMassFractions`。

不均一反応器の状態ベクトル（上流と同じ並び）：
    [Y_1..Y_NG, m, Γ_1..Γ_NP, z_1..z_NS, T]
    Y：質量分率、m：セル内の気体質量 [kg]、Γ：サイト相の全サイト密度 [kmol/m²]、z：サイト分率、T [K]

触媒面積は A·α（A：セルの触媒壁の幾何面積 [m²]、α：触媒担持係数 alfaCatalyst）。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch

from .compiling import CompiledWithFallback, raise_recompile_limit
from .constants import R_J_KMOL
from .mechanism import Mechanism
from .ode import OdeStats, solve_batch

# 上流 DI 経路の上下限（質量・サイト密度にも上限 1 が掛かる点まで同じ）
T_MIN = 200.0
T_MAX_HETEROGENEOUS = 5000.0
T_MAX_HOMOGENEOUS = 6000.0
MASS_FRACTIONS_TOL = 1e-8  # readSolverOptions.H の massFractionsTol
SITE_FRACTIONS_TOL = 1e-6  # readSolverOptions.H の siteFractionsTol


def _batch(value, B: int, like: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        value = value.to(dtype=like.dtype, device=like.device)
    else:  # Python の数値・リストは一度 float32 を経由させない
        value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return value.expand(B).clone()


_WARN_SUM = True  # False にすると合計のずれの警告を出さない


def normalize_fractions(fractions: torch.Tensor, tol: float, what: str) -> torch.Tensor:
    """合計で割って 1 に揃える。合計が 1 ± tol を外れたら警告する。

    上流は `time == 0` のときだけ停止するが、その `time` は実質 0 にならないため常に正規化だけが行われる。
    """
    total = fractions.sum(dim=1, keepdim=True)
    if _WARN_SUM:
        bad = (total - 1.0).abs() > tol
        if bool(bad.any()):
            # 文言を固定して、Python の既定のフィルタで呼び出し箇所ごとに 1 回だけ出す（ODE の rtol 程度のずれは毎回起きる）
            warnings.warn(f"{what} の合計が 1 から許容差 {tol:g} を超えてずれたので正規化した（上流も黙って正規化する）",
                          RuntimeWarning, stacklevel=3)
    return fractions / total


def _forward_jacobian(rhs, t, y, *params):
    """前進モード微分（全要素に同じ方向 e_i を与える jvp を vmap）で J[b] = ∂f_b/∂y_b を作る → (B, n, n)。"""
    eye = torch.eye(y.shape[1], dtype=y.dtype, device=y.device)

    def column(v):
        # 接ベクトルは実体化する（expand のままだと torch 2.14 の compile が形の記号を扱えずに落ちる）
        return torch.func.jvp(lambda yy: rhs(t, yy, *params), (y,), (torch.zeros_like(y) + v,))[1]

    return torch.func.vmap(column)(eye).permute(1, 2, 0)


class _JacobianWithFallback:
    """コンパイル済みの前進モード微分ヤコビアン（失敗したら eager に切り替える）。

    行数を 2 のべき乗に切り上げて（最後の行を繰り返して）呼ぶ。torch 2.14 は vmap/jvp の形を行数ごとに
    特殊化して再コンパイルするので、形の種類を log2(B) 通りに抑える。
    """

    def __init__(self, rhs):
        raise_recompile_limit()
        self.compiled = CompiledWithFallback(lambda t, y, *params: _forward_jacobian(rhs, t, y, *params),
                                             "ヤコビアン", dynamic=True, fullgraph=True)

    @property
    def failed(self) -> bool:
        return self.compiled.failed

    def __call__(self, t, y, *params):
        B = y.shape[0]
        Bp = 1 << max(B - 1, 0).bit_length()
        if Bp == B or self.failed:
            return self.compiled(t, y, *params)
        idx = torch.cat([torch.arange(B, device=y.device),
                         torch.full((Bp - B,), B - 1, dtype=torch.long, device=y.device)])
        return self.compiled(t[idx], y[idx], *(q[idx] for q in params))[:B]


def _analytic_rows(reactor, params, options):
    from .analytic import AnalyticJacobian

    if "jacobian_rows" in options:
        raise ValueError("jacobian='analytic' conflicts with jacobian_rows")
    plan = AnalyticJacobian(reactor)
    return lambda t, y, rows: plan(t, y, *(v[rows] for v in params))


def _tiler(B, *params):
    """rhs_tiled 用：要素ごとのパラメータを k 回繰り返したものを k ごとに作り置きする。"""
    cache = {}

    def tiled(y):
        k = y.shape[0] // B
        if k not in cache:
            cache[k] = tuple(q.repeat(k) for q in params)
        return cache[k]

    return tiled


def _compiled(fn):
    """右辺を torch.compile する（形が変わっても再コンパイルしないよう dynamic=True、分断なし fullgraph=True）。

    ヤコビアンは前進モード自動微分で元の（コンパイルしない）右辺から取る。融合した演算の丸め誤差は
    各成分のスケールに対して 1e-10 程度（ODE の rtol よりずっと小さい）。
    """
    return CompiledWithFallback(fn, "反応器の右辺", dynamic=True, fullgraph=True)


@dataclass
class HeterogeneousResult:
    Y: torch.Tensor  # (B, NG)
    T: torch.Tensor  # (B,)
    z: torch.Tensor  # (B, NS)
    mass: torch.Tensor  # (B,) [kg]
    Gamma: torch.Tensor  # (B, NP) [kmol/m²]
    y: torch.Tensor  # (B, NEQ) 正規化前の状態ベクトル
    stats: OdeStats | None = None


@dataclass
class HomogeneousResult:
    Y: torch.Tensor
    T: torch.Tensor
    y: torch.Tensor
    stats: OdeStats | None = None


class _ClosedBatch:
    def _init_elements(self, *, surface: bool, homogeneous: bool):
        """状態の各成分が含む保存元素。外部から供給されるバルク相は対象外。"""
        self._carriers = None
        phase = self.mech.surface if surface else self.mech.gas
        if getattr(phase, "composition", None) is None:
            return
        atoms = np.asarray(phase.composition)
        # 負の組成（電荷など）や、機構自体が保存しない量にはゼロの制約を課せない。
        keep = (atoms >= 0).all(axis=0) & (atoms > 0).any(axis=0)
        if surface:
            keep &= (atoms.T @ phase.kinetics.stoich.nu_net == 0).all(axis=1)
            keep &= (atoms[self.ng + self.ns:] == 0).all(axis=0)
        if homogeneous and self.mech.gas.kinetics is not None:
            keep &= (atoms[:self.ng].T @ self.mech.gas.kinetics.stoich.nu_net == 0).all(axis=1)
        if not keep.any():
            return
        # 反応器の状態順で配置する。温度・全質量・サイト密度は化学種ではない。
        carriers = np.zeros((self.n_equations, int(keep.sum())), dtype=bool)
        carriers[:self.ng] = atoms[:self.ng, keep] > 0
        if surface:
            start = self.ng + 1 + self.np_
            carriers[start:start + self.ns] = atoms[self.ng:self.ng + self.ns, keep] > 0
        self._carriers = self.mech.gas.mw.new_tensor(carriers)

    def _bound_by_elements(self, y0, values):
        """閉鎖系に初めからない元素の化学種だけを厳密に 0 に保つ。"""
        if self._carriers is None:
            return values
        # 閾値は設けない。気相・吸着相のどちらかに微量でも存在すれば生成可能。
        counts = (y0 != 0).to(y0.dtype) @ self._carriers
        forbidden = (counts == 0).to(y0.dtype) @ self._carriers.T
        return torch.where((forbidden > 0) & torch.isfinite(values), 0., values)


class HeterogeneousBatchReactor(_ClosedBatch):
    """気相 + 表面反応のバッチ反応器（壁に接するセル用）。

    constant_pressure=True：P 一定で体積が変わる（`BatchReactorHeterogeneousConstantPressure`）。
    constant_pressure=False：体積 V0 一定で P が変わる（`BatchReactorHeterogeneousConstantVolume`）。
    energy=False のとき dT/dt = 0（上流 `energyEquation off`）。
    check_mass_fractions=True で右辺の中で Y, m, Γ, z を 0 以上に切る（上流は外部 ODE ソルバ使用時のみ true）。
    """

    def __init__(self, mech: Mechanism, constant_pressure: bool = True, energy: bool = False,
                 homogeneous_reactions: bool = False, reaction_heat: bool = True, alfa_catalyst: float = 1.0,
                 check_mass_fractions: bool = False, compile: bool = False):
        if mech.surface is None:
            raise ValueError("表面反応機構がない")
        self.mech = mech
        self.constant_pressure = constant_pressure
        self.energy = energy
        self.homogeneous_reactions = homogeneous_reactions
        self.reaction_heat = reaction_heat
        self.alfa_catalyst = float(alfa_catalyst)
        self.check_mass_fractions = check_mass_fractions
        self._rhs_fast = _compiled(self.rhs) if compile else self.rhs
        self._fuse = bool(compile)
        self._jac_fast = _JacobianWithFallback(self.rhs) if compile else None
        self.ng = mech.gas.n_species
        self.np_ = mech.surface.n_phases
        self.ns = mech.surface.n_site
        self.n_equations = self.ng + 1 + self.np_ + self.ns + 1
        self._init_elements(surface=True, homogeneous=homogeneous_reactions)

    # --- 状態ベクトル ---------------------------------------------------------
    def normalize_sites(self, z, tol):
        if self.np_ == 1:
            return normalize_fractions(z, tol, "サイト分率")
        result = z.clone()
        for phase in range(self.np_):
            mask = self.mech.surface.site_phase == phase
            result[:, mask] = normalize_fractions(z[:, mask], tol, "サイト分率")
        return result

    def pack(self, Y, mass, Gamma, z, T):
        return torch.cat([Y, mass[:, None], Gamma, z, T[:, None]], dim=1)

    def unpack(self, y):
        ng, np_, ns = self.ng, self.np_, self.ns
        Y = y[:, :ng]
        mass = y[:, ng]
        Gamma = y[:, ng + 1: ng + 1 + np_]
        z = y[:, ng + 1 + np_: ng + 1 + np_ + ns]
        T = y[:, -1]
        return Y, mass, Gamma, z, T

    def bounds(self, dtype=torch.float64, device=None):
        """上流 DI 経路の yMin / yMax。"""
        y_min = torch.zeros(self.n_equations, dtype=dtype, device=device)
        y_max = torch.ones(self.n_equations, dtype=dtype, device=device)
        y_min[-1] = T_MIN
        y_max[-1] = T_MAX_HETEROGENEOUS
        return y_min, y_max

    # --- 右辺 ---------------------------------------------------------------
    def _gas_state(self, Y, mass, T, pressure_or_volume):
        X, mw_mix = self.mech.gas.mole_fractions_from_mass(Y)
        if self.constant_pressure:
            p = pressure_or_volume
            c_tot = p / (R_J_KMOL * T)
            rho = c_tot * mw_mix
            volume = mass / rho
        else:
            volume = pressure_or_volume
            rho = mass / volume
            c_tot = rho / mw_mix
            p = c_tot * R_J_KMOL * T
        c = c_tot[:, None] * X
        return X, p, rho, volume, c_tot, c

    def coverage_rhs(self, Y, mass, Gamma, T, pressure_or_volume):
        """気相・サイト密度が固定のときの dz/dt。気相組成・温度の微分には通常の rhs を使う。"""
        surf = self.mech.surface
        if self.check_mass_fractions:
            Y, mass, Gamma = Y.clamp_min(0.0), mass.clamp_min(0.0), Gamma.clamp_min(0.0)
        _, p, _, _, _, c = self._gas_state(Y, mass, T, pressure_or_volume)
        rates = surf.fixed_gas_rates(T, p, c, Gamma)
        gamma_site = Gamma[:, surf.site_phase]

        def rhs(t, z):
            if self.check_mass_fractions:
                z = z.clamp_min(0.0)
            _, R_site, dGamma = rates(z)
            return (surf.occupancies * R_site - z * dGamma[:, surf.site_phase]) / gamma_site

        return rhs

    def rhs(self, t, y, pressure_or_volume, area):
        """dy/dt（`Equations`）。constant_pressure なら第 3 引数は P [Pa]、そうでなければ V0 [m³]。"""
        gas, surf = self.mech.gas, self.mech.surface
        Y, mass, Gamma, z, T = self.unpack(y)
        if self.check_mass_fractions:
            Y, mass, Gamma, z = Y.clamp_min(0.0), mass.clamp_min(0.0), Gamma.clamp_min(0.0), z.clamp_min(0.0)
        X, p, rho, volume, c_tot, c = self._gas_state(Y, mass, T, pressure_or_volume)
        if self.homogeneous_reactions:
            R_gas = gas.production_rates(T, p, c)
        else:
            R_gas = torch.zeros_like(c)
        R_from_surface, R_site, R_phase = surf.production_rates(T, p, c, z, Gamma)
        a_cat = area * self.alfa_catalyst

        dm_dt = a_cat * (R_from_surface * gas.mw).sum(dim=1)
        dY = gas.mw * R_gas / rho[:, None] + (-Y * dm_dt[:, None] + a_cat[:, None] * R_from_surface * gas.mw) \
            / mass[:, None]
        dGamma = R_phase
        phase = surf.site_phase
        dz = (surf.occupancies * R_site - z * dGamma[:, phase]) / Gamma[:, phase]

        if self.energy:
            cp_mass = gas.cp_mass(T, X)
            q_gas = torch.zeros_like(T)
            if self.homogeneous_reactions:
                q_gas = -(R_gas * gas.h_molar_species(T)).sum(dim=1)
            q_surf = torch.zeros_like(T)
            if self.reaction_heat:
                h_all = surf.thermo.h_over_RT(T) * (R_J_KMOL * T)[:, None]
                q_surf = -(R_from_surface * h_all[:, : self.ng]).sum(dim=1) \
                    - (R_site * h_all[:, self.ng: self.ng + self.ns]).sum(dim=1)
            if self.constant_pressure:
                dT = (volume * q_gas + a_cat * q_surf) / (mass * cp_mass)
            else:
                moles = c_tot * volume
                sum_rates = volume * R_gas.sum(dim=1) + a_cat * R_from_surface.sum(dim=1)
                dT = (volume * q_gas + a_cat * q_surf + R_J_KMOL * T * sum_rates) / (mass * cp_mass - R_J_KMOL * moles)
        else:
            dT = torch.zeros_like(T)
        return torch.cat([dY, dm_dt[:, None], dGamma, dz, dT[:, None]], dim=1)

    # --- 積分 ---------------------------------------------------------------
    def integrate(self, dt, Y0, T0, p, z0, mass0, area, volume=None, Gamma0=None, rtol: float = 1e-7,
                  atol: float = 1e-12, normalize: bool = True, y_min=None, y_max=None, return_stats: bool = True,
                  **solver_options) -> HeterogeneousResult:
        """jacobian="analytic" では気相項の解析微分と表面項の自動微分を使う。

        各セルを [0, dt] 積分する（`chemistryHeterogeneous_DI.H` の 1 セル分をバッチで）。

        Y0 (B,NG), T0 (B,), z0 (B,NS), mass0 (B,) [kg], area (B,) [m²], p (B,) [Pa]（定圧）または volume (B,) [m³]（定容）。
        Gamma0 を省略すると機構の初期サイト密度（上流と同じ）。normalize=True で Y と z を合計 1 に正規化する。
        """
        mw = self.mech.gas.mw
        Y0 = torch.as_tensor(Y0, dtype=mw.dtype, device=mw.device)  # 機構と同じ精度・デバイスにそろえる
        B = Y0.shape[0]
        T0 = _batch(T0, B, Y0)
        mass0 = _batch(mass0, B, Y0)
        area = _batch(area, B, Y0)
        if Gamma0 is None:
            Gamma0 = self.mech.surface.site_density.to(Y0)[None].expand(B, -1)
        if self.constant_pressure:
            parameter = _batch(p, B, Y0)
        else:
            if volume is None:
                raise ValueError("定容の不均一反応器には volume が必要")
            parameter = _batch(volume, B, Y0)
        y0 = self.pack(Y0, mass0, torch.as_tensor(Gamma0).to(Y0), torch.as_tensor(z0).to(Y0), T0)
        lo, hi = self.bounds(Y0.dtype, Y0.device)
        lo = lo if y_min is None else y_min
        hi = hi if y_max is None else y_max
        if y_min is None and y_max is None:
            hi = self._bound_by_elements(y0, hi)
        if y_max is None and bool((mass0 > 1.0).any()):
            warnings.warn("上流と同じ上限 yMax = 1 が質量 [kg] にも掛かるため、1 kg を超えるセルの質量は切り詰められる。"
                          "大きなセルでは y_max を指定すること", RuntimeWarning, stacklevel=2)

        def f(t, y):
            return self._rhs_fast(t, y, parameter, area)

        def f_rows(t, y, rows):
            return self.rhs(t, y, parameter[rows], area[rows])

        jac_rows = None
        if solver_options.get("jacobian") == "analytic":
            jac_rows = _analytic_rows(self, (parameter, area), solver_options)
        elif self._jac_fast is not None and solver_options.get("jacobian", "auto") == "auto":
            def jac_rows(t, y, rows):
                return self._jac_fast(t, y, parameter[rows], area[rows])

        tile = _tiler(B, parameter, area)
        y, stats = solve_batch(f, y0, 0.0, dt, rtol=rtol, atol=atol, y_min=lo, y_max=hi, return_stats=True,
                               rhs_rows=f_rows,
                               **{"fuse": self._fuse, "jacobian_rows": jac_rows,
                                  "rhs_tiled": lambda t, y: self._rhs_fast(t, y, *tile(y)), **solver_options})
        Y, mass, Gamma, z, T = self.unpack(y)
        if normalize:
            Y = normalize_fractions(Y, MASS_FRACTIONS_TOL, "質量分率")
            z = self.normalize_sites(z, SITE_FRACTIONS_TOL)
        return HeterogeneousResult(Y=Y, T=T, z=z, mass=mass, Gamma=Gamma, y=y,
                                   stats=stats if return_stats else None)


class HomogeneousBatchReactor(_ClosedBatch):
    """気相反応だけのバッチ反応器（壁に接しないセル用）。状態は [Y_1..Y_NG, T]。

    constant_pressure=True：`BatchReactorHomogeneousConstantPressure`（P 一定）。
    constant_pressure=False：`BatchReactorHomogeneousConstantVolume`（密度 ρ0 一定）。
    """

    def __init__(self, mech: Mechanism, constant_pressure: bool = True, energy: bool = True,
                 check_mass_fractions: bool = False, compile: bool = False):
        self.mech = mech
        self.constant_pressure = constant_pressure
        self.energy = energy
        self.check_mass_fractions = check_mass_fractions
        self._rhs_fast = _compiled(self.rhs) if compile else self.rhs
        self._fuse = bool(compile)
        self._jac_fast = _JacobianWithFallback(self.rhs) if compile else None
        self.ng = mech.gas.n_species
        self.n_equations = self.ng + 1
        self._init_elements(surface=False, homogeneous=True)

    def bounds(self, dtype=torch.float64, device=None):
        y_min = torch.zeros(self.n_equations, dtype=dtype, device=device)
        y_max = torch.ones(self.n_equations, dtype=dtype, device=device)
        y_min[-1] = T_MIN
        y_max[-1] = T_MAX_HOMOGENEOUS
        return y_min, y_max

    def rhs(self, t, y, pressure_or_density):
        """dy/dt。constant_pressure なら第 3 引数は P [Pa]、そうでなければ ρ0 [kg/m³]。"""
        Y = y[:, : self.ng]
        T = y[:, -1]
        X, mw_mix, rho, p, c = self._concentrations(Y, T, pressure_or_density)
        R = self.mech.gas.production_rates(T, p, c)
        return self._derivatives(X, mw_mix, rho, T, R)

    def _concentrations(self, Y, T, pressure_or_density):
        gas = self.mech.gas
        if self.check_mass_fractions:
            Y = Y.clamp_min(0.0)
        X, mw_mix = gas.mole_fractions_from_mass(Y)
        if self.constant_pressure:
            p = pressure_or_density
            c_tot = p / (R_J_KMOL * T)
            rho = c_tot * mw_mix
        else:
            rho = pressure_or_density
            c_tot = rho / mw_mix
            p = c_tot * R_J_KMOL * T
        c = c_tot[:, None] * X
        return X, mw_mix, rho, p, c

    def _derivatives(self, X, mw_mix, rho, T, R):
        gas = self.mech.gas
        dY = gas.mw * R / rho[:, None]
        if self.energy:
            cp_molar = (X * gas.cp_molar_species(T)).sum(dim=1)
            q = -(R * gas.h_molar_species(T)).sum(dim=1)
            if self.constant_pressure:
                dT = q / (rho * cp_molar / mw_mix)
            else:
                cv_mass = (cp_molar - R_J_KMOL) / mw_mix
                dT = (q + R_J_KMOL * T * R.sum(dim=1)) / (rho * cv_mass)
        else:
            dT = torch.zeros_like(T)
        return torch.cat([dY, dT[:, None]], dim=1)

    def integrate(self, dt, Y0, T0, p=None, rho=None, rtol: float = 1e-7, atol: float = 1e-12,
                  normalize: bool = True, y_min=None, y_max=None, return_stats: bool = True,
                  **solver_options) -> HomogeneousResult:
        """各セルを積分する。jacobian="analytic" で Radau/BDF の気相解析微分を選択できる。"""
        mw = self.mech.gas.mw
        Y0 = torch.as_tensor(Y0, dtype=mw.dtype, device=mw.device)
        B = Y0.shape[0]
        T0 = _batch(T0, B, Y0)
        if self.constant_pressure:
            parameter = _batch(p, B, Y0)
        else:
            if rho is None:
                raise ValueError("定容の均一反応器には rho が必要")
            parameter = _batch(rho, B, Y0)
        y0 = torch.cat([Y0, T0[:, None]], dim=1)
        lo, hi = self.bounds(Y0.dtype, Y0.device)
        lo = lo if y_min is None else y_min
        hi = hi if y_max is None else y_max
        if y_min is None and y_max is None:
            hi = self._bound_by_elements(y0, hi)
        tile = _tiler(B, parameter)
        if solver_options.get("jacobian") == "analytic":
            solver_options["jacobian_rows"] = _analytic_rows(self, (parameter,), solver_options)
        y, stats = solve_batch(lambda t, yy: self._rhs_fast(t, yy, parameter), y0, 0.0, dt, rtol=rtol, atol=atol,
                               y_min=lo, y_max=hi, return_stats=True,
                               rhs_rows=lambda t, yy, rows: self.rhs(t, yy, parameter[rows]),
                               **{"fuse": self._fuse,
                                  "rhs_tiled": lambda t, yy: self._rhs_fast(t, yy, *tile(yy)),
                                  "jacobian_rows": (None if self._jac_fast is None
                                                    or solver_options.get("jacobian", "auto") != "auto" else
                                                    lambda t, yy, rows: self._jac_fast(t, yy, parameter[rows])),
                                  **solver_options})
        Y = y[:, : self.ng]
        if normalize:
            Y = normalize_fractions(Y, MASS_FRACTIONS_TOL, "質量分率")
        return HomogeneousResult(Y=Y, T=y[:, -1], y=y, stats=stats if return_stats else None)
