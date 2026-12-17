"""境界を通る元素・エネルギーの流量と収支、領域内の在庫（後処理）。

読み込んだ状態（Y・T・p・φ）だけから計算するので、書き出した C++ 版の結果にもそのまま使える。
境界面の化学種の質量流量 [kg/s]（外向き正）は、離散化した化学種の式（catalyticFoam の ``fluxes.H`` と
``YEqn.H``）の境界の流束と同じ形で作る：

    N_i = φ Y_i + J_i + J_c Y_i,   J_i = −(ρ D_i) ∂Y_i/∂n |S|,   J_c = −Σ_i J_i

∂/∂n は境界の法線勾配（Gauss 勾配の境界値の法線成分もこれに直されるので、``J`` と一致する）。触媒壁は
Y・T とも勾配 0 で φ = 0 なので流束は 0 で、表面反応は壁隣接セルの体積ソースとして入る。したがって定常で
被覆率も定常なら、元素は入口・出口だけで釣り合う。エンタルピーの流量 [W] は

    Σ_i h_i(T) N_i − λ ∂T/∂n |S|

（h_i は生成エンタルピーを含む絶対エンタルピー）。温度で書いたエネルギー式は保存形ではないので、
エネルギーの収支は丸め誤差までは閉じず、残りは離散化の誤差になる。
"""

from __future__ import annotations

import torch

__all__ = ["element_balance", "energy_balance", "inventory", "patch_fluxes"]

R_GAS = 8314.4621  # J/(kmol K)（solver.R_GAS と同じ）
T_REF = 298.15  # 反応熱の目安に使う基準温度 [K]
_NO_FLUX = {"empty", "wedge", "symmetryPlane", "symmetry"}


def _ready(s) -> None:
    if not getattr(s, "_initialized", True):
        s.initialize()


def _patches(s):
    return [p for p in s.mesh.fv_patches if p.size and p.type not in _NO_FLUX]


def _diffusivity(s, T, p, X, mw_mix):
    """面の (ρ D_i) [kg/(m s)] と λ [W/(m K)]、c_p [J/(kg K)]（``update_properties`` と同じ式）。"""
    gas = s.gas
    rho = p * mw_mix / (R_GAS * T)
    lam = gas.conductivity(T, X)
    cp = gas.cp_mass(T, X)
    if s.pm.diffusivity_model == "multi-component":
        D = gas.mixture_diffusion(T, p, X)
    else:
        le = torch.tensor([s.pm.lewis_numbers.get(n, 1.0) for n in s.species], dtype=T.dtype, device=T.device)
        D = (lam / (rho * cp))[:, None] / le[None, :]
    return rho[:, None] * D, lam, cp


def patch_fluxes(solver, diffusion: bool = True) -> dict:
    """パッチごとの面の流量（外向き正）。

    戻り値は ``{パッチ名: {"phi": (F,) kg/s, "species": (F, n) kg/s, "enthalpy": (F,) W, "cp": (F,) J/(kg K),
    "T": (F,) K}}``。``diffusion=False`` なら対流（φ Y、φ h）だけ。empty・wedge・対称面は除く。
    """
    s = solver
    _ready(s)
    m = s.mesh
    out = {}
    for pt in _patches(s):
        name = pt.name
        phi = s.phi[pt.slice]
        a = m.magSf[pt.slice]
        T = s.T.patch_field(name).value
        p = s.p.patch_field(name).value
        Y = torch.stack([y.patch_field(name).value for y in s.Y], dim=1)
        X, mw_mix = s.gas.mole_fractions_from_mass(Y)
        rhoD, lam, cp = _diffusivity(s, T, p, X, mw_mix)
        N = phi[:, None] * Y
        heat = torch.zeros_like(phi)
        if diffusion:
            dY = torch.stack([y.patch_field(name).sn_grad(y.internal) for y in s.Y], dim=1)
            J = -rhoD * dY * a[:, None]
            Jc = -J.sum(dim=1)
            N = N + J + Jc[:, None] * Y
            heat = -lam * s.T.patch_field(name).sn_grad(s.T.internal) * a
        h = s.gas.h_species_mass(T)
        out[name] = {"phi": phi, "species": N, "enthalpy": (h * N).sum(dim=1) + heat, "cp": cp, "T": T}
    return out


def _by_flow(s, fluxes):
    """φ の和の符号で入口・出口に分け、φ が 0 のパッチ（壁）は壁に入れる。"""
    ins, outs, walls = [], [], []
    for name, f in fluxes.items():
        pt = s.mesh.patch(name)
        total = float(f["phi"].sum())
        if pt.is_wall or total == 0.0:
            walls.append(name)
        else:
            (ins if total < 0 else outs).append(name)
    return ins, outs, walls


def element_balance(solver, diffusion: bool = True) -> dict:
    """元素ごとの境界の流量 [kmol/s]（外向き正）と収支。

    ``{元素: {"patches": {名前: 流量}, "in": 入口から入る量（正）, "out": 出口から出る量, "walls": 壁の和,
    "imbalance": 全パッチの和, "relative": imbalance / in}}``。定常（被覆率も定常）なら imbalance は 0。
    """
    return _elements(solver, patch_fluxes(solver, diffusion))


def _elements(s, fl):
    ins, outs, walls = _by_flow(s, fl)
    comp = torch.as_tensor(s.gas.composition, dtype=s.mesh.dtype, device=s.mesh.device)  # (n, n_el)
    mw = s.mw
    per = {name: (f["species"] / mw).sum(dim=0) @ comp for name, f in fl.items()}  # (n_el,)
    res = {}
    for k, el in enumerate(s.gas.element_names):
        patches = {name: float(v[k]) for name, v in per.items()}
        f_in = -sum(patches[n] for n in ins)
        total = sum(patches.values())
        res[el] = {"patches": patches, "in": f_in, "out": sum(patches[n] for n in outs),
                   "walls": sum(patches[n] for n in walls), "imbalance": total,
                   "relative": total / f_in if f_in != 0 else float("nan")}
    return res


def energy_balance(solver, diffusion: bool = True) -> dict:
    """エンタルピーの境界の流量 [W]（外向き正、生成エンタルピーを含む）と収支。エネルギー式が on のときだけ。

    ``{"patches": {名前: W}, "imbalance": 全パッチの和（定常なら 0。正は出る方が多い）, "heat_release":
    反応熱の目安（基準温度 298.15 K の各化学種のエンタルピーで量った、入口と出口の化学エンタルピーの差）,
    "relative": imbalance / heat_release, "inflow_heat_capacity": 入口の ṁ c_p [W/K],
    "imbalance_K": imbalance / inflow_heat_capacity（出口温度の誤差に換算）}``
    """
    s = solver
    if not s.pm.energy_equation:
        raise ValueError("the energy equation is off; the temperature is fixed, so there is no energy balance")
    return _energy(s, patch_fluxes(s, diffusion))


def _energy(s, fl):
    ins, _, _ = _by_flow(s, fl)
    t_ref = torch.full((1,), T_REF, dtype=s.mesh.dtype, device=s.mesh.device)
    h_ref = s.gas.h_species_mass(t_ref)[0]
    patches = {name: float(f["enthalpy"].sum()) for name, f in fl.items()}
    total = sum(patches.values())
    q = -sum(float((f["species"].sum(dim=0) * h_ref).sum()) for f in fl.values())
    mcp = sum(float((-fl[n]["phi"] * fl[n]["cp"]).sum()) for n in ins)
    return {"patches": patches, "imbalance": total, "heat_release": q,
            "relative": total / q if q != 0 else float("nan"), "inflow_heat_capacity": mcp,
            "imbalance_K": total / mcp if mcp != 0 else float("nan")}


def inventory(solver) -> dict:
    """気相の在庫：質量 [kg]、元素ごとの量 [kmol]、エンタルピー [J]（非定常の蓄積を 2 時刻の差で見積もる用）。

    表面種（被覆率）の在庫は含まない。
    """
    s = solver
    return _inventory(s, s.p.internal, s.T.internal, s._Y_matrix())


def _inventory(s, p, T, Y):
    m = s.mesh
    _, mw_mix = s.gas.mole_fractions_from_mass(Y)
    rho = p * mw_mix / (R_GAS * T)
    mass = rho * m.V
    out = {"mass": float(mass.sum()), "enthalpy": float((mass * (Y * s.gas.h_species_mass(T)).sum(dim=1)).sum())}
    if not hasattr(s.gas, "composition") or not hasattr(s.gas, "element_names"):
        return out
    comp = torch.as_tensor(s.gas.composition, dtype=m.dtype, device=m.device)
    els = ((mass[:, None] * Y / s.mw).sum(dim=0)) @ comp
    out.update({el: float(els[k]) for k, el in enumerate(s.gas.element_names)})
    return out
