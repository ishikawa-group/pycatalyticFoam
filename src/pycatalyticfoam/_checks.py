"""返却場を変更しない収支と範囲の点検。"""

from __future__ import annotations

import math

import torch

from . import balance
from .convergence import Check


def gas_state(s):
    # 時間ステップ中に各 internal は新しいテンソルに差し替わる。反応→輸送の
    # 分割では old が反応後の値になるので、ステップ先頭の参照を別に保つ。
    return s.p.internal, s.T.internal, [y.internal for y in s.Y]


def _ranges(s, report, tol):
    rounding = 2 * s.n_species * torch.finfo(s.mesh.dtype).eps
    fraction = max(rounding, 1e-12) if tol.fraction is None else tol.fraction
    sum_y = max(rounding, s.pm.mass_fractions_tol) if tol.sum_y is None else tol.sum_y
    checks = report.checks
    finite = [torch.isfinite(x).all() for x in (s.phi, s.rho.cells, s.rho.bfaces)]
    for v in (s.U, s.p, s.T):
        finite.append(torch.isfinite(v.internal).all())
        finite.append(torch.isfinite(v.boundary_face_values()).all())

    def bounds(name, low, high):
        lo, hi = float(low), float(high)
        report.ranges[name] = (lo, hi)
        excess = max(0., -lo, hi - 1.) if math.isfinite(lo) and math.isfinite(hi) else math.inf
        checks[name] = Check(excess, fraction, "outside [0,1]")

    Y = s._Y_matrix()
    lo, hi = torch.aminmax(Y)
    error = (Y.sum(dim=1) - 1).abs().max()
    if s.mesh.n_faces > s.mesh.n_internal_faces:
        b = s._Y_bfaces()  # empty はセル値
        l, h = torch.aminmax(b)
        lo, hi = torch.minimum(lo, l), torch.maximum(hi, h)
        error = torch.maximum(error, (b.sum(dim=1) - 1).abs().max())
    bounds("Y", lo, hi)
    checks["sum_Y"] = Check(float(error), sum_y, "max |sum(Y)-1|")
    theta = s._catalytic_theta()
    if theta is None:
        checks["theta"] = Check(None, None, "no catalytic faces")
    else:
        bounds("theta", *torch.aminmax(theta))
    valid = math.isfinite(s.time) and math.isfinite(float(s.dt)) and bool(torch.stack(finite).all())
    checks["finite"] = Check(0. if valid else math.inf, 0., "time, dt, U, p, T, phi, rho")
    return Y


def _balance_check(net, scale, limit, skip, delta, dt, unit, transient_limit):
    if not math.isfinite(net) or not math.isfinite(scale):
        return Check(math.inf, limit, "nonfinite balance")
    if delta is not None:
        # 出口の瞬時値と気相在庫だけでは離散収支は確定しない。定常の許容値は使わない。
        return Check(delta + dt * net, transient_limit, f"gas inventory change + dt * final net flux [{unit}]")
    if dt is not None:
        return Check(None, None, "no completed step")
    if scale == 0:
        return Check(None, None, skip)
    return Check(net / scale, limit)


def _supplied_elements(s, fluxes):
    ins, _, _ = balance._by_flow(s, fluxes)
    supplied = torch.zeros(s.n_species, dtype=torch.bool, device=s.mesh.device)
    for name in ins:
        Y = torch.stack([y.patch_field(name).value for y in s.Y], dim=1)
        supplied |= ((Y > 0) & (fluxes[name]["phi"][:, None] < 0)).any(dim=0)
    comp = torch.as_tensor(s.gas.composition, device=s.mesh.device)
    present = (supplied[:, None] & (comp > 0)).any(dim=0).tolist()
    return {el for el, active in zip(s.gas.element_names, present) if active}


@torch.no_grad()
def inspect_result(result, tol, previous=None):
    """流束の高価な事後計算を、元素とエネルギーで共有する。"""
    s, report = result.solver, result.convergence
    checks, data = report.checks, report.balances
    Y = _ranges(s, report, tol)
    if any(c.value is not None and not math.isfinite(c.value) for c in checks.values()):
        for key in ("mass", "elements", "energy"):
            checks[key] = Check(None, None, "nonfinite fields")
        return
    inventory = balance._inventory(s, s.p.internal, s.T.internal, Y)
    data["inventory"] = inventory
    del Y
    dt = None
    delta = {}
    if report.mode in ("transient", "step"):
        dt = float(s.dt)
        if previous is not None:
            p, T, fields = previous
            old = balance._inventory(s, p, T, torch.stack(fields, dim=1))
            delta = {k: v - old[k] for k, v in inventory.items()}
            data["inventory_change"] = delta
    checks["inventory"] = Check(0. if all(math.isfinite(x) for x in inventory.values()) else math.inf,
                                0., "finite gas inventory")
    mass = data["mass"] = result.mass_balance()
    supply = -sum(min(0., mass[p.name]) for p in s.mesh.fv_patches if p.size and not p.is_wall)
    checks["mass"] = _balance_check(mass["net"], supply, tol.mass, "no inflow", delta.get("mass"),
                                    dt, "kg", tol.transient_mass)
    elements = hasattr(s.gas, "element_names") and hasattr(s.gas, "composition")
    if elements or s.pm.energy_equation:
        fluxes = balance.patch_fluxes(s)
        if dt is None:
            net = sum(float(f["species"].sum()) for f in fluxes.values())
            data["species_mass_net"] = net
            checks["species_mass"] = _balance_check(net, supply, tol.mass, "no inflow", None, None, "kg", None)
    if elements:
        data["elements"] = balance._elements(s, fluxes)
        # 固定入口に含まれない元素の微小な逆拡散を分母にしない。
        supplied = _supplied_elements(s, fluxes)
        for el, row in data["elements"].items():
            inflow = row["in"] if el in supplied else 0.
            checks[f"element.{el}"] = _balance_check(row["imbalance"], inflow, tol.element,
                                                      "no element inflow", delta.get(el), dt, "kmol",
                                                      tol.transient_element)
    else:
        checks["elements"] = Check(None, None, "no elemental composition")
    if s.pm.energy_equation:
        e = data["energy"] = balance._energy(s, fluxes)
        checks["energy"] = _balance_check(e["imbalance"], e["heat_release"], tol.energy,
                                          "zero heat release", delta.get("enthalpy"), dt, "J",
                                          tol.transient_energy)
    else:
        checks["energy"] = Check(None, None, "energy equation off")
