"""定常の気相ヤコビアン。分割幅だけを記憶し、反応速度も微分も毎回計算する。"""

from __future__ import annotations

from copy import copy

import torch

from pyopensmoke.ode import _warn_once, batched_jacobian
from pyopensmoke.reactors import HomogeneousBatchReactor


def _quadratic_products(products):
    """次数 1, 2 の濃度積。二乗を化学種ごとに作り、積の順序と末尾の 1 を保つ。"""
    if not bool((products.is1 | products.is2).all()):
        return products
    index = products.index + products.is2.long() * (products.n_species + 1)
    table = index.T.contiguous()
    slots = table.unbind()

    def evaluate(c):
        values = torch.cat((c, torch.ones_like(c[:, :1]), c * c), dim=1)
        out = values.index_select(1, slots[0])
        for slot in slots[1:]:
            out = out * values.index_select(1, slot)
        return out

    evaluate.slots = table
    return evaluate


def _mass_action_reactor(reactor):
    # 反応機構は壁・非定常と共有している。テンソルは共有したまま気相微分用の参照だけを差し替える。
    r = copy(reactor)
    r.mech = copy(reactor.mech)
    r.mech.gas = copy(reactor.mech.gas)
    k = r.mech.gas.kinetics = copy(reactor.mech.gas.kinetics)
    if k is not None:
        k.products_forward = _quadratic_products(k.products_forward)
        k.products_reverse = _quadratic_products(k.products_reverse)
    return r


def _initial_size(reactor, y, mode):
    """GRI の実測から見積もる初期幅。出力と一時領域の余裕を取り、不足時は呼び出し側で半減する。"""
    batch, n = y.shape
    columns = mode == "columns"
    limit = n if columns else batch
    if mode == "cache" or not y.is_cuda or reactor.mech.gas.kinetics is None:
        return limit
    free, _ = torch.cuda.mem_get_info(y.device)
    free += torch.cuda.memory_reserved(y.device) - torch.cuda.memory_allocated(y.device)
    budget = (free // y.element_size() - batch * n * n) * 3 // 4
    # 1 セル・1 列あたりの反応数幅の一時配列。次数 1, 2 の専用経路では濃度の 3 次元配列を省く。
    arrays = 14 if mode == "mass_action" else 24
    work = arrays * max(1, reactor.mech.gas.kinetics.n_reactions) * (batch if columns else n)
    size = min(limit, max(2, budget // work))
    # 分割時は前回の J が残る次反復にも余裕を持たせる。全行が収まる壁や小格子は分割しない。
    if mode == "mass_action" and size < limit:
        size = max(2, size // 2)
    return size


def _species_evaluator(reactor, y):
    """全列 vmap を置き換えられる反応器に限る。反応番号表だけをコピー側に保持する。"""
    if (type(reactor) is not HomogeneousBatchReactor or not y.is_cuda or y.dtype != torch.float64
            or not reactor.constant_pressure or not reactor.energy or y.requires_grad):
        return _all_columns
    kin = reactor.mech.gas.kinetics
    if (kin is None or kin.falloff is None or not kin.thirdbody_reaction.numel()
            or not hasattr(kin.products_forward, "slots") or not hasattr(kin.products_reverse, "slots")
            or not bool(kin.reversible.any())):
        return _all_columns
    ids = torch.cat((kin.thirdbody_reaction, kin.falloff.reaction))
    if ids.unique().numel() != ids.numel():  # 1 反応あたり 1 種類の補正だけ扱う
        return _all_columns
    try:
        from ._rate_jvp import tangent
    except ImportError:
        return _all_columns
    mapping = ids.new_full((kin.n_reactions,), -1)
    mapping.index_copy_(0, ids, torch.arange(len(ids), device=ids.device))

    def evaluate(rhs, t, y, params):
        # 小さいブロックで温度列を単独にすると行列積の丸めが変わる（H100 の 2・12 行で確認）。
        # 分割の端数もここで判定する。上限は末尾の余りを含めてカーネルの添字が 32 ビットに収まる条件。
        if len(y) < 64 or y.numel() * max(kin.n_reactions, y.shape[1]) >= 2**31 - 256:
            return _all_columns(rhs, t, y, params)
        return _species_columns(reactor, t, y, params, mapping, tangent)

    return evaluate


def _species_columns(r, t, y, params, mapping, tangent):
    """温度を固定した組成の各列。生成速度の前後は元の右辺を自動微分する。"""
    Y, T = y[:, :-1], y[:, -1]
    gas = r.mech.gas
    kin = gas.kinetics
    k = kin.rate_constants(T)
    eye = torch.eye(y.shape[1], dtype=y.dtype, device=y.device)

    def inputs(composition):
        X, mw, rho, _, c = r._concentrations(composition, T, *params)
        return X, mw, rho, c, *kin._modifiers(T, c, k)

    def column(v):
        return torch.func.jvp(inputs, (Y,), (v.expand_as(Y),))

    # 値は全列共通。組成に依存する係数の微分だけを方向ごとに作る。
    values, dots = torch.func.vmap(column, out_dims=(None, 0))(eye[:-1, :-1])
    X, mw, rho, c, third, falloff = values
    km = kin._apply_modifiers(k, third, falloff)
    dx, dw, drho, dc, dtb, dfo = dots
    dmod = torch.cat((dtb, dfo), dim=2)
    ratio = kin._reverse_factor(T, k, gas.thermo.h_over_RT(T), gas.thermo.s_over_R(T))
    forward = kin.products_forward(c)
    reverse = torch.where(kin.reversible, kin.products_reverse(c) * ratio, torch.zeros_like(forward))
    net = forward - reverse
    rates = (net * km) @ kin.nu_net.T
    # 正味の反応速度の微分までを融合し、化学量論の行列積は同じ順序で評価する。
    dr = tangent(c, dc, kin.products_forward.slots, kin.products_reverse.slots, kin.reversible,
                 ratio, km, dmod, net, k, mapping)

    def finish(x, w, density, production):
        return r._derivatives(x, w, density, T, production)

    def outputs(*vectors):
        return torch.func.jvp(finish, (X, mw, rho, rates), vectors)[1]

    species = torch.func.vmap(outputs)(dx, dw, drho, dr @ kin.nu_net.T)
    # 温度列は全依存関係を残して通常の前進微分で求める。
    thermal = torch.func.jvp(lambda yy: r.rhs(t, yy, *params), (y,), (eye[-1].expand_as(y),))[1]
    return torch.cat((species, thermal[None])).permute(1, 2, 0)


def _all_columns(rhs, t, y, params):
    return batched_jacobian(lambda tt, yy: rhs(tt, yy, *params), t, y, "vmap")


def _cells(rhs, t, y, params, size, evaluate=_all_columns):
    if size >= len(y):
        return evaluate(rhs, t, y, params)
    J = y.new_empty((len(y), y.shape[1], y.shape[1]))
    for i in range(0, len(y), size):
        # 末尾 1 行だけだと行列積が行列ベクトル積に変わり得る。直前の 1 行と一緒に評価する。
        rows = slice(min(i, len(y) - 2), i + size)
        part = tuple(p[rows] for p in params)
        J[rows] = evaluate(rhs, t[rows], y[rows], part)
    return J


class GasJacobian:
    """1 回の solve_steady 内で同じ反応器・形・デバイス・精度の成功幅を再利用する。"""

    def __init__(self, mode, *, species_jvp=False):
        if mode not in ("auto", "cache", "cells", "columns", "mass_action", "analytic"):
            raise ValueError(f"unknown gas_jacobian: {mode}")
        self.species_jvp = species_jvp
        self.mode = mode
        self.key = None

    def __call__(self, reactor, t, y, *params):
        def rhs(tt, yy):
            return reactor.rhs(tt, yy, *params)

        if self.mode == "auto":
            return batched_jacobian(rhs, t, y)
        key = (reactor, y.shape, y.device, y.dtype, y.requires_grad)
        if self.mode == "analytic":
            if key != self.key:
                from pyopensmoke.analytic import AnalyticJacobian

                self.analytic = AnalyticJacobian(reactor)
                self.key = key
            result = self.analytic(t, y, *params)
            self.size = min(len(y), self.analytic.size)
            return result
        if key != self.key:
            current = _mass_action_reactor(reactor) if self.mode == "mass_action" else reactor
            self.rhs = current.rhs
            self.evaluate = _all_columns
            if self.species_jvp and self.mode == "mass_action":
                self.evaluate = _species_evaluator(current, y)
            self.size = _initial_size(reactor, y, self.mode)
            self.key = key
        while self.size:
            try:
                if self.mode == "columns":
                    return batched_jacobian(rhs, t, y, "vmap", column_chunk_size=self.size)
                return _cells(self.rhs, t, y, params, self.size, self.evaluate)
            except torch.cuda.OutOfMemoryError:
                # except を抜けて一時テンソルへの参照を解放してから再試行する。
                self.size = 0 if self.mode == "cache" or self.size < 4 else self.size // 2
            except RuntimeError as exc:
                if self.evaluate is not _all_columns:
                    self.evaluate = _all_columns
                    _warn_once(f"気相の組成微分が使えないため全列 vmap に戻す: {exc!r}")
                    continue
                _warn_once(f"気相の vmap が使えないため列ごとの jvp に切り替える: {exc!r}")
                break
        return batched_jacobian(rhs, t, y, column_chunk_size=1)
