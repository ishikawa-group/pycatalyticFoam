"""気相の解析微分。反応器・機構ごとに添字だけ準備し、速度と微分は毎回更新する。"""

from __future__ import annotations

import math
from copy import copy

import torch

from .constants import LN_10, P_ATM, R_J_KMOL
from .gas import GasKinetics, GasMechanism, NasaThermo
from .ode import batched_jacobian


class _Products:
    """質量作用則の積と、各因子の化学種についての偏微分。ゼロでも濃度で割らない。"""

    def __init__(self, products):
        self.p = products
        self.quadratic = bool((products.is1 | products.is2).all())
        if self.quadratic:
            offset = products.is2.long() * (products.n_species + 1)
            self.slots = (products.index + offset).T.contiguous().unbind()
        else:
            self.smooth = bool(products.smooth.any())
            self.general = bool(products.general.any())

    def _factors(self, c):
        p = self.p
        one = torch.ones_like(c[:, :1])
        if self.quadratic:
            table = torch.cat((c, one, c * c), dim=1)
            deriv = torch.cat((torch.ones_like(c), one, 2 * c), dim=1)
            return [(table.index_select(1, i), deriv.index_select(1, i)) for i in self.slots]

        x = torch.cat((c, one), dim=1)[:, p.index]
        v = torch.where(p.is1, x, torch.where(p.is2, x * x, x * x * x))
        dv = torch.where(p.is1, 1.0, torch.where(p.is2, 2 * x, 3 * x * x))
        a = p.order
        if self.general:
            base = torch.where(p.general, x.clamp_min(0.0), 1.0)
            v = torch.where(p.general, base**a, v)
            dv = torch.where(p.general, (x >= 0) * a * base ** (a - 1), dv)
        if self.smooth:
            # ConcentrationProducts の平滑化も微分する。clamp の境界は右微分。
            h = 1.5 * math.log(p.ALFA / (1 - p.ALFA))
            k = 2 * math.log((1 - p.ALFA) / p.ALFA) / p.C_STAR
            u = torch.where(p.smooth, x, 1.0)
            th = torch.tanh(k * u + h)
            m, dm = (th + 1) / 2, k * (1 - th * th) / 2
            raw = u + m / p.DELTA
            base = raw.clamp_min(1e-300)
            db = (raw >= 1e-300) * (1 + dm / p.DELTA)
            slope = p.C_STAR ** (a - 1)
            v = torch.where(p.smooth, m * base**a + (1 - m) * slope * u, v)
            dv = torch.where(
                p.smooth, dm * (base**a - slope * u) + m * a * base ** (a - 1) * db + (1 - m) * slope, dv
            )
        return list(zip(v.unbind(-1), dv.unbind(-1)))

    def __call__(self, c):
        factors = self._factors(c)
        prod, first = factors[0]
        partials = [first]
        for v, dv in factors[1:]:
            partials = [d * v for d in partials] + [prod * dv]
            prod = prod * v
        return prod, partials


def _broadening(fo, troe, sri, t, pr):
    """F, ∂lnF/∂T (Pr 固定), ∂lnF/∂lnPr (T 固定)。Pr=0 では実装の定数枝を使う。"""
    F = torch.ones_like(pr)
    dT = slope = torch.zeros_like(pr)
    logp = torch.log10(pr.clamp_min(1e-300))
    if troe is not None:
        b, c = torch.where(troe, fo.b, 1.0), torch.where(troe, fo.c, 1.0)
        f1, f2 = (1 - fo.a) * torch.exp(-t / b), fo.a * torch.exp(-t / c)
        f3 = torch.where(fo.d != 0, torch.exp(-fo.d / t), 0.0)
        fc = f1 + f2 + f3
        L = torch.log10(fc.clamp_min(1e-300))
        dlog = torch.where(fc >= 1e-300, (-f1 / b - f2 / c + f3 * fo.d / t**2) / fc, 0.0)
        x = logp + (-0.4 - 0.67 * L)
        n = 0.75 - 1.27 * L
        a = n - 0.14 * x
        # H = a²/(a²+x²) と書くと a=0 でも極限の微分を取れる。
        den = a * a + x * x
        g = 2 * a * x / den**2
        large = pr > 1e-32
        H = torch.where(large, 1 / (1 + (x / a) ** 2), 1 / (1 + (1 / 0.14) ** 2))
        dH_dL = torch.where(large, g * (0.67 * n - 1.27 * x), 0.0)
        F = torch.where(troe, 10.0 ** (L * H), F)
        dT = torch.where(troe, (H + L * dH_dL) * dlog, dT)
        slope = torch.where(troe & large, -L * g * n, slope)
    if sri is not None:
        c = torch.where(sri, fo.c, 1.0)
        f1, f2 = fo.a * torch.exp(-fo.b / t), torch.exp(-t / c)
        fc = f1 + f2
        X = 1 / (1 + logp**2)
        F = torch.where(sri, fc**X * fo.d * t**fo.e, F)
        dT = torch.where(sri, X * (f1 * fo.b / t**2 - f2 / c) / fc + fo.e / t, dT)
        slope = torch.where(sri & (pr >= 1e-300), -2 * logp * X**2 * torch.log(fc) / LN_10, slope)
    return F, dT, slope


class GasDerivatives:
    """気相生成速度と濃度・温度の偏微分。機構は初期化後に変更しない。"""

    def __init__(self, gas):
        self.gas = gas
        k = gas.kinetics
        if (
            type(gas) is not GasMechanism
            or type(gas.thermo) is not NasaThermo
            or (k is not None and type(k) is not GasKinetics)
        ):
            raise NotImplementedError("analytic supports GasKinetics and NASA7 only")
        if gas.mw.dtype != torch.float64:
            raise NotImplementedError("analytic requires a float64 mechanism")
        if k is None or k.n_reactions == 0:
            return
        self.forward = _Products(k.products_forward)
        self.reverse = _Products(k.products_reverse) if bool(k.reversible.any()) else None
        self.explicit = bool(k.explicit_reversible.any())
        # (反応, 種) に正逆各 1 つまである偏微分を同じ位置に対応させる。
        # 添字 0 は偏微分なし。重複添字への並列加算を避ける。
        n, nr = gas.n_species, k.n_reactions

        def positions(products):
            idx = products.index.T
            rows = torch.arange(nr, device=idx.device).expand_as(idx)
            valid = idx < n
            pos = idx.new_zeros(nr, n)
            pos[rows[valid], idx[valid]] = (torch.arange(idx.numel(), device=idx.device).view_as(idx) + 1)[
                valid
            ]
            return pos.flatten()

        f, r = positions(k.products_forward), positions(k.products_reverse)
        self.entries = torch.nonzero((f + r) > 0).flatten()
        self.f_slots, self.r_slots = f[self.entries], r[self.entries]
        self.colliders = k.thirdbody_reaction
        self.eff = 1 + k.thirdbody_eff_minus_one
        fo = k.falloff
        if fo is not None:
            if set(fo.kind) - {"troe", "sri", "lindemann"}:
                raise NotImplementedError(f"unsupported falloff type: {fo.kind}")
            self.troe, self.sri = (
                torch.tensor([v == name for v in fo.kind], device=k.lnA.device) if name in fo.kind else None
                for name in ("troe", "sri")
            )
            self.single = fo.single_species >= 0
            self.species = fo.single_species.clamp_min(0)
            single_eff = torch.arange(n, device=k.lnA.device) == self.species[:, None]
            eff = torch.where(self.single[:, None], single_eff, 1 + fo.eff_minus_one)
            self.colliders = torch.cat((self.colliders, fo.reaction))
            self.eff = torch.cat((self.eff, eff))
        self.nu_m = k.nu_net.index_select(1, self.colliders)

    def _constants(self, T, c):
        """k, 修正後の k*, ∂k*/∂T, 第三体を持つ反応だけの ∂k*/∂M, ∂ln|k|/∂T。"""
        k = self.gas.kinetics
        t = T[:, None]
        base = k.rate_constants(T)
        alpha = (k.beta + k.e_over_r / t) / t
        value, dt = base.clone(), base * alpha
        total = c.sum(dim=1, keepdim=True)
        tb = k.thirdbody_reaction
        dm = base.index_select(1, tb)
        if tb.numel():
            M = total + c @ k.thirdbody_eff_minus_one.T
            value.index_copy_(1, tb, dm * M)
            dt.index_copy_(1, tb, dt.index_select(1, tb) * M)
        fo = k.falloff
        if fo is not None:
            j = fo.reaction
            low = base.index_select(1, j)
            high = torch.exp(fo.lnA_inf + fo.beta_inf * torch.log(t) - fo.e_over_r_inf / t)
            M = torch.where(
                self.single, c.index_select(1, self.species) + 1e-16, total + c @ fo.eff_minus_one.T
            )
            pr = low * M / high
            F, dT, slope = _broadening(fo, self.troe, self.sri, t, pr)
            # 保持する値は RHS の演算順。微分は M で割らない形に整理。
            mod = low * (high * (pr / (1 + pr)) * F / low)
            value.index_copy_(1, j, mod)
            a_inf = (fo.beta_inf + fo.e_over_r_inf / t) / t
            s = 1 / (1 + pr) + slope
            dt.index_copy_(1, j, mod * (a_inf + dT + (alpha.index_select(1, j) - a_inf) * s))
            dm = torch.cat((dm, low * F / (1 + pr) * s), dim=1)
        return base, value, dt, dm, alpha

    def _inverse(self, t, base, alpha):
        gas, k = self.gas, self.gas.kinetics
        dh = gas.thermo.h_over_RT(t[:, 0]) @ k.nu_net
        ds = gas.thermo.s_over_R(t[:, 0]) @ k.nu_net
        inv = torch.exp(-ds + dh - torch.log(P_ATM / (R_J_KMOL * t)) * k.change_of_moles)
        ratio = torch.where(k.thermo_reversible, inv, 0.0)
        dlog = (k.change_of_moles - dh) / t
        if self.explicit:
            explicit = torch.exp(k.lnA_rev + k.beta_rev * torch.log(t) - k.e_over_r_rev / t) / base
            ratio = torch.where(k.explicit_reversible, explicit, ratio)
            dlog = torch.where(k.explicit_reversible, (k.beta_rev + k.e_over_r_rev / t) / t - alpha, dlog)
        return ratio, ratio * dlog

    def __call__(self, T, c):
        """(R, ∂R/∂c, ∂R/∂T|c)。p は現行の気相速度式に独立には現れない。"""
        k = self.gas.kinetics
        B, n = c.shape
        if k is None or k.n_reactions == 0:
            return torch.zeros_like(c), c.new_zeros(B, n, n), torch.zeros_like(c)
        base, value, dt, dm, alpha = self._constants(T, c)
        forward, df = self.forward(c)
        zero = c.new_zeros(B, 1)
        dc = torch.cat([zero] + [v * value for v in df], 1).index_select(1, self.f_slots)
        if self.reverse is None:
            net, dr_dt = forward, forward * dt
        else:
            reverse, dr = self.reverse(c)
            ratio, derivative = self._inverse(T[:, None], base, alpha)
            net = forward - reverse * ratio
            dr_dt = net * dt - value * (reverse * derivative)
            dc = dc - torch.cat([zero] + [v * ratio * value for v in dr], 1).index_select(1, self.r_slots)
        # 反応の濃度偏微分を一度だけ展開する。第三体の密な寄与は別の小行列積。
        rates = c.new_zeros(B, k.n_reactions * n)
        rates.index_copy_(1, self.entries, dc)
        dR_dc = k.nu_net @ rates.view(B, k.n_reactions, n)
        if self.colliders.numel():
            dr_dm = net.index_select(1, self.colliders) * dm
            dR_dc = dR_dc + (self.nu_m * dr_dm[:, None, :]) @ self.eff
        return (net * value) @ k.nu_net.T, dR_dc, dr_dt @ k.nu_net.T


def _capacity(gas, T, X, Y, mw_mix, wall, cv):
    """質量あたり熱容量とその Y, T 微分。壁では未正規化 Y に対する分母も変わる。"""
    cp = gas.cp_molar_species(T)
    a = gas.thermo._select(T)
    t = T[:, None]
    dcp = R_J_KMOL * (a[..., 1] + t * (2 * a[..., 2] + t * (3 * a[..., 3] + t * 4 * a[..., 4])))
    mw = (X * gas.mw).sum(1) if wall else mw_mix
    C = (X * cp).sum(1) / mw
    dY = cp / gas.mw
    if wall:
        dY = (dY - C[:, None]) / Y.sum(1, keepdim=True)
    if cv:
        C = C - R_J_KMOL / mw_mix
        dY = dY - R_J_KMOL / gas.mw
    return C, dY, (X * dcp).sum(1) / mw


class AnalyticJacobian:
    """反応器の気相項を解析微分し、壁では表面項だけの前進 AD を加える。"""

    def __init__(self, reactor):
        from .reactors import HeterogeneousBatchReactor, HomogeneousBatchReactor

        if type(reactor) not in (HomogeneousBatchReactor, HeterogeneousBatchReactor):
            raise TypeError("analytic requires a pyopensmoke batch reactor")
        self.r = reactor
        self.wall = isinstance(reactor, HeterogeneousBatchReactor)
        self.surface = None
        if self.wall:
            self.surface = copy(reactor)
            self.surface.homogeneous_reactions = False
        gas = reactor.mech.gas
        self.gas_rates = GasDerivatives(gas)
        # 気相の主な作業領域は B × 反応数 × 種数。壁では表面の全列 AD も行う。
        nr = gas.kinetics.n_reactions if gas.kinetics is not None else 0
        work = max(1, nr * gas.n_species, reactor.n_equations**2)
        if self.wall:
            work = max(work, 8 * reactor.n_equations * reactor.mech.surface.kinetics.n_reactions)
        self.size = max(1, 2**28 // work)

    def __call__(self, t, y, *params):
        """各セルの ∂rhs/∂y。分割が必要なときはパラメータも同じセルで切り出す。"""
        while True:
            try:
                if len(y) <= self.size:
                    return self._block(t, y, *params)
                result = y.new_empty(len(y), y.shape[1], y.shape[1])
                for i in range(0, len(y), self.size):
                    s = slice(i, i + self.size)
                    result[s] = self._block(t[s], y[s], *(v[s] for v in params))
                return result
            except torch.cuda.OutOfMemoryError:
                if self.size == 1:
                    raise
                self.size = max(1, min(len(y), self.size) // 2)
                result = None

    def _block(self, t, y, *params):
        r, gas = self.r, self.r.mech.gas
        n = r.ng
        if self.wall:
            J = batched_jacobian(lambda tt, yy: self.surface.rhs(tt, yy, *params), t, y, "vmap")
            if not r.homogeneous_reactions:
                return J
        else:
            J = y.new_zeros(len(y), n + 1, n + 1)
        if gas.kinetics is None or gas.kinetics.n_reactions == 0:
            return J

        Y, T = y[:, :n], y[:, -1]
        if r.check_mass_fractions:
            # Y=0 は微分不能。既存の PyTorch が clamp_min に使う境界規約を取得する。
            # 各成分が独立なので方向は 1 本だけでよい。
            Y, active = torch.func.jvp(lambda v: v.clamp_min(0.0), (Y,), (torch.ones_like(Y),))
        X, mw = gas.mole_fractions_from_mass(Y)
        # 気相の寄与がある列は Y, (壁の m), T のみ。
        width = n + int(self.wall) + 1
        dlogrho = y.new_zeros(len(y), width)
        if r.constant_pressure:
            total = params[0] / (R_J_KMOL * T)
            rho = total * mw
            dlogrho[:, :n] = -mw[:, None] / gas.mw
            dlogrho[:, -1] = -1 / T
        else:
            rho = params[0]
            if self.wall:
                mass = y[:, n].clamp_min(0.0) if r.check_mass_fractions else y[:, n]
                rho = mass / params[0]
                dlogrho[:, n] = 1 / mass
            total = rho / mw
        c = total[:, None] * X
        R, dc, dt = self.gas_rates(T, c)
        # dc_i = ρ/M_i dY_i + c_i dlnρ。組成正規化から来る密な項は外積 1 個。
        dR = (dc @ c.unsqueeze(-1)) * dlogrho[:, None, :]
        dR[:, :, :n] += dc * (rho[:, None] / gas.mw)[:, None, :]
        dR[:, :, -1] += dt
        if r.check_mass_fractions:
            dR[:, :, :n] *= active[:, None, :]
            dlogrho[:, :n] *= active
        factor = gas.mw / rho[:, None]
        dY = (dR - R[:, :, None] * dlogrho[:, None, :]) * factor[:, :, None]
        J[:, :n, : width - 1] += dY[:, :, :-1]
        J[:, :n, -1] += dY[:, :, -1]
        if r.energy:
            cv = not r.constant_pressure
            C, dC_y, dC_t = _capacity(gas, T, X, Y, mw, self.wall, cv)
            h = gas.h_molar_species(T)
            cp = gas.cp_molar_species(T)
            if cv:
                h = h - R_J_KMOL * T[:, None]
                cp = cp - R_J_KMOL
            q = -(R * h).sum(1)
            dq = -(h[:, None, :] @ dR).squeeze(1)
            dq[:, -1] -= (R * cp).sum(1)
            if r.check_mass_fractions:
                dC_y *= active
            # dln(ρC) = dlnρ + dC/C
            dlogrho[:, :n] += dC_y / C[:, None]
            dlogrho[:, -1] += dC_t / C
            dtemp = (dq - q[:, None] * dlogrho) / (rho * C)[:, None]
            J[:, -1, : width - 1] += dtemp[:, :-1]
            J[:, -1, -1] += dtemp[:, -1]
        return J
