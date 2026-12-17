"""上流 LIB_DFN・LIB_NP の等温電池を、同じ有限体積式の連立 Newton 法で進める。

電子電位（集電端の電位を含む）、電解質電位、細孔の濃度、界面電流密度を未知数とする。
小格子用の密行列。面の向きは owner から neighbour、電極反応は酸化が正。
"""

from __future__ import annotations

import math

import torch

from pyopenfoam import fvm
from pyopenfoam.fields import make_field
from pyopenfuelcell.potential import _harmonic_face_values

from .model import AREA_DENSITY, C_MAX, F_CONST, FRACTION, J_REF, R_GAS, OpenCircuit, Particles, meshes


def _conductance(mesh, coefficient):
    """直交格子の内部面の係数 Γ_f |S|/d。外周は絶縁、集電端だけ別途接続する。"""
    field = make_field("phi", mesh, 0)
    return fvm.laplacian(_harmonic_face_values(mesh, coefficient), field).upper


def _electronic(mesh, name, sigma):
    """等電位端子を最後の 1 自由度として加え、全境界面の電流をそこに集める。"""
    eye = torch.eye(mesh.n_cells + 1, device=mesh.device, dtype=mesh.dtype)
    patch = mesh.patch(name)
    internal = eye[mesh.own_int] - eye[mesh.neighbour]
    terminal = eye[patch.face_cells] - eye[-1]
    g = _conductance(mesh, torch.full_like(mesh.V, sigma))
    gb = sigma * mesh.magSf[patch.slice] * mesh.delta_coeffs[patch.slice]
    return internal.T @ (g[:, None] * internal) + terminal.T @ (gb[:, None] * terminal)


class LithiumIonBattery:
    """定電流で放電する等温電池。既定は上流の 29×1×1 セル、1 s 刻み。

    LithiumIonBattery("LIB_NP", device="cuda").run(240) は各時刻の収支を返す。
    current_density [A/m²] は正極集電端の外向き電流密度（負で充電）。
    2 次元は z 両面を empty とし、断面積は 3 次元と同じ 1 cm²。
    cs [mol/m³] は負極・正極の活物質セル順、各行は球の中心から表面へ並ぶ。
    ce と phi_e は salt のセル順、i_phi は内部面順の電流 [A]。
    """

    def __init__(
        self,
        case="LIB_DFN",
        *,
        dimension=3,
        ny=1,
        nz=1,
        device="cpu",
        current_density=None,
        dt=1.0,
        n_radial=12,
        temperature=298.15,
    ):
        if case not in ("LIB_DFN", "LIB_NP"):
            raise ValueError("case は LIB_DFN または LIB_NP")
        if not (dt > 0 and temperature > 0 and n_radial >= 2):
            raise ValueError("正の時間刻み・温度と 2 層以上の球殻が必要")
        self.case = case
        self.dt = dt
        self.temperature = temperature
        self.rtf = R_GAS * temperature / F_CONST
        self.c_ref = 1000.0 if case == "LIB_DFN" else 10.0
        default_current = 10.0 if case == "LIB_DFN" else 0.1
        self.current_density = default_current if current_density is None else current_density
        if not all(map(math.isfinite, (dt, temperature, self.current_density))):
            raise ValueError("時間刻み・温度・電流密度には有限値が必要")
        self.mesh, self.solids, self.salt = meshes(dimension, ny, nz, device)
        self.particles = Particles(n_radial, dt, device)
        self.ocv = OpenCircuit(self.salt.V)
        self.steps = 0
        self._setup()

    def _setup(self):
        neg, pos = self.solids
        m = self.salt
        self.active = torch.cat([m.cell_zones["negative"], m.cell_zones["positive"]])
        self.area = AREA_DENSITY * m.V[self.active]
        self.scale = J_REF * self.area.sum()
        self.c_max = m.V.new_tensor(C_MAX).repeat_interleave(len(self.active) // 2)
        initial = m.V.new_tensor([24000, 15000]).repeat_interleave(len(self.active) // 2)
        self.cs = initial[:, None].repeat(1, len(self.particles.weights))
        # 各電子領域では集電端を最後に置く。反応セルと電解質の順番は主格子と共通。
        self._sizes = (neg.n_cells + 1, pos.n_cells + 1, m.n_cells, m.n_cells, len(self.active))
        self._x = m.V.new_zeros(sum(self._sizes))
        pn, pp, _, ce, _ = self._x.split(self._sizes)
        pn.fill_(0.09)
        pp.fill_(4.1)
        ce.fill_(self.c_ref)
        self._solid = torch.block_diag(_electronic(neg, "negative", 100), _electronic(pos, "positive", 10))
        self._reacting = torch.cat([neg.cell_zones["negative"], len(pn) + pos.cell_zones["positive"]])
        self._ends = m.owner.new_tensor([len(pn) - 1, len(pn) + len(pp) - 1])
        self._outward = (
            pn.new_tensor([-1, 1]) * self.current_density * neg.magSf[neg.patch("negative").slice].sum()
        )
        # 各未知量の選択行列。面差とその転置で面流束・セル積算を対にする。
        ns = len(pn) + len(pp)
        eye = torch.eye(len(self._x), dtype=m.dtype, device=m.device)
        ds, self._dp, self._dc, self._dj = eye.split((ns, *self._sizes[2:]))
        self._deta = ds[self._reacting] - self._dp[self.active]
        dtotal = self.area[:, None] * self._dj
        self._dsolid = self._solid @ ds
        self._dsolid[self._reacting] += dtotal
        self._dsource = torch.zeros_like(self._dp)
        self._dsource[self.active] = dtotal
        cell = torch.eye(m.n_cells, dtype=m.dtype, device=m.device)
        self._diff = cell[m.own_int] - cell[m.neighbour]
        self._grad_phi = self._diff @ self._dp
        self._grad_c = self._diff @ self._dc
        self.porosity = torch.full_like(m.V, 0.3)
        self.porosity[m.cell_zones["separator"]] = 0.5
        self._g = _conductance(m, self.porosity**1.5)
        self._storage = self.porosity * m.V / self.dt
        self.i_phi = torch.zeros_like(self._g)
        self.molar_flux = torch.zeros_like(self._g)
        self.cs_surface = self.cs[:, -1].clone()
        self.iterations = 0

    @property
    def phi_s(self):
        """各電子領域のセル電位 [V]。集電体を含む。"""
        neg, pos, *_ = self._x.split(self._sizes)
        return neg[:-1], pos[:-1]

    @property
    def phi_e(self):
        return self._x.split(self._sizes)[2]

    @property
    def ce(self):
        return self._x.split(self._sizes)[3]

    @property
    def j_f(self):
        """活物質の表面電流密度 [A/m²]。"""
        return self._x.split(self._sizes)[4]

    @property
    def voltage(self):
        neg, pos, *_ = self._x.split(self._sizes)
        return pos[-1] - neg[-1]

    @property
    def cs_average(self):
        """各活物質セルの粒子内体積平均濃度 [mol/m³]。"""
        return self.cs @ self.particles.weights

    @property
    def j_volume(self):
        """電解質の体積当たりの反応電流 [A/m³]。セパレータでは 0。"""
        return (self._dsource @ self._x) / self.salt.V

    def _reaction(self, solid, phi, c, j, free):
        """BV の電流と全未知数に対する微分。球殻の表面濃度は j の一次式。"""
        theta = (free[:, -1] + self.particles.surface_response * j) / self.c_max
        u, du = self.ocv(theta)
        conc = c[self.active]
        eta = solid[self._reacting] - phi[self.active] - u
        dtheta = (self.particles.surface_response / self.c_max)[:, None] * self._dj
        dlogc = self._dc[self.active] / conc[:, None]
        deta = self._deta - du[:, None] * dtheta
        if self.case == "LIB_NP":
            eta = eta - self.rtf * torch.log(conc / self.c_ref)
            deta = deta - self.rtf * dlogc
        j0 = 2 * J_REF * torch.sqrt(conc / self.c_ref * theta * (1 - theta))
        dlogj0 = 0.5 * (dlogc + (1 / theta - 1 / (1 - theta))[:, None] * dtheta)
        arg = eta / (2 * self.rtf)
        bv = 2 * j0 * torch.sinh(arg)
        dbv = bv[:, None] * dlogj0 + (j0 * torch.cosh(arg) / self.rtf)[:, None] * deta
        return bv, dbv

    def _ion_flux(self, phi_jump, c, z, diffusion):
        """各イオンの拡散と泳動 [mol/s]。泳動の上流側は電荷の符号によって異なる。"""
        drift = z * phi_jump / self.rtf
        upwind = torch.where(drift > 0, self.salt.own_int, self.salt.neighbour)
        g = diffusion * self._g
        flux = g * (self._diff @ c + drift * c[upwind])
        derivative = self._grad_c + drift[:, None] * self._dc[upwind]
        derivative = derivative + (z * c[upwind] / self.rtf)[:, None] * self._grad_phi
        return flux, g[:, None] * derivative

    def _transport(self, phi, c):
        """面の電流 [A]、塩または Li⁺ 流束 [mol/s]、各微分と反応源の係数。"""
        jump = self._diff @ phi
        if self.case == "LIB_DFN":
            # κ = 1 S/m、t+ = 0.4。理想溶液の拡散電位には log(c) の面差を使う。
            factor = 1 - 0.4
            alpha = 2 * factor * self.rtf
            current = self._g * (jump - alpha * (self._diff @ c.log()))
            di = self._g[:, None] * (self._grad_phi - alpha * (self._diff @ (self._dc / c[:, None])))
            g = 2e-10 * self._g
            return current, di, g * (self._diff @ c), g[:, None] * self._grad_c, factor
        # Li⁺ と PF₆⁻ の 1:1 塩に限る。電気的中性から両者の濃度は等しい。
        li, dli = self._ion_flux(jump, c, 1, 1.5e-10)
        pf6, dpf6 = self._ion_flux(jump, c, -1, 2.5e-10)
        return F_CONST * (li - pf6), F_CONST * (dli - dpf6), li, dli, 1.0

    def _equations(self, x, free):
        """各行は電子・イオンの電荷 [A]、細孔の収支 [mol/s]、BV [A/m²]。"""
        neg, pos, phi, c, j = x.split(self._sizes)
        # 端子電位を引いてから積を取り、高伝導率の集電体での桁落ちを減らす。
        solid = self._solid @ torch.cat([neg - neg[-1], pos - pos[-1]])
        solid[self._reacting] += self.area * j
        solid[self._ends] += self._outward
        current, di, flux, dn, factor = self._transport(phi, c)
        source = self._dsource @ x
        charge = self._diff.T @ current - source
        dcharge = self._diff.T @ di - self._dsource
        mass = self._storage * (c - self.ce) + self._diff.T @ flux - factor * source / F_CONST
        dmass = self._storage[:, None] * self._dc + self._diff.T @ dn - factor * self._dsource / F_CONST
        bv, dbv = self._reaction(torch.cat([neg, pos]), phi, c, j, free)
        # 基準セルの式は総電流の収支に従属する。収束判定にはこのセルの残差も含める。
        residual = torch.cat([solid, phi[:1], charge[1:], mass, j - bv])
        jacobian = torch.cat([self._dsolid, self._dp[:1], dcharge[1:], dmass, self._dj - dbv])
        errors = torch.stack(
            [
                solid.abs().max() / self.scale,
                (charge / self.salt.V).abs().max() * self.salt.V.sum() / self.scale,
                mass.abs().max() * F_CONST / self.scale,
                (j - bv).abs().max() / J_REF,
            ]
        )
        return residual, jacobian, errors.max(), current, flux

    def step(self):
        """1 ステップ進め、時刻 [s]・電圧 [V]・電流 [A]・Li 量 [mol] を返す。"""
        free = self.cs @ self.particles.euler
        x = self._x
        for iteration in range(1, 21):
            residual, jacobian, error, current, flux = self._equations(x, free)
            error = float(error)
            if error < 1e-10:
                break
            if not math.isfinite(error):
                raise RuntimeError("電池の状態が計算可能な範囲を外れた")
            x = x - torch.linalg.solve(jacobian, residual)
        else:
            raise RuntimeError(f"電池の連成計算が未収束（残差 {error:.3g}）")
        self._x = x
        self.cs = free + self.j_f[:, None] * self.particles.response
        self.cs_surface = free[:, -1] + self.j_f * self.particles.surface_response
        self.i_phi = current
        self.molar_flux = flux
        self.steps += 1
        self.iterations = iteration
        self.error = error
        return self.report()

    def report(self):
        """集電端の外向き電流と反応電流を独立に集計する。"""
        neg, pos, *_ = self._x.split(self._sizes)
        terminal = -(self._solid @ torch.cat([neg - neg[-1], pos - pos[-1]]))[self._ends]
        reaction = (self.area * self.j_f).view(2, -1).sum(1)
        lithium = FRACTION * self.salt.V[self.active] * self.cs_average
        stored = lithium.view(2, -1).sum(1)
        salt = (self.porosity * self.salt.V * self.ce).sum()
        values = torch.cat([self.voltage[None], terminal, reaction, stored, salt[None]])
        names = (
            "voltage",
            "Inegative",
            "Ipositive",
            "Jnegative",
            "Jpositive",
            "lithiumNegative",
            "lithiumPositive",
            "lithiumElectrolyte",
        )
        return {"time": self.steps * self.dt, **dict(zip(names, values.tolist()))}

    def run(self, steps=240):
        """現在の状態から指定ステップ分の履歴を返す。"""
        return [self.step() for _ in range(steps)]
