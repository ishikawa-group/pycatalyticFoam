"""fvMatrix 相当（OpenFOAM ``fvMatrix<Type>``）。

方程式 ``M ψ = source`` を、セル体積を掛けた形（有限体積で積分した形）で持つ：
- ``diag (C,)``・``lower (Fi,)``・``upper (Fi,)``：LDU 係数
- ``source (C[,3])``
- ``internal_coeffs[p] (n_p[,3])``：境界パッチ p から対角への寄与（解くときに対角へ加える）
- ``boundary_coeffs[p] (n_p[,3])``：境界パッチ p から右辺への寄与

符号規約（OpenFOAM と同じ）：
- ``M + su``（場を左辺に加える）→ ``source -= V su``、``M == su`` → ``M - su`` → ``source += V su``
- ``flux()`` は ``upper ψ_N − lower ψ_P``（内部面）と ``internal_coeffs ψ_P − boundary_coeffs``（境界）
"""

from __future__ import annotations

import torch

from .fields import VolField
from .solvers import LduAddressing, SolverPerformance, ldu_matvec, solve_ldu

__all__ = ["FvMatrix"]


class FvMatrix:
    def __init__(self, psi: VolField, diag=None, lower=None, upper=None, source=None,
                 internal_coeffs=None, boundary_coeffs=None):
        m = psi.mesh
        self.psi = psi
        self.mesh = m
        dt, dev = m.dtype, m.device
        nc, ni = m.n_cells, m.n_internal_faces
        ncmpt = psi.ncmpt
        self.diag = diag if diag is not None else torch.zeros(nc, dtype=dt, device=dev)
        self.lower = lower if lower is not None else torch.zeros(ni, dtype=dt, device=dev)
        self.upper = upper if upper is not None else torch.zeros(ni, dtype=dt, device=dev)
        src_shape = (nc,) if ncmpt == 1 else (nc, ncmpt)
        self.source = source if source is not None else torch.zeros(src_shape, dtype=dt, device=dev)
        self.internal_coeffs = internal_coeffs if internal_coeffs is not None else [
            torch.zeros((p.size,) if ncmpt == 1 else (p.size, ncmpt), dtype=dt, device=dev) if not p.is_empty
            else torch.zeros((0,) if ncmpt == 1 else (0, ncmpt), dtype=dt, device=dev)
            for p in m.patches
        ]
        self.boundary_coeffs = boundary_coeffs if boundary_coeffs is not None else [
            torch.zeros_like(c) for c in self.internal_coeffs
        ]
        self.face_flux_correction: torch.Tensor | None = None

    # ------------------------------------------------------------------ 演算
    def copy(self) -> FvMatrix:
        new = FvMatrix(self.psi, self.diag.clone(), self.lower.clone(), self.upper.clone(), self.source.clone(),
                       [c.clone() for c in self.internal_coeffs], [c.clone() for c in self.boundary_coeffs])
        if self.face_flux_correction is not None:
            new.face_flux_correction = self.face_flux_correction.clone()
        return new

    def _check(self, other: FvMatrix) -> None:
        if other.psi is not self.psi and other.psi.name != self.psi.name:
            raise ValueError(f"incompatible fields {self.psi.name} and {other.psi.name}")

    def __add__(self, other):
        if isinstance(other, FvMatrix):
            self._check(other)
            new = FvMatrix(self.psi, self.diag + other.diag, self.lower + other.lower, self.upper + other.upper,
                           self.source + other.source,
                           [a + b for a, b in zip(self.internal_coeffs, other.internal_coeffs)],
                           [a + b for a, b in zip(self.boundary_coeffs, other.boundary_coeffs)])
            new.face_flux_correction = _add_opt(self.face_flux_correction, other.face_flux_correction)
            return new
        new = self.copy()
        new.source = new.source - self._vol(other)
        return new

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        new = FvMatrix(self.psi, -self.diag, -self.lower, -self.upper, -self.source,
                       [-c for c in self.internal_coeffs], [-c for c in self.boundary_coeffs])
        if self.face_flux_correction is not None:
            new.face_flux_correction = -self.face_flux_correction
        return new

    def __sub__(self, other):
        if isinstance(other, FvMatrix):
            return self + (-other)
        new = self.copy()
        new.source = new.source + self._vol(other)
        return new

    def __rsub__(self, other):
        return (-self) + other

    def __eq__(self, other):  # type: ignore[override]
        """OpenFOAM の ``A == B``（= A − B）。"""
        return self - other

    __hash__ = None  # type: ignore[assignment]

    def __mul__(self, coeff):
        """セル値（(C,) テンソル）または定数を掛ける（OpenFOAM ``volScalarField * fvMatrix``）。"""
        if isinstance(coeff, VolField):
            coeff = coeff.internal
        if not isinstance(coeff, torch.Tensor) or coeff.dim() == 0:
            c = float(coeff)
            new = FvMatrix(self.psi, self.diag * c, self.lower * c, self.upper * c, self.source * c,
                           [x * c for x in self.internal_coeffs], [x * c for x in self.boundary_coeffs])
            if self.face_flux_correction is not None:
                new.face_flux_correction = self.face_flux_correction * c
            return new
        m = self.mesh
        own = m.own_int
        nei = m.neighbour
        src_c = coeff[:, None] if self.source.dim() > 1 else coeff
        ic, bc = [], []
        for p, a, b in zip(m.patches, self.internal_coeffs, self.boundary_coeffs):
            if p.is_empty or p.size == 0:
                ic.append(a)
                bc.append(b)
                continue
            pc = coeff[p.face_cells]
            pc = pc[:, None] if a.dim() > 1 else pc
            ic.append(a * pc)
            bc.append(b * pc)
        new = FvMatrix(self.psi, self.diag * coeff, self.lower * coeff[nei], self.upper * coeff[own],
                       self.source * src_c, ic, bc)
        return new

    __rmul__ = __mul__

    def _vol(self, su) -> torch.Tensor:
        """場（VolField またはセル値テンソル）× 体積。"""
        if isinstance(su, VolField):
            su = su.internal
        V = self.mesh.V
        if not isinstance(su, torch.Tensor):
            su = torch.as_tensor(su, dtype=V.dtype, device=V.device)
        if su.dim() == 0:
            return su * (V if self.source.dim() == 1 else V[:, None])
        return su * (V if su.dim() == 1 else V[:, None])

    # ------------------------------------------------------------------ OpenFOAM の補助関数
    @property
    def addressing(self) -> LduAddressing:
        m = self.mesh
        return LduAddressing(m.own_int, m.neighbour, m.n_cells)

    def _add_to_internal(self, target: torch.Tensor, per_patch: list[torch.Tensor], cmpt: int | None) -> torch.Tensor:
        out = target.clone()
        for p, c in zip(self.mesh.patches, per_patch):
            if p.is_empty or p.size == 0:
                continue
            val = c if cmpt is None or c.dim() == 1 else c[:, cmpt]
            out = out.index_add(0, p.face_cells, val)
        return out

    def _cmpt_av(self, c: torch.Tensor) -> torch.Tensor:
        return c if c.dim() == 1 else c.mean(dim=1)

    def D(self) -> torch.Tensor:
        """対角 + 境界寄与の成分平均（``fvMatrix::D``）。"""
        return self._add_to_internal(self.diag, [self._cmpt_av(c) for c in self.internal_coeffs], None)

    def A(self) -> torch.Tensor:
        """``fvMatrix::A()`` = D/V（セル値）。"""
        return self.D() / self.mesh.V

    def H(self) -> torch.Tensor:
        """``fvMatrix::H()``（セル値、ベクトル場なら (C,3)）。"""
        m = self.mesh
        psi = self.psi.internal
        ncmpt = self.psi.ncmpt
        av_bd = self._add_to_internal(torch.zeros_like(self.diag), [self._cmpt_av(c) for c in self.internal_coeffs], None)
        if ncmpt == 1:
            bd = self._add_to_internal(torch.zeros_like(self.diag), self.internal_coeffs, None)
            Hphi = (av_bd - bd) * psi
        else:
            cols = []
            for k in range(ncmpt):
                bd = self._add_to_internal(torch.zeros_like(self.diag), self.internal_coeffs, k)
                cols.append((av_bd - bd) * psi[:, k])
            Hphi = torch.stack(cols, dim=1)
        Hphi = Hphi + self._lduH(psi) + self.source
        Hphi = self._add_to_internal(Hphi, self.boundary_coeffs, None) if ncmpt == 1 else \
            self._add_boundary_source_vec(Hphi)
        Hphi = Hphi / (m.V if ncmpt == 1 else m.V[:, None])
        for d in m.empty_directions if ncmpt == 3 else []:
            Hphi[:, d] = 0.0
        return Hphi

    def _add_boundary_source_vec(self, target):
        out = target.clone()
        for p, c in zip(self.mesh.patches, self.boundary_coeffs):
            if p.is_empty or p.size == 0:
                continue
            out = out.index_add(0, p.face_cells, c)
        return out

    def _lduH(self, psi: torch.Tensor) -> torch.Tensor:
        """``lduMatrix::H``：−(非対角 × 隣接値)。"""
        m = self.mesh
        own, nei = m.own_int, m.neighbour
        lo = self.lower if psi.dim() == 1 else self.lower[:, None]
        up = self.upper if psi.dim() == 1 else self.upper[:, None]
        H = torch.zeros_like(psi)
        H = H.index_add(0, nei, -lo * psi[own])
        H = H.index_add(0, own, -up * psi[nei])
        return H

    def H1(self) -> torch.Tensor:
        """``fvMatrix::H1()``：−Σ 非対角 / V。"""
        m = self.mesh
        H1 = torch.zeros_like(self.diag)
        H1 = H1.index_add(0, m.neighbour, -self.lower)
        H1 = H1.index_add(0, m.own_int, -self.upper)
        return H1 / m.V

    def flux(self) -> torch.Tensor:
        """``fvMatrix::flux()``：全面の値 (F[,3])。empty 面は 0。"""
        m = self.mesh
        psi = self.psi.internal
        own, nei = m.own_int, m.neighbour
        ni = m.n_internal_faces
        if psi.dim() == 1:
            out = torch.zeros(m.n_faces, dtype=psi.dtype, device=psi.device)
            out[:ni] = self.upper * psi[nei] - self.lower * psi[own]
        else:
            out = torch.zeros(m.n_faces, psi.shape[1], dtype=psi.dtype, device=psi.device)
            out[:ni] = self.upper[:, None] * psi[nei] - self.lower[:, None] * psi[own]
        for p, ic, bc in zip(m.patches, self.internal_coeffs, self.boundary_coeffs):
            if p.is_empty or p.size == 0:
                continue
            out[p.slice] = ic * psi[p.face_cells] - bc
        if self.face_flux_correction is not None:
            out = out + self.face_flux_correction
        return out

    def residual_field(self) -> torch.Tensor:
        """``M & ψ``：b − Aψ ではなく A ψ − source を体積で割った場（``correction`` 用）。"""
        psi = self.psi.internal
        Ax = self._apply(psi)
        return (Ax - self._full_source()) / (self.mesh.V if psi.dim() == 1 else self.mesh.V[:, None])

    def _full_source(self) -> torch.Tensor:
        src = self.source
        if src.dim() == 1:
            return self._add_to_internal(src, self.boundary_coeffs, None)
        return self._add_boundary_source_vec(src)

    def _apply(self, psi: torch.Tensor) -> torch.Tensor:
        """境界の対角寄与を含めた A ψ。"""
        addr = self.addressing
        if psi.dim() == 1:
            d = self._add_to_internal(self.diag, self.internal_coeffs, None)
            return ldu_matvec(addr, d, self.lower, self.upper, psi)
        cols = []
        for k in range(psi.shape[1]):
            d = self._add_to_internal(self.diag, self.internal_coeffs, k)
            cols.append(ldu_matvec(addr, d, self.lower, self.upper, psi[:, k]))
        return torch.stack(cols, 1)

    def correction(self) -> FvMatrix:
        """OpenFOAM ``correction(M)`` = M − (M & ψ)：現在の ψ で 0 になる行列。"""
        new = self.copy()
        new.source = new.source + self._vol(self.residual_field())
        return new

    def relax(self, alpha: float | None) -> None:
        """OpenFOAM ``fvMatrix::relax(alpha)``。非結合境界を含めて対角優位化し、旧解での残差を保つ。"""
        if alpha is None or alpha <= 0.0:
            return
        psi = self.psi.internal
        D = self.diag
        sum_off = torch.zeros_like(D)
        sum_off = sum_off.index_add(0, self.mesh.own_int, torch.abs(self.upper))
        sum_off = sum_off.index_add(0, self.mesh.neighbour, torch.abs(self.lower))
        # 一つの対角を全成分で共用する。最大の境界寄与を含めて緩和し、最小成分を引き戻す。
        maximum = [c.abs() if c.ndim == 1 else c.abs().amax(dim=1) for c in self.internal_coeffs]
        minimum = [c if c.ndim == 1 else c.amin(dim=1) for c in self.internal_coeffs]
        total = self._add_to_internal(D, maximum, None)
        D_new = torch.maximum(total.abs(), sum_off) / alpha
        D_new = self._add_to_internal(D_new, [-c for c in minimum], None)
        if psi.dim() == 1:
            self.source = self.source + (D_new - D) * psi
        else:
            self.source = self.source + (D_new - D)[:, None] * psi
        self.diag = D_new

    def set_reference(self, cell: int, value: float) -> None:
        self.source[cell] = self.source[cell] + self.diag[cell] * value
        self.diag[cell] = self.diag[cell] + self.diag[cell]

    # ------------------------------------------------------------------ 解く
    def solve(self, controls: dict, correct_boundary: bool = True) -> list[SolverPerformance]:
        """fvSolution の solvers エントリ（tolerance / relTol / solver）で解く。"""
        psi = self.psi
        addr = self.addressing
        perfs = []
        if psi.ncmpt == 1:
            d = self._add_to_internal(self.diag, self.internal_coeffs, None)
            b = self._add_to_internal(self.source, self.boundary_coeffs, None)
            x, perf = solve_ldu(addr, d, self.lower, self.upper, b, psi.internal, controls, psi.name)
            psi.internal = x
            perfs.append(perf)
        else:
            cols = []
            sym = bool(torch.equal(self.lower, self.upper))
            for k in range(psi.ncmpt):
                if k in self.mesh.empty_directions:
                    cols.append(psi.internal[:, k])
                    continue
                d = self._add_to_internal(self.diag, self.internal_coeffs, k)
                b = self.source[:, k].clone()
                for p, c in zip(self.mesh.patches, self.boundary_coeffs):
                    if p.is_empty or p.size == 0:
                        continue
                    b = b.index_add(0, p.face_cells, c[:, k])
                x, perf = solve_ldu(addr, d, self.lower, self.upper, b, psi.internal[:, k], controls,
                                    f"{psi.name}{'xyz'[k]}", symmetric=sym)
                cols.append(x)
                perfs.append(perf)
            psi.internal = torch.stack(cols, 1)
        if correct_boundary:
            psi.correct_boundary_conditions()
        return perfs


def _add_opt(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a + b
