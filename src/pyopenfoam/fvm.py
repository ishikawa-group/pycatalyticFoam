"""陰的な有限体積演算（OpenFOAM ``fvm::``）。返り値は ``FvMatrix``。"""

from __future__ import annotations

import torch

from .fields import VolField
from .fvc import _expand_w, _limit_correction, nonorth_correction, surface_integrate
from .matrix import FvMatrix
from .schemes import sn_grad_scheme

__all__ = ["Sp", "Su", "SuSp", "ddt", "div", "laplacian"]


def _cell(x, mesh) -> torch.Tensor:
    if isinstance(x, VolField):
        return x.internal
    if isinstance(x, torch.Tensor):
        return x
    return torch.full((mesh.n_cells,), float(x), dtype=mesh.dtype, device=mesh.device)


def ddt(vf: VolField, dt: float, rho=None, rho_old=None) -> FvMatrix:
    """Euler の ``fvm::ddt(rho, vf)``（rho 省略時は ``fvm::ddt(vf)``）。

    diag = ρ V / Δt、source = ρ⁰ φ⁰ V / Δt（``EulerDdtScheme::fvmDdt``）。
    """
    m = vf.mesh
    if vf.old is None:
        raise RuntimeError(f"old-time value of {vf.name} is not stored")
    rDeltaT = 1.0 / dt
    rho_c = _cell(rho, m) if rho is not None else torch.ones(m.n_cells, dtype=m.dtype, device=m.device)
    rho0_c = _cell(rho_old, m) if rho_old is not None else rho_c
    diag = rDeltaT * rho_c * m.V
    x0 = vf.old.internal
    src = rDeltaT * (rho0_c * m.V if x0.dim() == 1 else (rho0_c * m.V)[:, None]) * x0
    return FvMatrix(vf, diag=diag, source=src)


def div(phi: torch.Tensor, vf: VolField, w: torch.Tensor) -> FvMatrix:
    """``gaussConvectionScheme::fvmDiv``。w は面補間の重み（全面）。"""
    return _div(phi, vf, w)


def _div(phi, vf, w, internal=None):
    """内部の係数だけを読み取り専用で共有する。境界係数は場ごとに作る。"""
    m = vf.mesh
    ni = m.n_internal_faces
    if internal is None:
        lower = -w[:ni] * phi[:ni]
        upper = lower + phi[:ni]
        internal = _neg_sum_diag(m, lower, upper), lower, upper
    M = FvMatrix(vf, *internal)
    for i, pf in enumerate(vf.boundary):
        p = pf.patch
        if p.is_empty or p.size == 0:
            continue
        pw = w[p.slice]
        pflux = phi[p.slice]
        vic = pf.value_internal_coeffs(pw)
        vbc = pf.value_boundary_coeffs(pw)
        M.internal_coeffs[i] = _expand_w(pflux, vic) * vic
        M.boundary_coeffs[i] = -_expand_w(pflux, vbc) * vbc
    return M


def _neg_sum_diag(m, lower, upper) -> torch.Tensor:
    d = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
    d = d.index_add(0, m.own_int, -lower)
    d = d.index_add(0, m.neighbour, -upper)
    return d


def laplacian(gamma_f: torch.Tensor, vf: VolField, sn_scheme: str = "orthogonal", *,
              correction: torch.Tensor | None = None) -> FvMatrix:
    """``gaussLaplacianScheme::fvmLaplacian``（Γ は面の値 (F,)）。

    sn_scheme：``orthogonal``（1/|d|）、``uncorrected``（非直交係数のみ）、``corrected``（陽的補正を加える）、または ``limited [corrected] ψ``。
    """
    m = vf.mesh
    ni = m.n_internal_faces
    sn_scheme = sn_grad_scheme(sn_scheme)
    gammaMagSf = gamma_f * m.magSf
    dc = m.delta_coeffs if sn_scheme == "orthogonal" else m.nonorth_delta_coeffs
    upper = dc[:ni] * gammaMagSf[:ni]
    M = FvMatrix(vf, lower=upper.clone(), upper=upper)
    M.diag = _neg_sum_diag(m, M.lower, M.upper)
    for i, pf in enumerate(vf.boundary):
        p = pf.patch
        if p.is_empty or p.size == 0:
            continue
        pg = gammaMagSf[p.slice]
        gic = pf.gradient_internal_coeffs()
        gbc = pf.gradient_boundary_coeffs()
        M.internal_coeffs[i] = _expand_w(pg, gic) * gic
        M.boundary_coeffs[i] = -_expand_w(pg, gbc) * gbc
    if sn_scheme == "corrected" or sn_scheme.startswith("limited "):
        if correction is None:
            correction = nonorth_correction(vf)
        if sn_scheme != "corrected":
            x = vf.internal
            base = _expand_w(dc[:ni], x) * (x[m.neighbour] - x[m.own_int])
            limited = _limit_correction(sn_scheme, base, correction[:ni])
            correction = torch.cat([limited, correction[ni:]])
        corr = _expand_w(gammaMagSf, correction) * correction
        corr[ni:] = 0.0
        M.face_flux_correction = corr
        M.source = M.source - surface_integrate(m, corr) * (m.V if corr.dim() == 1 else m.V[:, None])
    return M


def Sp(coeff, vf: VolField) -> FvMatrix:
    """陰的な線形ソース：diag += coeff V（``fvm::Sp``）。"""
    m = vf.mesh
    return FvMatrix(vf, diag=_cell(coeff, m) * m.V)


def Su(su, vf: VolField) -> FvMatrix:
    """陽的ソース：source −= su V（``fvm::Su``）。"""
    m = vf.mesh
    s = _cell(su, m)
    M = FvMatrix(vf)
    M.source = M.source - (s * m.V if s.dim() == 1 else s * m.V[:, None])
    return M


def SuSp(coeff, vf: VolField) -> FvMatrix:
    """``fvm::SuSp``：coeff > 0 は陰的、< 0 は陽的に扱う。"""
    m = vf.mesh
    c = _cell(coeff, m)
    M = FvMatrix(vf, diag=torch.clamp(c, min=0.0) * m.V)
    x = vf.internal
    neg = torch.clamp(c, max=0.0)
    M.source = M.source - (neg * m.V * x if x.dim() == 1 else (neg * m.V)[:, None] * x)
    return M
