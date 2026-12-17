"""陽的な有限体積演算（OpenFOAM ``fvc::``）。

面の場は全面 ``(F[,...])`` のテンソル。補間の重み ``w`` は owner 側の重みで、
内部面の値 = w φ_P + (1 − w) φ_N、境界面の値 = 境界条件の値。
"""

from __future__ import annotations

import torch

from .fields import CalculatedPatchField, EmptyPatchField, VolField
from .mesh import FvMesh
from .schemes import sn_grad_scheme

__all__ = [
    "ddt",
    "ddt_corr",
    "div_convection",
    "div_flux",
    "domain_integrate",
    "field_from_cells",
    "flux",
    "grad",
    "interpolate",
    "interpolate_cells",
    "laplacian",
    "nonorth_correction",
    "sn_grad",
    "surface_integrate",
    "surface_sum_div",
]


def _expand_w(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    while w.dim() < x.dim():
        w = w.unsqueeze(-1)
    return w


def interpolate(vf: VolField, w: torch.Tensor | None = None) -> torch.Tensor:
    """面の値 (F[,3])。``w`` を省略すると線形補間。"""
    m = vf.mesh
    if w is None:
        w = m.weights
    ni = m.n_internal_faces
    x = vf.internal
    P, N = x[m.own_int], x[m.neighbour]
    wi = _expand_w(w[:ni], P)
    internal = wi * P + (1.0 - wi) * N
    return torch.cat([internal, vf.boundary_face_values()], dim=0)


def interpolate_cells(mesh: FvMesh, x: torch.Tensor, boundary_values: torch.Tensor,
                      w: torch.Tensor | None = None) -> torch.Tensor:
    """セル値テンソルと境界面の値から面の値を作る（VolField を作らずに補間したいとき）。"""
    if w is None:
        w = mesh.weights
    ni = mesh.n_internal_faces
    P, N = x[mesh.own_int], x[mesh.neighbour]
    wi = _expand_w(w[:ni], P)
    return torch.cat([wi * P + (1.0 - wi) * N, boundary_values], dim=0)


def flux(U: VolField, w: torch.Tensor | None = None) -> torch.Tensor:
    """Sf · interpolate(U)（``fvc::flux`` / ``dotInterpolate``）。"""
    return (U.mesh.Sf * interpolate(U, w)).sum(-1)


def _boundary_mask(mesh: FvMesh) -> torch.Tensor:
    """empty パッチを除いた境界面のマスク（境界面の並びで）。"""
    nb = mesh.n_faces - mesh.n_internal_faces
    mask = torch.zeros(nb, dtype=torch.bool, device=mesh.device)
    for p in mesh.fv_patches:
        mask[p.start - mesh.n_internal_faces : p.start - mesh.n_internal_faces + p.size] = True
    return mask


def surface_sum_div(mesh: FvMesh, ssf: torch.Tensor) -> torch.Tensor:
    """Σ_faces（owner に +、neighbour に −）。体積で割らない（``fvc::surfaceSum`` の発散版）。"""
    ni = mesh.n_internal_faces
    shape = (mesh.n_cells,) + tuple(ssf.shape[1:])
    out = torch.zeros(shape, dtype=ssf.dtype, device=ssf.device)
    out = out.index_add(0, mesh.own_int, ssf[:ni])
    out = out.index_add(0, mesh.neighbour, -ssf[:ni])
    mask = _boundary_mask(mesh)
    b = ssf[ni:]
    bm = mask.reshape((-1,) + (1,) * (b.dim() - 1))
    out = out.index_add(0, mesh.owner[ni:], torch.where(bm, b, torch.zeros_like(b)))
    return out


def surface_integrate(mesh: FvMesh, ssf: torch.Tensor) -> torch.Tensor:
    """``fvc::surfaceIntegrate``：Σ_faces / V。"""
    s = surface_sum_div(mesh, ssf)
    V = mesh.V.reshape((-1,) + (1,) * (s.dim() - 1))
    return s / V


def div_flux(mesh: FvMesh, ssf: torch.Tensor) -> torch.Tensor:
    """``fvc::div(surfaceScalarField)``。"""
    return surface_integrate(mesh, ssf)


def div_convection(phi: torch.Tensor, vf: VolField, w: torch.Tensor) -> torch.Tensor:
    """``fvc::div(phi, vf)`` = surfaceIntegrate(phi · φ_f)。"""
    f = interpolate(vf, w)
    return surface_integrate(vf.mesh, _expand_w(phi, f) * f)


def nonorth_correction(vf: VolField, linear_grad: VolField | None = None, *, internal_only=False) -> torch.Tensor:
    """非直交補正分。同じ場の Gauss linear 勾配があれば再利用する。"""
    end = vf.mesh.n_internal_faces if internal_only else None
    gf = interpolate(grad(vf, None) if linear_grad is None else linear_grad)[:end]
    cv = vf.mesh.nonorth_correction_vectors[:end]
    return (cv * gf).sum(-1) if gf.dim() == 2 else torch.einsum("fi,fij->fj", cv, gf)


def _limit_correction(scheme: str, base: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    """面ごとに |補正| ≤ ψ/(1−ψ) |二点差分|。ベクトルは成分間で同じ制限係数を使う。"""
    psi = float(scheme.split()[1])

    def mag(x):
        return x.abs() if x.ndim == 1 else torch.linalg.vector_norm(x, dim=-1, keepdim=True)

    factor = psi * mag(base) / ((1.0 - psi) * mag(correction) + 1e-15)
    return correction * factor.clamp_max(1.0)


def sn_grad(vf: VolField, scheme: str = "orthogonal", *, correction: torch.Tensor | None = None) -> torch.Tensor:
    """面の法線勾配 (F[,3])。``orthogonal``：1/|d|、``uncorrected``：非直交係数、``corrected``：補正付き、``limited [corrected] ψ``：制限付き。"""
    m = vf.mesh
    ni = m.n_internal_faces
    x = vf.internal
    scheme = sn_grad_scheme(scheme)
    if scheme == "orthogonal":
        dc = m.delta_coeffs[:ni]
    else:
        dc = m.nonorth_delta_coeffs[:ni]
    internal = _expand_w(dc, x[m.own_int]) * (x[m.neighbour] - x[m.own_int])
    if scheme == "corrected" or scheme.startswith("limited "):
        corr = nonorth_correction(vf, internal_only=True) if correction is None else correction[:ni]
        if scheme != "corrected":
            corr = _limit_correction(scheme, internal, corr)
        internal = internal + corr
    nb = m.n_faces - ni
    bshape = (nb,) + tuple(x.shape[1:])
    bvals = torch.zeros(bshape, dtype=x.dtype, device=x.device)
    for pf in vf.boundary:
        if pf.patch.is_empty or pf.patch.size == 0:
            continue
        s = pf.patch.start - ni
        bvals[s : s + pf.patch.size] = pf.sn_grad(x)
    return torch.cat([internal, bvals], dim=0)


def field_from_cells(name: str, mesh: FvMesh, internal: torch.Tensor, boundary_values: dict | None = None) -> VolField:
    """セル値と（任意の）パッチ値から calculated 境界の場を作る。boundary_values が無ければセル値で外挿。"""
    ncmpt = 1 if internal.dim() == 1 else internal.shape[1]
    boundary = []
    for p in mesh.patches:
        if p.is_empty:
            boundary.append(EmptyPatchField(p, mesh, ncmpt))
            continue
        pf = CalculatedPatchField(p, mesh, ncmpt, None)
        if boundary_values is not None and p.name in boundary_values:
            pf.value = boundary_values[p.name]
        else:
            pf.value = internal[p.face_cells].clone()
        boundary.append(pf)
    return VolField(name, mesh, internal, boundary)


class GradField(VolField):
    """勾配場（セル値 (C,3) または (C,3,3) と境界値）。"""


def grad(vf: VolField, w: torch.Tensor | None) -> VolField:
    """Gauss 勾配（``gaussGrad::calcGrad`` + ``correctBoundaryConditions``）。

    w：面補間の重み（None なら線形）。境界の勾配値は、法線成分を境界の snGrad に置き換える：
    ∇φ_b = ∇φ_P + n (snGrad_b − n·∇φ_P)。
    """
    m = vf.mesh
    phi_f = interpolate(vf, w)
    if phi_f.dim() == 1:
        ssf = m.Sf * phi_f[:, None]  # (F,3)
    else:
        ssf = m.Sf[:, :, None] * phi_f[:, None, :]  # (F,3,3)  Sf ⊗ φ
    g = surface_integrate(m, ssf)
    boundary = []
    for pf in vf.boundary:
        p = pf.patch
        gshape_c = g.shape[1:]
        if p.is_empty:
            e = EmptyPatchField(p, m, 3)
            e.value = torch.zeros((0,) + tuple(gshape_c), dtype=g.dtype, device=g.device)
            boundary.append(e)
            continue
        gp = g[p.face_cells]
        n = m.nf[p.slice]
        sn = pf.sn_grad(vf.internal)
        if gp.dim() == 2:
            corr = n * (sn - (n * gp).sum(-1))[:, None]
        else:
            ndotg = torch.einsum("fi,fij->fj", n, gp)
            corr = n[:, :, None] * (sn - ndotg)[:, None, :]
        b = CalculatedPatchField(p, m, 3, None)
        b.value = gp + corr
        boundary.append(b)
    out = GradField(f"grad({vf.name})", m, g, boundary)
    return out


def laplacian(gamma_f: torch.Tensor, vf: VolField, sn_scheme: str = "orthogonal") -> torch.Tensor:
    """``fvc::laplacian(Γ_f, φ)`` = surfaceIntegrate(Γ_f |Sf| snGrad φ)。"""
    m = vf.mesh
    sg = sn_grad(vf, sn_scheme)
    return surface_integrate(m, _expand_w(gamma_f * m.magSf, sg) * sg)


def ddt(x: torch.Tensor, x_old: torch.Tensor, dt: float) -> torch.Tensor:
    """Euler の ``fvc::ddt``：(x − x⁰)/Δt。"""
    return (x - x_old) / dt


def ddt_corr(rho_old: torch.Tensor, U_old: VolField, phi_old: torch.Tensor, dt: float,
             rho_old_boundary: torch.Tensor | None = None) -> torch.Tensor:
    """OpenFOAM 14 ``EulerDdtScheme::fvcDdtPhiCorr(rho, U, phi)`` × 係数（全面、境界は 0）。

    phiCorr = φ⁰ − Sf · interpolate(ρ⁰ U⁰)、係数 = 1 − min(|phiCorr| / (|φ⁰| + small), 1)、
    非結合境界の係数は 0。
    """
    m = U_old.mesh
    rhoU = rho_old[:, None] * U_old.internal
    bvals = U_old.boundary_face_values()
    rb = torch.zeros(m.n_faces - m.n_internal_faces, dtype=m.dtype, device=m.device)
    if rho_old_boundary is not None:
        rb = rho_old_boundary
    else:
        for p in m.fv_patches:
            s = p.start - m.n_internal_faces
            rb[s : s + p.size] = rho_old[p.face_cells]
    rhoU_f = interpolate_cells(m, rhoU, bvals * rb[:, None])
    phi_corr = phi_old - (m.Sf * rhoU_f).sum(-1)
    coeff = 1.0 - torch.clamp(torch.abs(phi_corr) / (torch.abs(phi_old) + 1.0e-15), max=1.0)
    coeff[m.n_internal_faces:] = 0.0
    return coeff * phi_corr / dt


def domain_integrate(mesh: FvMesh, x: torch.Tensor) -> torch.Tensor:
    return (x * mesh.V).sum()
