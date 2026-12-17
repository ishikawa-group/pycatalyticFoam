"""pyopenfoam の基本検証：ファイル読込・メッシュ幾何・離散化演算子・線形ソルバー。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import FixedValuePatchField, read_vol_field
from pyopenfoam.foamfile import parse_foam_text, read_foam_file
from pyopenfoam.mesh import read_polymesh
from pyopenfoam.schemes import upwind_weights

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "tutorials" / "case"


def test_dictionary_features():
    d = parse_foam_text(
        """
        a 2.1;
        ma #calc "-$a";
        solvers { p { solver GAMG; tolerance 1e-6; relTol 0.1; } pFinal { $p; relTol 0; }
                  "(rho|rhoFinal)" { solver PCG; } }
        div(phi,U) Gauss upwind;
        v (1 0 0);
        """
    )
    assert d["ma"] == pytest.approx(-2.1)
    assert d["solvers"]["pFinal"]["solver"] == "GAMG"
    assert d["solvers"]["pFinal"]["relTol"] == 0
    assert d["solvers"].lookup("rhoFinal")["solver"] == "PCG"
    assert list(d["div(phi,U)"]) == ["Gauss", "upwind"]
    assert np.allclose(d["v"], [1, 0, 0])


def test_binary_field_and_include():
    _, body = read_foam_file(ROOT / "tutorials" / "sphere" / "0" / "U")
    kind, arr = body["internalField"]
    assert str(kind) == "nonuniform"
    assert arr.shape == (65056, 3)
    _, so = read_foam_file(CASE / "constant" / "solverOptions")
    assert "ISAT" in so  # #include "isatOptions"


def test_mesh_geometry_case():
    m = read_polymesh(CASE)
    assert (m.n_cells, m.n_faces, m.n_internal_faces) == (1800, 7310, 3490)
    assert float(m.V.sum()) == pytest.approx(0.25 * 0.05 * 1e-4, rel=1e-12)
    # 各セルの面積ベクトルの和は 0（閉じた多面体）
    S = torch.zeros(m.n_cells, 3, dtype=torch.float64)
    S.index_add_(0, m.owner, m.Sf)
    S.index_add_(0, m.neighbour, -m.Sf[: m.n_internal_faces])
    assert float(S.abs().max()) < 1e-18
    assert m.empty_directions == [1]


def _laplace_case(m):
    T = read_vol_field(CASE / "0" / "T", m)
    p = m.patch("outlet")
    T.boundary[p.index] = FixedValuePatchField(p, m, 1, {"type": "fixedValue", "value": ["uniform", 300.0]})
    return T


@pytest.mark.parametrize("solver", ["PCG", "PBiCGStab", "direct"])
def test_laplace_linear_profile(solver):
    """一定拡散係数・両端 Dirichlet の 1 次元問題：解は線形で、流束は入口と出口で釣り合う。"""
    m = read_polymesh(CASE)
    T = _laplace_case(m)
    gamma = torch.full((m.n_faces,), 2.0, dtype=torch.float64)
    M = -fvm.laplacian(gamma, T)
    M.solve({"solver": solver, "tolerance": 1e-13, "relTol": 0})
    exact = 573.15 + (300.0 - 573.15) * m.C[:, 0] / 0.25
    assert float((T.internal - exact).abs().max()) < 1e-8
    fl = M.flux()
    q_in = float(fl[m.patch("inlet").slice].sum())
    q_out = float(fl[m.patch("outlet").slice].sum())
    expected = 2.0 * (573.15 - 300.0) / 0.25 * 0.05 * 1e-4
    assert q_out == pytest.approx(expected, rel=1e-9)
    assert q_in == pytest.approx(-expected, rel=1e-9)


def test_gauss_gradient_of_linear_field_is_exact():
    m = read_polymesh(CASE)
    T = _laplace_case(m)
    T.internal = 573.15 + (300.0 - 573.15) * m.C[:, 0] / 0.25
    T.correct_boundary_conditions()
    g = fvc.grad(T, None)
    assert float((g.internal[:, 0] - (300.0 - 573.15) / 0.25).abs().max()) < 1e-6


def test_upwind_convection_diffusion_matches_direct():
    m = read_polymesh(CASE)
    T = _laplace_case(m)
    U = read_vol_field(CASE / "0" / "U", m)
    U.internal[:] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    U.correct_boundary_conditions()
    phi = fvc.flux(U)
    w = upwind_weights(m, phi)
    gamma = torch.full((m.n_faces,), 2e-3, dtype=torch.float64)
    T1, T2 = T.copy(), T.copy()
    (fvm.div(phi, T1, w) - fvm.laplacian(gamma, T1)).solve({"solver": "PBiCGStab", "tolerance": 1e-14, "relTol": 0})
    (fvm.div(phi, T2, w) - fvm.laplacian(gamma, T2)).solve({"solver": "direct"})
    assert float((T1.internal - T2.internal).abs().max()) < 1e-6
    # 上流化スキームなので解は境界値の範囲に収まる（有界性）
    assert float(T1.internal.min()) >= 300.0 - 1e-9 and float(T1.internal.max()) <= 573.15 + 1e-9


def test_block_mesh_reproduces_openfoam_polymesh():
    """Python 版 blockMesh が OpenFOAM blockMesh の出力（上流同梱 polyMesh）と点・面・owner・neighbour まで一致する。"""
    from pyopenfoam.meshgen import block_mesh

    pts, faces, own, nei, bnd = block_mesh(CASE / "system" / "blockMeshDict")
    _, P = read_foam_file(CASE / "constant" / "polyMesh" / "points", list_type="vector")
    _, F = read_foam_file(CASE / "constant" / "polyMesh" / "faces", list_type="face")
    _, O = read_foam_file(CASE / "constant" / "polyMesh" / "owner", list_type="label")
    _, N = read_foam_file(CASE / "constant" / "polyMesh" / "neighbour", list_type="label")
    _, B = read_foam_file(CASE / "constant" / "polyMesh" / "boundary", list_type="boundary")
    assert np.abs(pts - P).max() < 1e-15
    assert all(np.array_equal(a, b) for a, b in zip(faces, F)) and len(faces) == len(F)
    assert np.array_equal(own, O) and np.array_equal(nei, N)
    assert [(n, s["startFace"], s["nFaces"]) for n, s in bnd] == [(n, s["startFace"], s["nFaces"]) for n, s in B]


def test_limited_linear_limiter_uniform_field_is_one():
    """一様な場（全域 0 の微量種）では OpenFOAM と同じく limiter = 1（sign(0) = +1）。"""
    import torch

    from pyopenfoam.schemes import limited_linear_limiter

    mesh = read_polymesh(CASE)
    ni = mesh.n_internal_faces
    flux = torch.ones(mesh.n_faces, dtype=mesh.dtype)
    zero = torch.zeros(mesh.n_cells, dtype=mesh.dtype)
    grad = torch.zeros(mesh.n_cells, 3, dtype=mesh.dtype)
    for b01 in (False, True):
        lim = limited_linear_limiter(mesh, flux, zero, grad, 1.0, b01)
        assert lim.shape == (ni,)
        assert torch.all(lim == 1.0)


def test_surface_scalar_field_round_trip(tmp_path):
    from pyopenfoam.fields import read_surface_scalar_field, write_surface_scalar_field
    from pyopenfoam.foamfile import Dimensions
    from pyopenfoam.meshgen import block_fv_mesh

    root = Path(__file__).resolve().parents[2]
    mesh = block_fv_mesh(root / "tutorials" / "case" / "system" / "blockMeshDict")
    phi = torch.randn(mesh.n_faces, dtype=torch.float64)
    for p in mesh.patches:
        if p.is_empty:
            phi[p.start : p.start + p.size] = 0.0
    write_surface_scalar_field(tmp_path / "phi", mesh, phi, Dimensions([1, 0, -1, 0, 0, 0, 0]))
    assert torch.equal(read_surface_scalar_field(tmp_path / "phi", mesh), phi)


@pytest.mark.parametrize("alpha", [0., .6, 1.])
@pytest.mark.parametrize("vector", [False, True])
def test_relax_preserves_residual_and_counts_boundary(alpha, vector):
    from pyopenfoam.matrix import FvMatrix

    m = read_polymesh(CASE)
    field = fvc.field_from_cells("q", m, m.C if vector else m.C[:, 0])
    matrix = FvMatrix(field)
    matrix.diag.fill_(1)
    matrix.upper.fill_(-.75)
    matrix.lower.fill_(-.5)
    inlet = m.patch("inlet")
    matrix.internal_coeffs[inlet.index][:] = m.C.new_tensor([3., 1., 2.]) if vector else 3.
    before = matrix.residual_field()
    off = torch.bincount(m.own_int, minlength=m.n_cells) * .75
    off += torch.bincount(m.neighbour, minlength=m.n_cells) * .5
    boundary = torch.bincount(inlet.face_cells, minlength=m.n_cells)
    expected = matrix.diag.clone()
    if alpha:
        expected = torch.maximum(expected + boundary * 3, off) / alpha - boundary * (1 if vector else 3)
    matrix.relax(alpha)
    torch.testing.assert_close(matrix.diag, expected, rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(matrix.residual_field(), before, rtol=1e-12, atol=1e-6)


def test_solver_substitutions_and_errors():
    from pyopenfoam.solvers import LduAddressing, _substitution, solve_ldu, solve_ldu_batched

    addr = LduAddressing(torch.tensor([0]), torch.tensor([1]), 2)
    d = torch.tensor([2., 2.], dtype=torch.float64)
    l = d.new_tensor([-1.])
    b = d.new_tensor([1., 1.])
    args = d, l, l, b, b * 0
    controls = {"solver": "GAMG", "preconditioner": "DIC"}
    _substitution.cache_clear()
    with pytest.warns(RuntimeWarning) as captured:
        results = [solve_ldu(addr, *args, controls) for _ in range(2)]
    assert all(perf.converged and torch.equal(x, b) for x, perf in results)
    assert len(captured) == 2
    assert "GAMG" in str(captured[0].message) and "Jacobi" in str(captured[1].message)
    for bad in ({"solver": "typo"}, {"preconditioner": "typo"}):
        with pytest.raises(NotImplementedError):
            solve_ldu(addr, *args, bad)
        with pytest.raises(NotImplementedError):
            solve_ldu_batched(addr, *(v[None] for v in args), bad)
    with pytest.raises(ValueError, match="off-diagonal"):
        solve_ldu(addr, *args, {"solver": "diagonal"})
    with pytest.raises(NotImplementedError, match="minIter"):
        solve_ldu_batched(addr, *(v[None] for v in args), {"minIter": 1})


@pytest.mark.parametrize("key,scheme", [
    ("snGrad", "limted 0.1"), ("snGrad", "limited 1.5"), ("snGrad", "limited corrected -1"),
    ("laplacian", "Gauss linear unknown"), ("laplacian", "Gauss upwind corrected"),
    ("grad", "Gauss upwind other"), ("div", "Gauss bounded linear"), ("div", "Gauss linear typo"),
    ("interpolation", "midPoint"), ("ddt", "backward"),
])
def test_unsupported_schemes_fail_closed(key, scheme):
    from pyopenfoam.foamfile import parse_foam_text
    from pyopenfoam.schemes import Schemes

    schemes = Schemes(parse_foam_text(f"{key}Schemes {{ default {scheme}; }}"))
    with pytest.raises((NotImplementedError, ValueError)):
        schemes.validate()
