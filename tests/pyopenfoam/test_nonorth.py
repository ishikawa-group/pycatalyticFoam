"""非直交補正（laplacian・snGrad の corrected）を OpenFOAM の laplacianFoam と比べる。

せん断・不等間隔の六面体ブロック（160 セル、非直交角 平均 37°・最大 43°）で、入口 T = 0・出口 T = 1・壁 zeroGradient の
定常の Laplace 方程式を解いた OpenFOAM 9 のセル値（`data/nonorth_laplace.txt`）を正解にする。四面体の充填層の格子
（29,334 セル）でも 3e-14 で一致することを TSUBAME で確認した（mlip-cfd の docs/pycatalyticfoam/pyopenfoam.md の「非直交補正」）。
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import VolField, make_patch_field
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh

BLOCK = """
convertToMeters 0.001;
vertices ((0 0 0) (4 0 0) (5.5 2 0) (1.5 2 0) (0.8 0 1.5) (4.8 0 1.5) (6.3 2 1.5) (2.3 2 1.5));
blocks (hex (0 1 2 3 4 5 6 7) (8 5 4) simpleGrading (2 1 0.5));
edges ();
boundary
(
    inlet { type patch; faces ((0 4 7 3)); }
    outlet { type patch; faces ((1 2 6 5)); }
    walls { type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }
);
"""
REFERENCE = np.loadtxt(Path(__file__).parent / "data" / "nonorth_laplace.txt")
CONTROLS = {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-15, "relTol": 0, "maxIter": 5000}


def solve_laplace(scheme):
    m = block_fv_mesh(parse_foam_text(BLOCK), dtype=torch.float64)
    specs = {"inlet": {"type": "fixedValue", "value": ["uniform", 0.0]},
             "outlet": {"type": "fixedValue", "value": ["uniform", 1.0]},
             "walls": {"type": "zeroGradient"}}
    T = VolField("T", m, torch.full((m.n_cells,), 0.5, dtype=torch.float64),
                 [make_patch_field(p, m, 1, specs[p.name]) for p in m.patches])
    T.correct_boundary_conditions()
    ones = torch.ones(m.n_faces, dtype=torch.float64)
    for _ in range(300):  # 補正は陽的なので、OpenFOAM の nNonOrthogonalCorrectors と同じく解き直す
        before = T.internal.clone()
        (-fvm.laplacian(ones, T, scheme)).solve(CONTROLS)
        if float((T.internal - before).abs().max()) < 1e-14:
            break
    return m, T


@pytest.mark.parametrize("column,scheme", [(0, "corrected"), (1, "orthogonal")])
def test_laplacian_matches_openfoam_on_a_sheared_mesh(column, scheme):
    _, T = solve_laplace(scheme)
    assert np.abs(T.internal.numpy() - REFERENCE[:, column]).max() < 1e-12


def test_fluxes_balance_and_the_correction_matters():
    """入口と出口の拡散流束は釣り合う（保存）。補正の有無で流束が 1.5 % 変わる（この格子の非直交の大きさ）。"""
    flux = {}
    for scheme in ("corrected", "orthogonal"):
        m, T = solve_laplace(scheme)
        sn = fvc.sn_grad(T, scheme)
        q = {name: float((sn[m.patch(name).slice] * m.magSf[m.patch(name).slice]).sum()) for name in ("inlet", "outlet")}
        assert q["inlet"] == pytest.approx(-q["outlet"], rel=1e-10)
        flux[scheme] = q["outlet"]
    assert flux["orthogonal"] / flux["corrected"] - 1 == pytest.approx(-0.0151, abs=5e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("vector", [False, True])
def test_reused_correction_on_sheared_cells(device, vector):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    m = block_fv_mesh(parse_foam_text(BLOCK), device=device, dtype=torch.float64)
    field = fvc.field_from_cells("q", m, m.C.square() if vector else m.C[:, 0].square())
    gamma = torch.ones_like(m.magSf)
    correction = fvc.nonorth_correction(field, fvc.grad(field, None))
    assert correction.abs().max() > 0
    saved = correction.clone()
    normal = fvc.sn_grad(field, "corrected")
    reuse = fvc.sn_grad(field, "corrected", correction=correction)
    torch.testing.assert_close(reuse, normal, rtol=1e-12, atol=1e-14)
    reference = fvm.laplacian(gamma, field, "corrected")
    cached = fvm.laplacian(gamma, field, "corrected", correction=correction)
    torch.testing.assert_close(cached.source, reference.source, rtol=1e-12, atol=1e-18)
    torch.testing.assert_close(cached.flux(), reference.flux(), rtol=1e-12, atol=1e-18)
    assert torch.equal(saved, correction)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("psi", [0, 0.2, 0.5, 1])
def test_limited_normal_flux(vector, psi):
    from pyopenfoam.schemes import Schemes

    m = block_fv_mesh(parse_foam_text(BLOCK), dtype=torch.float64)
    x = m.C * 1e3
    field = fvc.field_from_cells("q", m, x.square() if vector else x[:, 0] * x[:, 2])
    gamma = torch.linspace(1., 2., m.n_faces, dtype=m.dtype)
    base = fvc.sn_grad(field, "uncorrected")
    full = fvc.sn_grad(field, "corrected")
    if psi in (0, 1):
        expected = full if psi else base
    else:
        corr = full - base
        def magnitude(x):
            return torch.linalg.norm(x.reshape(m.n_faces, -1), dim=1)

        ratio = (psi / (1 - psi)) * magnitude(base) / magnitude(corr).clamp_min(1e-30)
        limit = ratio.clamp_max(1)
        expected = base + corr * (limit[:, None] if vector else limit)
        if psi == 0.2:
            assert (ratio[:m.n_internal_faces] < 1).any()
    for mode in ("limited", "limited corrected"):
        schemes = Schemes(parse_foam_text(f"""
            snGradSchemes {{ default {mode} {psi}; }}
            laplacianSchemes {{ default Gauss linear {mode} {psi}; }}
        """))
        sn = schemes.sn_grad("snGrad(q)")
        lap = schemes.laplacian("laplacian(k,q)")[1]
        grad = fvc.sn_grad(field, sn)
        if psi in (0, 1):
            assert torch.equal(grad, expected)
        torch.testing.assert_close(grad, expected, rtol=1e-12, atol=1e-12)
        raw = fvc.nonorth_correction(field)
        matrix = fvm.laplacian(gamma, field, lap, correction=raw)
        flux = gamma * m.magSf
        torch.testing.assert_close(matrix.flux(), expected * (flux[:, None] if vector else flux),
                                   rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(matrix.residual_field(), fvc.laplacian(gamma, field, sn),
                                   rtol=1e-10, atol=1e-7)


def _harmonic_error(psi):
    # ∆(x²−y²) = 0。すべての境界面の中心で解析値を指定する。
    m = block_fv_mesh(parse_foam_text(BLOCK), dtype=torch.float64)

    def exact(points):
        return 1e6 * (points[:, 0].square() - points[:, 1].square())

    fields = [make_patch_field(p, m, 1, {"type": "fixedValue", "value": ["uniform", 0.]})
              for p in m.patches]
    for pf in fields:
        pf.value = exact(m.Cf[pf.patch.slice])
    field = VolField("T", m, torch.zeros_like(m.V), fields)
    gamma = torch.ones_like(m.magSf)
    for _ in range(300):
        old = field.internal.clone()
        (-fvm.laplacian(gamma, field, f"limited {psi}")).solve({"solver": "direct"})
        if (field.internal - old).abs().max() < 1e-12:
            break
        field.internal = 0.2 * old + 0.8 * field.internal
    else:
        pytest.fail("explicit non-orthogonal correction did not converge")
    ref = exact(m.C)
    return float(torch.linalg.norm(field.internal - ref) / torch.linalg.norm(ref))


def test_limited_harmonic_diffusion():
    errors = [_harmonic_error(psi) for psi in (0, .2, .5, 1)]
    # 境界面では接線方向のずれを補正しない。この粗い格子では誤差は単調には減らない。
    assert max(errors) < 0.04
    assert errors[1] < errors[0] < errors[2] < errors[3]


def _poisson_error(refine, psi):
    # せん断した箱を単位立方体へ写し、T=Π sin²(q_i), q_i=π ξ_i の解析的な −∆T を与える。
    dims = f"({8*refine} {5*refine} {4*refine})"
    block = BLOCK.replace("(8 5 4)", dims).replace("(2 1 0.5)", "(1 1 1)")
    m = block_fv_mesh(parse_foam_text(block), dtype=torch.float64)
    grad_q = torch.pi * 1000 * m.C.new_tensor([[.25, -.75/4, -.8/6], [0, .5, 0], [0, 0, 1/1.5]])
    q = m.C @ grad_q.T
    w = torch.sin(q).square()
    exact = w.prod(dim=1)
    source = torch.zeros_like(exact)
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        source -= 2 * torch.cos(2*q[:, i]) * (grad_q[i] @ grad_q[i]) * w[:, j] * w[:, k]
        source -= 2 * torch.sin(2*q[:, i]) * torch.sin(2*q[:, j]) * (grad_q[i] @ grad_q[j]) * w[:, k]
    patches = [make_patch_field(p, m, 1, {"type": "fixedValue", "value": ["uniform", 0.]})
               for p in m.patches]
    field = VolField("T", m, torch.zeros_like(exact), patches)
    for _ in range(200):
        old = field.internal.clone()
        equation = -fvm.laplacian(torch.ones_like(m.magSf), field, f"limited {psi}") == source
        equation.solve({"solver": "direct"})
        if (field.internal - old).abs().max() < 2.e-11:
            break
        field.internal = .75 * field.internal + .25 * old
    else:
        pytest.fail("explicit non-orthogonal correction did not converge")
    return float((field.internal - exact).norm() / exact.norm())


def test_manufactured_diffusion_with_refinement():
    errors = [[_poisson_error(n, psi) for psi in (0., .2, .5, 1.)] for n in (1, 2)]
    for row in errors:
        assert row[0] > row[1] > row[2] > row[3]
    assert errors[1][-1] < .05
    assert errors[1][-1] < errors[0][-1] / 3.5
