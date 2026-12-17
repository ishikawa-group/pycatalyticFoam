"""エネルギー輸送における拡散エンタルピーの陰的処理。"""

import pytest
import torch

from pyopenfoam.matrix import FvMatrix

from ._cases import plug_flow


def _diffusion_enthalpy_internal(s, T):
    """拡散の運ぶエンタルピー Σ_i [∇·(J_i h_i) − h_i ∇·J_i] の内部面の分（体積積分、h は風上）。J は止めたまま。"""
    m = s.mesh
    ni = m.n_internal_faces
    own, nei = m.own_int, m.neighbour
    h = s.gas.h_species_mass(T)
    out = torch.zeros(m.n_cells, dtype=T.dtype)
    for i, Ji in enumerate(s.J):
        J = Ji[:ni]
        hf = torch.where(J > 0, h[own, i], h[nei, i])
        out = out.index_add(0, own, J * hf - h[own, i] * J).index_add(0, nei, -J * hf + h[nei, i] * J)
    return out


def test_diffusion_enthalpy_operator_is_the_temperature_derivative(tmp_path):
    """定常解法で陰に入れる A は、拡散の運ぶエンタルピー（陽的）の温度についての微分（差分と一致）で、
    A (T − T_k) は T = T_k で 0。"""
    from pyopenfoam.solvers import ldu_matvec

    s = plug_flow(tmp_path, "mde", energy=True)
    s.solve_steady(max_iterations=3)  # 壁の近くに組成の勾配を作る（s.J は最後の反復の拡散流束）
    T = s.T.internal.clone()
    A = s._diffusion_enthalpy_operator()
    assert torch.allclose(ldu_matvec(A.addressing, A.diag, A.lower, A.upper, T), A.source, rtol=1e-12, atol=0)
    assert bool((A.diag >= 0).all()) and bool((A.lower <= 0).all()) and bool((A.upper <= 0).all())
    g = torch.Generator().manual_seed(0)
    dT = 1e-3 * (torch.rand(T.shape, generator=g, dtype=T.dtype) - 0.5)
    fd = _diffusion_enthalpy_internal(s, T + dT) - _diffusion_enthalpy_internal(s, T)
    lin = ldu_matvec(A.addressing, A.diag, A.lower, A.upper, dT)
    assert float(fd.abs().max()) > 0
    assert float((fd - lin).abs().max()) < 1e-6 * float(fd.abs().max())


def test_diffusion_enthalpy_operator_does_not_change_the_steady_answer(tmp_path):
    """A (T − T_k) を入れても外しても、収束した答えは同じ（安定にするだけ）。"""
    out = {}
    for implicit in (True, False):
        s = plug_flow(tmp_path, f"mde{implicit}", upwind=True, homogeneous=True, energy=True)
        if not implicit:
            s._diffusion_enthalpy_operator = lambda s=s: FvMatrix(s.T)
        logs = s.solve_steady(pseudo_dt=0.1, max_iterations=120, tol=2e-7, surface_tol=1e-6,
                              limiter_strategy="freeze", gas_jacobian="mass_action")
        assert logs[-1].residual < 2e-7 and logs[-1].monitors["T_residual"] < 2e-7
        r = s.result()
        out[implicit] = (r.conversion("H2"), float(s.T.internal.max()), float(s.T.internal.mean()))
    assert out[True][0] == pytest.approx(out[False][0], rel=1e-5)
    assert out[True][1] == pytest.approx(out[False][1], abs=1e-3)
    assert out[True][2] == pytest.approx(out[False][2], abs=1e-3)
