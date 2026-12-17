"""PIMPLE、SIMPLE と SIMPLEC の勾配、収束と圧力残差。"""

import pytest
import torch

from pycatalyticfoam.flow import _simple_pressure
from pycatalyticfoam.transient import StepLog
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.meshgen import block_fv_mesh

from ._cases import plug_flow


@pytest.mark.parametrize("linear,consistent", [(True, True), (False, True), (True, False)])
def test_simple_reuses_only_current_linear_gradients(tmp_path, linear, consistent):
    """reuse_gradients は同じ反復の Gauss linear 勾配だけを使い回し、結果はビット単位で変わらない
    （linear_gradients=False では fvSchemes の Gauss upwind phi の grad(U) を使い回さない）。"""
    fields = []
    for reuse in (False, True):
        s = plug_flow(tmp_path, f"grad_{reuse}", upwind=True)
        for key in ("grad(U)", "grad(p)"):
            s.settings.fv_schemes["gradSchemes"][key] = ["Gauss", "upwind", "phi"]
        s.settings.pimple.n_non_orthogonal_correctors = 1
        s.update_properties()
        for _ in range(2):
            s.simple_step(consistent=consistent, linear_gradients=linear, reuse_gradients=reuse)
        fields.append((s.U.internal, s.p.internal, s.phi))
    torch.testing.assert_close(*fields, rtol=0, atol=0)


def test_simple_and_simplec_reach_the_same_flow(tmp_path):
    """SIMPLE（U 0.7・p 0.3）と SIMPLEC（U 0.7・p 1）は同じ流れに収束する。

    収束した解は U の緩和係数には依る（OpenFOAM と同じく、Rhie–Chow の項に緩和後の rAU が入る。
    0.7 と 0.9 で 7e-4 程度）が、SIMPLE と SIMPLEC の違いには依らない（実測 1e-7 程度）。"""
    flows = []
    for consistent, alpha_p in ((True, 1.0), (False, 0.3)):
        s = plug_flow(tmp_path, f"simple_{consistent}", upwind=True)
        n = s._simple_flow(1e-6, 3000, consistent, 0.7, alpha_p, "test")
        assert n < 3000
        flows.append(s.U.internal.clone())
    assert float((flows[0] - flows[1]).norm() / flows[0].norm()) < 1e-5


@pytest.mark.parametrize("consistent", [False, True])
def test_simple_linear_gradients_on_3d_duct(tmp_path, consistent):
    """出口の一角を 0.15 mm 高くした 3 次元流路。grad(U) だけ線形だと U の残差が約 2e-3 で止まる。"""
    mesh = block_fv_mesh(parse_foam_text("""
        convertToMeters 0.001;
        vertices ((0 0 0) (6 0 0) (6 2 0) (0 2 0) (0 0.5 2) (6 0.5 2) (6 2.5 2.15) (0 2.5 2));
        blocks (hex (0 1 2 3 4 5 6 7) (12 5 5) simpleGrading (1 1 1));
        boundary
        (
            inlet { type patch; faces ((0 4 7 3)); }
            outlet { type patch; faces ((1 2 6 5)); }
            inertWall { type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1)); }
            reactingWall { type wall; faces ((4 5 6 7)); }
        );
    """))
    s = plug_flow(tmp_path, "duct", mesh=mesh)
    for key in ("grad(U)", "grad(p)"):
        s.settings.fv_schemes["gradSchemes"][key] = ["Gauss", "upwind", "phi"]
    s.set_physics(heterogeneous_reactions=False)
    s.run_steady(write=False, flow_solver="simple", simple_consistent=consistent, simple_iterations=300)
    assert max(s.history[-1].residuals.values()) < 1e-5
    assert s.schemes.grad("grad(U)").name == s.schemes.grad("grad(p)").name == "upwind"
    assert s.schemes.div("div(phi,U)").name == "upwind"


def test_simple_can_use_case_gradients(tmp_path):
    s = plug_flow(tmp_path, "case_gradients")
    for key in ("grad(U)", "grad(p)"):
        s.settings.fv_schemes["gradSchemes"][key] = ["Gauss", "upwind", "phi"]
    s.set_physics(heterogeneous_reactions=False)
    with pytest.warns(UserWarning) as caught:
        s.run_steady(write=False, flow_solver="simple", simple_iterations=1, simple_linear_gradients=False)
    for key in ("grad(U)", "grad(p)"):
        assert any(f"{key} uses Gauss upwind" in str(w.message) for w in caught)
    ref = plug_flow(tmp_path, "linear_gradients")
    ref.simple_step()
    assert not torch.allclose(s.U.internal, ref.U.internal)


def test_simple_reports_first_pressure_residual(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "nonorth")
    s.settings.pimple.n_non_orthogonal_correctors = 2
    initial = []
    solve = FvMatrix.solve

    def record(eqn, *args, **kwargs):
        perf = solve(eqn, *args, **kwargs)
        if eqn.psi.name == s.p.name:  # SIMPLE は差圧の場を解く
            initial.append(perf[0].initial_residual)
        return perf

    monkeypatch.setattr(FvMatrix, "solve", record)
    log = s.simple_step()
    assert len(initial) == 3 and initial[0] > initial[-1]
    assert log.residuals["p"] == initial[0]


def test_simple_pressure_shifts_values_but_not_gradients(tmp_path):
    s = plug_flow(tmp_path, "shift")
    s._set_bc(s.p, "inlet", {"type": "inletOutlet", "inletValue": ["uniform", 101327.]})
    s._set_bc(s.p, "inertWall", {"type": "fixedGradient", "gradient": ["uniform", 0.5]})
    s.p.correct_boundary_conditions()
    q, ref = _simple_pressure(s.p)
    assert ref == 101325. and (q.patch_field("outlet").value == 0.).all()
    assert (q.patch_field("inlet").inlet_value == 2.).all()
    assert (s.p.patch_field("inlet").inlet_value == 101327.).all()
    assert (q.patch_field("inertWall").gradient == 0.5).all()
    q.internal[0] += 1.
    assert s.p.internal[0] == ref


def test_simple_pressure_retains_only_unchanged_cell_values(tmp_path):
    s = plug_flow(tmp_path, "remainder")
    previous = torch.full_like(s.p.internal, 1.e-12)
    assert (101325. + previous == 101325.).all()
    saved = s.p.internal, previous
    s.p.internal[0] += 1.
    q, _ = _simple_pressure(s.p, saved)
    assert q.internal[0] == 1.
    assert torch.equal(q.internal[1:], previous[1:])
    s.p.assign(s.p.internal.clone())
    q, _ = _simple_pressure(s.p, saved)
    assert (q.internal[1:] == 0.).all()


@pytest.mark.parametrize("legacy", [False, True])
def test_pimple_solves_for_relative_pressure_and_preserves_old_time(tmp_path, monkeypatch, legacy):
    s = plug_flow(tmp_path, "relative")
    s.set_physics(heterogeneous_reactions=False)
    s.settings.pimple.n_non_orthogonal_correctors = 1
    absolute = s.p
    old = absolute.internal.clone()
    solve = FvMatrix.solve
    calls = []

    def record(eqn, controls, *args, **kwargs):
        if eqn.psi.name == absolute.name:
            assert eqn.psi is not absolute
            assert eqn.psi.patch_field("outlet").value.count_nonzero() == 0
            assert absolute.patch_field("outlet").value.eq(101325.).all()
            assert eqn.psi.internal.abs().max() < 100.
            calls.append(controls["relTol"])
        return solve(eqn, controls, *args, **kwargs)

    monkeypatch.setattr(FvMatrix, "solve", record)
    s.step(**({"limiter_strategy": None} if legacy else {}))
    assert calls == [0.1, 0.1, 0, 0]
    assert s.p is absolute and torch.equal(s.p.old.internal, old)
    assert torch.equal(s.p.internal, s._last_pimple_pressure[1] + 101325.)
    torch.testing.assert_close(s.rho.cells, s.psi.cells * s.p.internal, rtol=0., atol=0.)


@pytest.mark.parametrize("corrector", ["of9", "of14"])
def test_closed_pimple_pressure_uses_absolute_density_and_time_derivative(tmp_path, corrector):
    s = plug_flow(tmp_path, "closed")
    s.pressure_corrector = corrector
    for name in ("inlet", "outlet"):
        s.set_wall(name)
    s.set_initial_conditions(velocity=(0., 0., 0.))
    s.set_time(end_time=1e-6, delta_t=1e-8, adjust_time_step=False)
    s.initialize()
    s._store_old_time()
    old = s.p.old.internal.clone()
    # 固定圧境界なし。反復の初期圧力が旧時刻と異なっても、質量源に見合う圧力に戻る。
    s.p.assign(old + 3.)
    log = StepLog(s.dt, s.dt, 0.)
    momentum = s.solve_momentum(True, log)
    s.correct_pressure(momentum, True, log, density_change=1.25 * s.psi.cells)
    torch.testing.assert_close(s.p.internal, old + 1.25, rtol=0., atol=1e-8)
    assert torch.equal(s.p.old.internal, old)
    assert log.linear_failure is None
