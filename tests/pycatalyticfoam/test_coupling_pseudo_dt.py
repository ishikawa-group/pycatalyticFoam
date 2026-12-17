"""流れの更新後だけ滞留時間で化学の初期刻みを指定する。"""

import math

import pytest

from pycatalyticfoam import CatalyticFoam

from ._cases import plug_flow


@pytest.mark.parametrize("fraction", [0.0, -0.5, math.inf, math.nan])
def test_bad_fraction_fails_before_initialization(fraction):
    with pytest.raises(ValueError, match="coupling_residence_fraction"):
        CatalyticFoam.run_steady(None, coupling_residence_fraction=fraction)


@pytest.mark.parametrize("fraction", [None, 0.01, 0.05, 0.2])
def test_coupling_uses_current_inventory_and_only_outgoing_boundary_flux(tmp_path, monkeypatch, fraction):
    s = plug_flow(tmp_path, "restart")
    mass = float((s.rho.cells * s.mesh.V).sum())
    dt = s.dt
    calls = []

    def flow(*args, **kwargs):
        # 内部面の大きい流束、入口、逆流する出口の一部は分母に入らない。
        s.phi.fill_(1e3)
        boundary = s.phi[s.mesh.n_internal_faces:]
        boundary.zero_()
        boundary[:4] = boundary.new_tensor([-3., 2., -1., 2.]) * mass
        if len(calls) == 2:
            s.rho.cells.mul_(1.5)
            boundary.mul_(0.5)
        if len(calls) == 3:
            boundary.zero_()

    def chemistry(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(s, "_simple_flow", flow)
    monkeypatch.setattr(s, "solve_steady", chemistry)
    opts = {} if fraction is None else {"coupling_residence_fraction": fraction}
    s.run_steady(flow_solver="simple", write=False, coupling_cycles=3, coupling_tol=0,
                 limiter_strategy="balanced", pseudo_dt=1e-4, max_pseudo_dt=0.1, **opts)
    expected = [1e-4] * 4
    if fraction is not None:
        expected[1:3] = [fraction / 4, min(0.75 * fraction, 0.1)]
    assert [kw["pseudo_dt"] for kw in calls] == pytest.approx(expected)
    assert all(kw["limiter_strategy"] == "balanced" for kw in calls)
    assert all("coupling_residence_fraction" not in kw for kw in calls)
    assert s.dt == dt


def test_residence_fraction_reaches_steady_history_only_after_flow_update(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "history", energy=True)
    monkeypatch.setattr(s, "_simple_flow", lambda *args, **kwargs: None)
    outflow = float(s.phi[s.mesh.n_internal_faces:].clamp_min(0).sum())
    expected = 0.05 * float((s.rho.cells * s.mesh.V).sum()) / outflow
    dt = s.dt
    with pytest.warns(UserWarning, match="not converged"):
        s.run_steady(flow_solver="simple", write=False, pseudo_dt=1e-5, max_iterations=1, coupling_cycles=1,
                     limiter_strategy="balanced", coupling_residence_fraction=0.05)
    assert [h.pseudo_dt for h in s.steady_history] == pytest.approx([1e-5, expected])
    assert s.dt == dt
