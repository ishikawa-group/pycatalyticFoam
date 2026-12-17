"""定常の拡散流束の反復。粗いセルから薄いセルに流れ込む極限を検査する。"""

import math

import pytest
import torch

from pycatalyticfoam import CatalyticFoam
from pycatalyticfoam.steady import solve_steady
from pycatalyticfoam.transient import StepLog
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

from ._cases import ROOT, plug_flow


@pytest.mark.parametrize("beta", [-0.1, math.inf, math.nan])
def test_invalid_diffusion_damping(beta):
    with pytest.raises(ValueError, match="diffusion_damping"):
        solve_steady(None, limiter_strategy="balanced", diffusion_damping=beta)


def test_diffusion_damping_requires_deferred():
    with pytest.raises(ValueError, match="diffusion_damping"):
        solve_steady(None, limiter_strategy="freeze", diffusion_damping=0.5)


def test_squared_ser_requires_steady_residual():
    with pytest.raises(ValueError, match="squared_steady_ser"):
        solve_steady(None, limiter_strategy="freeze", squared_steady_ser=True)


@pytest.mark.parametrize("energy", [False, True])
def test_squared_ser_uses_returned_residual_and_original_growth_bounds(tmp_path, energy):
    s = plug_flow(tmp_path, "ser", energy=energy)
    with pytest.warns(UserWarning, match="not converged"):
        logs = s.solve_steady(limiter_strategy="balanced", diffusion_damping=0.5, squared_steady_ser=True,
                              pseudo_dt=1e-5, growth=1.6, max_pseudo_dt=1e-4, max_iterations=8)
    assert logs[0].pseudo_dt == logs[1].pseudo_dt == 1e-5
    r = [max(h.residual, h.monitors.get("T_residual", 0.)) for h in logs]
    for i in range(1, len(logs) - 1):
        scale = min(1.6, max(0.5, (r[i-1] / r[i])**2))
        assert logs[i+1].pseudo_dt == pytest.approx(min(1e-4, logs[i].pseudo_dt * scale), rel=1e-12, abs=0)


def test_mixture_feedback_on_a_thin_cell(tmp_path):
    # 幅 H と h の直交 2 セル。φ=0 の風上は owner。初期値は右セルだけ平衡値からずらす。
    mesh = block_fv_mesh(parse_foam_text("""
        vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1));
        blocks (hex (0 1 2 3 4 5 6 7) (2 1 1) simpleGrading (0.08333333333333333 1 1));
        patches (patch inlet ((0 4 7 3)) patch outlet ((1 2 6 5))
                 wall sides ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)));
    """))
    mech = Mechanism.from_opensmoke(ROOT / "tutorials/case_homohet/kinetic/kinetics")
    s = CatalyticFoam.create(mesh, mech, inert_species="N2", case_dir=tmp_path, verbose=False)
    feed = {"CO2": 0.564, "H2": 0.077, "N2": 0.359}
    s.set_physics(heterogeneous_reactions=False, homogeneous_reactions=False, energy_equation=False)
    s.set_initial_conditions(temperature=700., pressure=1e5, velocity=(0, 0, 0), mass_fractions=feed)
    s.set_inlet(velocity=0., temperature=700., mass_fractions=feed)
    s.set_outlet(pressure=1e5)
    s.set_wall("sides")
    s.initialize()
    s.dt = math.inf
    y0 = s._Y_matrix()[0]
    d = s.Dmix.cells[0]
    eta = y0 @ (1 - d[s.inert_index] / d)
    # 勾配から作る Jc の微分は種方向に階数 1。固有ベクトルは輸送種の Y_i / D_i に比例。
    v = y0 * d[s.inert_index] / d
    v[s.inert_index] = 0
    v[s.inert_index] = -v.sum()
    eps = 1e-7
    gains = []
    initial = []
    for beta in (0., 0.5):
        for i, y in enumerate(s.Y):
            y.assign(torch.stack([y0[i], y0[i] + eps * v[i]]))
            y.correct_boundary_conditions()
            y.store_old_time()
        s.update_properties()
        log = StepLog(0, s.dt, 0)
        s.solve_species(True, log, deferred=True, species_limiter="balanced", diffusion_damping=beta)
        initial.append(log.monitors["steady_Yi"])
        ratio = mesh.V[0] / mesh.V[1]
        gain = (beta + 0.5 * ratio * eta) / (1 + beta)
        gains.append(float(gain))
        torch.testing.assert_close((s._Y_matrix()[1] - y0) / eps, gain * v, rtol=2e-5, atol=1e-7)
    assert gains[0] < -1 < gains[1] < 0
    assert initial[0] == initial[1]


def test_steady_passes_damping_to_all_species_steps(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "damping", energy=True)
    original = s.solve_species
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["diffusion_damping"])
        return original(*args, **kwargs)

    monkeypatch.setattr(s, "solve_species", record)
    with pytest.warns(UserWarning, match="not converged"):
        s.solve_steady(limiter_strategy="balanced", diffusion_damping=0.5, max_iterations=2)
    assert calls == [0.5, 0.5]
    assert s._frozen_weights is None


def test_internal_face_damping_is_conservative_and_zero_at_current_state(tmp_path, monkeypatch):
    s = plug_flow(tmp_path, "increment")
    y = s.Y[s.species.index("O2")]
    shift = 0.2 * y.internal[0]
    y.internal[0] -= shift
    s.Y[s.inert_index].internal[0] += shift
    for field in s.Y:
        field.correct_boundary_conditions()
        field.store_old_time()
    s.update_properties()
    matrices = []

    def capture(mats, controls):
        matrices.append(next(m for _, m in mats if m.psi is y))
        return []

    monkeypatch.setattr(s, "_solve_batched", capture)
    for beta in (0., 0.5):
        s.solve_species(True, StepLog(0, s.dt, 0), deferred=True, species_limiter="balanced", diffusion_damping=beta)
    base, damped = matrices

    def difference():
        return (damped.residual_field() - base.residual_field()) * s.mesh.V

    torch.testing.assert_close(difference(), torch.zeros_like(y.internal), rtol=0, atol=1e-20)
    y.internal[0] += 0.002
    change = difference()
    assert change[0] > 0
    assert change[1:].max() <= 1e-20
    assert abs(float(change.sum())) < 1e-20
