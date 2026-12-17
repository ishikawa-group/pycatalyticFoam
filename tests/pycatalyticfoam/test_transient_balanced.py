"""非定常 BA の面補正、時間分割、反応器から連続式までの質量の受け渡し。"""

import pytest
import torch

from pycatalyticfoam import CatalyticFoam, transport
from pycatalyticfoam._species_limiter import species_weights, transient_correction
from pycatalyticfoam.transient import StepLog
from pyopenfoam import fvc

from ._cases import CASE, INLET_Y
from .test_diffusion_flux import channel


def pulse(n, co, *, consistent=True):
    s = channel(n, consistent=consistent)
    s.gas.mixture_diffusion = lambda T, p, X: torch.zeros_like(X)
    s.set_inlet(velocity=1., temperature=300., mass_fractions={"I": 1.})
    s.set_initial_conditions(velocity=(1., 0, 0), mass_fractions={"I": 1.})
    x = s.mesh.C[:, 0]
    a, b = ((x > .1) & (x < .28)).double(), ((x > .28) & (x < .36)).double()
    for y, v in zip(s.Y, (a, b, 1 - a - b)):
        y.assign(v)
        y.correct_boundary_conditions()
    s.set_time(end_time=10., delta_t=co/n, adjust_time_step=False)
    s.initialize()
    return s


@pytest.mark.parametrize("co", [.1, 1., 2., 5.])
@pytest.mark.parametrize("consistent", [False, True])
@pytest.mark.parametrize("donor", [False, True])
def test_balanced_pulse_transport(co, consistent, donor):
    s = pulse(60, co, consistent=consistent)
    m = s.mesh
    assert s.courant_number() == pytest.approx(co)
    mass = s.rho.cells * m.V
    for _ in range(8):
        s._store_old_time()
        old = mass @ s._Y_matrix()
        log = StepLog(0, s.dt, co)
        s.solve_species(True, log, species_limiter="balanced", limit_ba_correction=True, steady_ba_limit=donor)
        assert "steady_Yi" not in log.monitors
        assert log.monitors["transport_Y_min"] >= -2e-15
        assert log.monitors["transport_Y_max"] <= 1 + 2e-15
        Y = s._Y_matrix()
        assert (Y.sum(1) - 1).abs().max() < 5e-16
        outward = s.phi[m.n_internal_faces:] @ s._Y_bfaces()
        assert (mass @ Y - old + s.dt * outward).abs().max() < 1e-15


@pytest.mark.parametrize("reverse", [False, True])
def test_face_limit_includes_inert_and_preserves_balanced_flux(reverse):
    s = pulse(8, 1.)
    m = s.mesh
    ni = m.n_internal_faces
    x = m.C[:, 0]
    a, b = .45*x, .3*x**2
    for y, v in zip(s.Y, (a, b, 1 - a - b)):
        y.assign(v)
        y.correct_boundary_conditions()
    s._store_old_time()
    phi = -s.phi if reverse else s.phi
    g = [fvc.grad(y, None).internal for y in s.Y]
    w = species_weights(m, phi, s.Y, g, "balanced")
    up, small = transient_correction(m, phi, s.Y, w, s.rho_old, .01*s.dt, limit=True)
    _, large = transient_correction(m, phi, s.Y, w, s.rho_old, 100*s.dt, limit=True)
    Y = s._Y_matrix().T
    raw = phi[:ni] * (up[:ni] - w[:, :ni]) * (Y[:, m.neighbour] - Y[:, m.own_int])
    torch.testing.assert_close(small, raw, atol=0, rtol=0)
    _, exact = transient_correction(m, phi, s.Y, w, s.rho_old, 100*s.dt, limit=False)
    torch.testing.assert_close(exact, raw, atol=0, rtol=0)
    assert large.abs().max() > 0
    assert (large.abs() < raw.abs()).any()
    assert large.sum(0).abs().max() < 1e-16
    loss = torch.zeros_like(Y)
    loss.index_add_(1, m.own_int, large.clamp_min(0))
    loss.index_add_(1, m.neighbour, (-large).clamp_min(0))
    assert (loss*100*s.dt - Y*s.rho_old*m.V).max() < 1e-16


@pytest.mark.parametrize("algo", ["TransportReactionMomentum", "TransportReaction", "ReactionTransport",
                                  "ReactionTransportReaction", "ReactionTransportHybrid"])
def test_run_rebuilds_ba_each_outer_only_for_this_run(monkeypatch, algo):
    s = pulse(12, .1)
    s.settings.pimple.n_outer_correctors = 2
    s.pm.strang_algorithm = algo
    seen = []

    def record(*args, steady):
        assert steady  # 風上組成の制限だけを定常と共有する。
        seen.append(s._Y_matrix())
        return species_weights(*args, steady=steady)

    monkeypatch.setattr(transport, "species_weights", record)
    s.run(write=False, max_steps=2, limiter_strategy="balanced")
    assert len(seen) == 4 and not torch.equal(seen[0], seen[1])
    assert sum(s.J).abs().max() == 0
    assert s._frozen_weights is None
    s.step(limiter_strategy=None)
    assert len(seen) == 4
    assert "transport_Y_min" not in s.history[-1].monitors


def test_reject_unsupported_options_before_advancing():
    s = channel(5)
    with pytest.raises(ValueError, match="limiter_strategy"):
        s.run(limiter_strategy="freeze", write=False)
    with pytest.raises(ValueError, match="limiter_strategy"):
        s.run(limiter_strategy="balanced_steady", write=False)
    with pytest.raises(ValueError, match="limiter_strategy"):
        s.step(limiter_strategy="balanced_steady")
    with pytest.raises(ValueError, match="requires limiter_strategy"):
        s.run(limiter_strategy=None, limit_ba_correction=True)
    with pytest.raises(TypeError, match="limit_ba_correction"):
        s.step(limiter_strategy="balanced", limit_ba_correction=1)
    with pytest.raises(TypeError, match="bool"):
        s.step(couple_surface_mass="yes")
    with pytest.raises(ValueError, match="catalyst"):
        s.step(couple_surface_mass=True)
    s.settings.isat_heterogeneous.enabled = True
    with pytest.raises(NotImplementedError, match="ISAT"):
        s.step(limiter_strategy="balanced")
    s.settings.isat_heterogeneous.enabled = False
    s.pm.homogeneous_reactions = True
    s.settings.pimple.n_outer_correctors = 2
    with pytest.raises(ValueError, match="nOuterCorrectors"):
        s.step(limiter_strategy="balanced")
    s.pm.strang_algorithm = "ReactionTransport"
    with pytest.raises(ValueError, match="TransportReactionMomentum"):
        s.step(couple_surface_mass=True)
    s.pm.consistent_splitting = False
    with pytest.raises(ValueError, match="consistent_splitting"):
        s.step(limiter_strategy="balanced")
    assert not s.history and s.time == 0


def test_surface_mass_in_pressure_and_thermodynamic_density():
    s = CatalyticFoam.from_openfoam(CASE, consistent_diffusion=True, verbose=False, compile_chemistry=False)
    s.set_initial_conditions(temperature=573.15, velocity=(.5, 0, 0), mass_fractions=INLET_Y)
    s.set_physics(energy_equation=True)
    s.set_time(end_time=1e-6, delta_t=1e-6, adjust_time_step=False)
    s.initialize()
    g, = s.catalyst_groups()
    surf, topo = s.surface, g.topology

    def storage():
        z = s._theta_on_faces(topo.first_face)
        q = surf.site_concentrations(z, surf.site_density.expand(len(z), -1))
        return g.alfa * topo.area @ q @ surf.mw_all[surf.n_gas:surf.n_gas+surf.n_site]

    m0 = s.result().inventory()["mass"]
    initial = storage()
    r = s.run(write=False, limiter_strategy="balanced", couple_surface_mass=True)
    dm = s.history[-1].monitors["surface_gas_mass"]
    assert dm < -1e-13
    assert abs(float(storage() - initial) + dm) < 1e-20
    assert abs(r.inventory()["mass"] - m0 + s.dt*r.mass_balance()["net"] - dm) < 1e-16
    assert abs(r.inventory()["mass"] - float(s.rho.cells @ s.mesh.V)) < 1e-20
    assert sum(s.J).abs().max() < 1e-24
    assert "T" in s.history[-1].residuals
    assert "surface_gas_mass" in s.step().monitors
    assert "surface_gas_mass" not in s.step(couple_surface_mass=False).monitors


def test_run_initializes_catalyst_topology_before_validation():
    base = CatalyticFoam.from_openfoam(CASE, verbose=False)
    s = CatalyticFoam.create(base.mesh, base.mech, "N2", verbose=False, compile_chemistry=False)
    s.set_catalytic_wall("reactingWall")
    s.set_initial_conditions(temperature=573.15, mass_fractions=INLET_Y)
    s.set_inlet(velocity=1., temperature=573.15, mass_fractions=INLET_Y)
    s.set_outlet()
    s.set_time(end_time=1e-8, delta_t=1e-8, adjust_time_step=False)
    s.run(write=False, couple_surface_mass=True)
    assert s.history[0].monitors["surface_gas_mass"] < 0


@pytest.mark.parametrize("algo", ["TransportReactionMomentum", "TransportReaction", "ReactionTransport",
                                  "ReactionTransportReaction", "ReactionTransportHybrid"])
def test_split_advances_coverages_and_carries_diffusion_into_energy(algo):
    s = CatalyticFoam.from_openfoam(CASE, consistent_diffusion=True, verbose=False, compile_chemistry=False)
    s.set_initial_conditions(temperature=573.15, velocity=(1., 0, 0), mass_fractions=INLET_Y)
    s.set_physics(strang_algorithm=algo, energy_equation=True)
    s.set_time(end_time=2e-7, delta_t=1e-7, adjust_time_step=False)
    s.initialize()
    initial = s._catalytic_theta()
    s.run(write=False, limiter_strategy="balanced", couple_surface_mass=False)
    assert len(s.history) == 2
    assert (s._catalytic_theta() - initial).abs().max() > 0
    assert s.T.internal.max() > 573.15
    assert (s._Y_matrix().sum(1) - 1).abs().max() < 1e-15
    assert max(float(j.abs().max()) for j in s.J) > 0
    assert sum(s.J).abs().max() < 1e-24
    assert all("transport_Y_min" in log.monitors for log in s.history)


def test_default_outflow_limit_and_opt_out(monkeypatch):
    s = pulse(12, .1)
    limits = []

    def record(*args, **kwargs):
        limits.append(kwargs["limit"])
        return transient_correction(*args, **kwargs)

    monkeypatch.setattr(transport, "transient_correction", record)
    s.run(write=False, max_steps=2, limiter_strategy="balanced", limit_ba_correction=True)
    s.step(limiter_strategy="balanced")
    s.step()
    s.step(limit_ba_correction=False)
    s.step(limiter_strategy=None)
    assert limits == [True, True, True, True, False]


def test_auto_diffusion_is_restored_if_callback_fails():
    s = pulse(12, .1, consistent=None)
    div = s.settings.fv_schemes["divSchemes"]
    original = div["div(Jc,Yi)"]

    def stop(solver):
        assert solver.consistent_diffusion
        assert solver.schemes.div("div(Jc,Yi)").name == "linear"
        raise RuntimeError("stop after transport")

    with pytest.raises(RuntimeError, match="stop after transport"):
        s.run(callback=stop, max_steps=1, write=False)
    assert not s.consistent_diffusion and div["div(Jc,Yi)"] is original
    assert not s.step(limiter_strategy=None).ba_outer
