"""面での混合平均拡散。行列から独立に流量を取り出して熱・化学種の式と照合する。"""

import math
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam import CatalyticFoam
from pycatalyticfoam._diffusion import FaceDiffusion, face_fractions
from pycatalyticfoam.transient import StepLog
from pycatalyticfoam.transport import CellFace
from pyopenfoam import fvc, fvm
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.meshgen import block_fv_mesh

from ._cases import CASE
from .mock_mechanism import MockGas, MockMechanism


class ThreeGas(MockGas):
    def __init__(self):
        super().__init__(["A", "B", "I"], [28.0] * 3)
        self.composition = [[1, 0], [0, 1], [1, 0]]
        self.element_names = ["X", "Z"]

    def mixture_diffusion(self, T, p, X):
        return T.new_tensor([1e-5, 2e-5, 4e-5]).expand_as(X)

    def h_species_mass(self, T):
        return T[:, None] * T.new_tensor([1000., 1300., 900.])

    def cp_molar_species(self, T):
        return self.h_species_mass(torch.ones_like(T)) * self.mw


def channel(n, *, shear=0., consistent=True, energy=False, batched=False):
    mesh = block_fv_mesh(parse_foam_text(f"""
        vertices ((0 0 0) (1 0 0) ({1+shear} 1 0) ({shear} 1 0)
                  (0 0 1) (1 0 1) ({1+shear} 1 1) ({shear} 1 1));
        blocks (hex (0 1 2 3 4 5 6 7) ({n} {3 if shear else 1} 1) simpleGrading (1 1 1));
        patches (patch inlet ((0 4 7 3)) patch outlet ((1 2 6 5))
                 wall side ((0 1 5 4) (3 7 6 2)) empty frontBack ((0 3 2 1) (4 5 6 7)));
    """))
    s = CatalyticFoam.create(mesh, MockMechanism(ThreeGas()), "I", verbose=False,
                              consistent_diffusion=consistent, batched_species=batched)
    s.set_physics(homogeneous_reactions=False, heterogeneous_reactions=False, energy_equation=energy)
    feed = {"A": .2, "B": .3, "I": .5}
    s.set_inlet(velocity=0., temperature=300., mass_fractions=feed)
    s.set_initial_conditions(temperature=300., mass_fractions=feed)
    s.set_outlet()
    s.set_wall("side")
    s.set_time(end_time=10., delta_t=2., adjust_time_step=False)
    if batched:
        s.settings.fv_solution["solvers"]["YiFinal"]["tolerance"] = 1e-13
    else:
        for name in ("YiFinal", "TFinal"):
            s.settings.fv_solution["solvers"][name] = {"solver": "direct"}
    s.initialize()
    return s


def mixed(s):
    x = s.mesh.C[:, 0]
    a, b = .2 + .08 * x, .3 + .03 * torch.sin(4 * x)
    for y, v in zip(s.Y, (a, b, 1 - a - b)):
        y.assign(v)
    s.T.assign(300 + 20 * x)
    s.update_properties()
    s._store_old_time()


def faces(s):
    gamma = CellFace(s.rho.cells[:, None] * s.Dmix.cells, s.rho.bfaces[:, None] * s.Dmix.bfaces)
    return FaceDiffusion(s, gamma, [fvc.grad(y, s._grad_weights("grad(Yi)")).internal for y in s.Y])


@pytest.mark.parametrize("sn", ["orthogonal", "uncorrected", "corrected"])
@pytest.mark.parametrize("scheme", ["linear", "limitedLinear01 1", "upwind"])
def test_all_faces_match_species_matrices(sn, scheme):
    s = channel(5, shear=.4)
    s.settings.fv_schemes["laplacianSchemes"]["default"] = ["Gauss", "linear", sn]
    s.settings.fv_schemes["divSchemes"]["div(Jc,Yi)"] = parse_foam_text(f"x Gauss {scheme};")["x"]
    mixed(s)
    m = s.mesh
    f = faces(s)
    assert f.sn == sn and f.Jc.abs().max() > 0
    assert (sum(face_fractions(s, f.weights)) - 1).abs().max() < 5e-16
    if sn == "corrected":
        assert f.correction[0].abs().max() > 0
    for i, y in enumerate(s.Y):
        lap = fvm.laplacian(f.gamma[i], y, sn)
        actual = fvm.div(f.Jc, y, f.weights).flux() - lap.flux()
        torch.testing.assert_close(f.flux[i], actual, atol=1e-19, rtol=0.)
        for name in ("outlet", "side", "frontBack"):
            assert f.flux[i][m.patch(name).slice].count_nonzero() == 0
    assert sum(f.flux).abs().max() < 5e-21
    assert f.flux[0][m.patch("inlet").slice].abs().max() > 0


def test_option_and_explicit_scheme():
    with pytest.raises(TypeError, match="consistent_diffusion"):
        channel(4, consistent="off")
    assert channel(4).schemes.div("div(Jc,Yi)").name == "linear"
    assert channel(4, consistent=False).schemes.div("div(Jc,Yi)").name == "linear"
    s = CatalyticFoam.from_openfoam(CASE, consistent_diffusion=True, verbose=False)
    assert s.schemes.div("div(Jc,Yi)").name == "linear"
    assert s._lap_sn("laplacian((rho*Dmix),Yi)") == "corrected"
    s._store_old_time()
    s.solve_species(True, StepLog(0, s.dt, 0))
    assert sum(s.J).abs().max() < 1e-21
    for name in ("reactingWall", "outlet", "inertWall"):
        assert all(j[s.mesh.patch(name).slice].count_nonzero() == 0 for j in s.J)


def test_invalid_boundary_is_not_renormalized():
    s = channel(5)
    s.Y[0].patch_field("inlet").value += .01
    with pytest.raises(ValueError, match="sum to one"):
        faces(s)
    assert float(s.Y[0].patch_field("inlet").value[0]) == pytest.approx(.21)


@pytest.mark.parametrize("batched", [False, True])
def test_transient_uses_solved_flux_in_energy(monkeypatch, batched):
    s = channel(6, shear=.4, energy=True, batched=batched)
    mixed(s)
    m = s.mesh
    initial = faces(s)
    s.solve_species(True, StepLog(0, s.dt, 0))
    assert max((a-b).abs().max() for a, b in zip(initial.flux, s.J)) > 1e-12
    assert sum(s.J).abs().max() < 1e-19
    assert (s._Y_matrix().sum(1) - 1).abs().max() < 5e-16
    # φ=0。線形解の変化から逆算した流出量を、温度式に渡すものとセルごとに比べる。
    heat = torch.zeros_like(m.V)
    for i, (y, j) in enumerate(zip(s.Y, s.J)):
        rate = (s.rho.cells * y.internal - s.rho_old * y.old.internal) * m.V / s.dt
        torch.testing.assert_close(rate, -fvc.surface_sum_div(m, j), rtol=0., atol=1e-13)
        h = s.h_species.cells[:, i]
        hf = torch.cat([torch.where(j[:m.n_internal_faces] >= 0, h[m.own_int], h[m.neighbour]),
                        s.h_species.bfaces[:, i]])
        heat += fvc.surface_sum_div(m, j * hf) - h * fvc.surface_sum_div(m, j)
    assert heat.abs().max() > 0
    base = s.cp.cells * fvm.ddt(s.T, s.dt, s.rho.cells, s.rho_old)
    base = base - fvm.laplacian(s.lam.face(m), s.T, "corrected")
    captured = []
    monkeypatch.setattr(FvMatrix, "solve", lambda a, *args: captured.append(a) or [SimpleNamespace(initial_residual=0.)])
    s.solve_energy(True, StepLog(0, s.dt, 0))
    torch.testing.assert_close(base.source - captured[0].source, heat, atol=3e-12, rtol=0.)


def manufactured(n, consistent=True, relaxation=.5):
    """固定組成の両端、一定密度。解析的な div J を体積ソースとして定常式を解く。"""
    s = channel(n, consistent=consistent)
    m = s.mesh
    a = m.V.new_tensor([.2, .3, .5])
    b = m.V.new_tensor([.1, -.06, -.04])
    c = m.V.new_tensor([.05, .02, -.07])
    s.set_inlet("outlet", velocity=0., temperature=300., mass_fractions=dict(zip(s.species, a + b)))
    s.update_properties()
    gamma = s.rho.cells[0] * s.Dmix.cells[0]

    def exact(x):
        x = x[:, None]
        Y = a + b * x + c * torch.sin(math.pi * x)
        yp = b + math.pi * c * torch.cos(math.pi * x)
        ypp = -math.pi**2 * c * torch.sin(math.pi * x)
        fc = (yp * gamma).sum(1, keepdim=True)
        return Y, -gamma * yp + Y * fc, -gamma * ypp + yp * fc + Y * (ypp * gamma).sum(1, keepdim=True)

    target, _, source = exact(m.C[:, 0])
    s._species_source = source, torch.zeros_like(source)
    s._clamp_species = False
    s.dt = math.inf
    s._store_old_time()
    for _ in range(80):
        before = s._Y_matrix()
        s.solve_species(True, StepLog(0, s.dt, 0))
        if (s._Y_matrix() - before).abs().max() < 2e-13:
            break
        # I が最速のため、全量更新だと境界を含む低周波モードが不安定。
        for i, y in enumerate(s.Y):
            y.assign(torch.lerp(before[:, i], y.internal, relaxation))
    else:
        raise AssertionError("manufactured solution did not converge")
    ni = m.n_internal_faces
    jf = exact(m.Cf[:ni, 0])[1] * m.Sf[:ni, :1]
    err_y = s._Y_matrix() - target
    err_j = torch.stack(s.J, dim=1)[:ni] - jf
    return float(err_y.square().mean().sqrt()), float(err_j.square().mean().sqrt())


def test_manufactured_solution_second_order():
    errors = [manufactured(n) for n in (8, 16, 32, 64)]
    for column in zip(*errors):
        assert min(math.log2(a/b) for a, b in pairwise(column)) > 1.9


def test_step_closed_channel():
    s = channel(10)
    mixed(s)
    s.set_wall("inlet")
    s.set_wall("outlet")
    s.T.assign(torch.full_like(s.T.internal, 300.))
    s.initialize()
    initial = s._Y_matrix()
    for _ in range(3):
        mass = s.mesh.V * s.rho.cells
        before = mass @ s._Y_matrix()
        # step の後段で圧力が更新される。輸送が使うのは連続の式で更新した質量。
        transported = mass - s.dt * fvc.surface_sum_div(s.mesh, s.phi)
        s.step()
        assert sum(s.J).abs().max() < 5e-21
        torch.testing.assert_close(before, transported @ s._Y_matrix(), atol=1e-14, rtol=0.)
    assert (initial - s._Y_matrix()).abs().max() > 1e-6


def test_incompatible_transient_boundaries_are_rejected():
    s = channel(4)
    s._set_bc(s.Y[2], "inlet", {"type": "zeroGradient"})
    s._store_old_time()
    with pytest.raises(ValueError, match="coefficients must match"):
        s.solve_species(True, StepLog(0, s.dt, 0))


def test_steady_residual_shares_flux_with_heat(monkeypatch):
    s = channel(6, shear=.35, energy=True)
    mixed(s)
    m = s.mesh
    s._species_source = (torch.zeros_like(s._Y_matrix()), torch.zeros_like(s._Y_matrix()))
    s._energy_source = (torch.zeros_like(s.T.internal), torch.zeros_like(s.T.internal))
    s.dt = math.inf
    captured = {}

    def record(matrix, controls):
        captured[matrix.psi.name] = matrix._apply(matrix.psi.internal) - matrix._full_source()
        return [SimpleNamespace(initial_residual=0.)]

    monkeypatch.setattr(FvMatrix, "solve", record)
    log = StepLog(0., s.dt, 0.)
    s.solve_species(True, log, deferred=True, species_limiter="balanced", diffusion_damping=.5)
    assert sum(s.J).abs().max() < 5e-21
    s.solve_energy(True, log, deferred=True)
    heat = torch.zeros_like(m.V)
    for i, (y, j) in enumerate(zip(s.Y, s.J)):
        if i != s.inert_index:
            torch.testing.assert_close(captured[y.name], fvc.surface_sum_div(m, j), rtol=0., atol=1e-19)
        h = s.h_species.cells[:, i]
        hf = torch.cat([torch.where(j[:m.n_internal_faces] >= 0, h[m.own_int], h[m.neighbour]),
                        s.h_species.bfaces[:, i]])
        heat += fvc.surface_sum_div(m, j * hf) - h * fvc.surface_sum_div(m, j)
    conduction = fvm.laplacian(s.lam.face(m), s.T, "corrected").flux()
    torch.testing.assert_close(captured["T"], heat - fvc.surface_sum_div(m, conduction), rtol=0., atol=1e-13)
