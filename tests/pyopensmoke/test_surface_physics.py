"""独立な理想気体と理想表面の標準状態、衝突流束、閉鎖系の原子収支。"""

import math

import numpy as np
import pytest
import torch
import yaml

from pyopensmoke import Mechanism
from pyopensmoke.constants import P_ATM, R_J_KMOL
from pyopensmoke.reactors import HeterogeneousBatchReactor
from pyopensmoke.yamlio import mechanism_from_doc

GAMMA = 2.e-8
DTYPE = torch.float64


def _model(variable=False, sticking=False, motz=False, coverage=False):
    # V の標準 h,s は 0。X は H2 と同じ cp、Δh/R = -300 K、Δs/R = ln 2。
    def species(name, atoms, sites, h, s):
        data = [1.75 * atoms, 0., 0., 0., 0., h, s]
        return {"name": name, "composition": {"H": atoms} if atoms else {}, "sites": sites,
                "thermo": {"model": "NASA7", "temperature-ranges": [200., 3000.], "data": [data]}}

    gas = {"name": "gas", "thermo": "ideal-gas", "elements": ["H"], "species": ["H2"]}
    surf = {"name": "surf", "thermo": "ideal-surface", "kinetics": "surface", "adjacent-phases": ["gas"],
            "species": ["V", "X", "Y"], "site-density": GAMMA, "reactions": ["surface-reactions"]}
    reaction = {"equation": "H2 + V => X" if variable else "H2 + 2 V <=> X",
                "rate-constant": {"A": 30. if variable else 2.e9, "b": 0., "Ea": 0.}}
    if sticking:
        reaction = {"equation": "H2 + X <=> Y", "sticking-coefficient": {"A": .4, "b": 0., "Ea": 0.},
                    "Motz-Wise": motz}
        if coverage:
            reaction["coverage-dependencies"] = {"V": {"a": 0., "m": 1., "E": 0.}}
    return {"phases": [gas, surf], "species": [species("H2", 2, 1, 0., 0.), species("V", 0, 1, 0., 0.),
            species("X", 2, 2, -300., math.log(2)), species("Y", 4, 2, -300., math.log(2))],
            "surface-reactions": [reaction]}


def _state(s):
    T = torch.tensor([450., 750., 1250.], dtype=DTYPE)
    p = T.new_full(T.shape, P_ATM)
    z = T.new_tensor([[.6, .3, .1], [.2, .5, .3], [.15, .16, .69]])
    return T, p, (p / (R_J_KMOL * T))[:, None], z, s.site_density[None].expand(len(T), -1)


@pytest.mark.parametrize("sticking,motz,coverage", [(False, False, False), (True, False, False),
                                                    (True, True, False), (True, True, True)])
def test_multisite_cantera(sticking, motz, coverage):
    ct = pytest.importorskip("cantera")
    doc = _model(sticking=sticking, motz=motz, coverage=coverage)
    s = mechanism_from_doc(doc).surface
    interface = ct.Interface(yaml=yaml.safe_dump(doc), name="surf")
    gas = interface.adjacent["gas"]
    T, p, c, z, G = _state(s)
    f, b, _ = s.directional_reaction_rates(T, p, c, z, G)
    kc = 1 / s._reverse_factor(T)
    for i, t in enumerate(T.tolist()):
        gas.TPX = t, P_ATM, "H2:1"
        interface.TP = t, P_ATM
        interface.coverages = z[i].numpy()
        np.testing.assert_allclose(s.site_concentrations(z, G)[i], interface.concentrations, rtol=2e-15)
        assert kc[i, 0].item() == pytest.approx(interface.equilibrium_constants[0], rel=1e-7, abs=0)
        assert f[i, 0].item() == pytest.approx(interface.forward_rates_of_progress[0], rel=2e-7, abs=0)
        assert b[i, 0].item() == pytest.approx(interface.reverse_rates_of_progress[0], rel=2e-7, abs=0)


@pytest.mark.parametrize("gamma", [.4, 1.2])
@pytest.mark.parametrize("motz", [False, True])
def test_multisite_sticking_collision_flux(gamma, motz):
    doc = _model(sticking=True, motz=motz)
    doc["surface-reactions"][0]["sticking-coefficient"]["A"] = gamma
    s = mechanism_from_doc(doc).surface
    T, p, c, z, G = _state(s)
    g = min(gamma, 1.)
    probability = g / (1. - g / 2.) if motz else g
    collision = c[:, 0] * torch.sqrt(R_J_KMOL * T / (2 * math.pi * s.mw_all[0]))
    for density in (G, G * 3):
        f, _, _ = s.directional_reaction_rates(T, p, c, z, density)
        torch.testing.assert_close(f[:, 0], probability * collision * z[:, 1], rtol=1e-14, atol=0)


@pytest.mark.parametrize("variable", [False, True])
def test_closed_gas_surface_balance_and_equilibrium(variable):
    mech = mechanism_from_doc(_model(variable=variable))
    s = mech.surface
    T, p, c, z, G = _state(s)
    volume = 1.e-6
    m0 = c[:, 0] * volume * mech.gas.mw[0]
    # 一つの閉じた定容系。正規化なしで保存を検査する。
    r = HeterogeneousBatchReactor(mech, constant_pressure=False)
    result = r.integrate(200., torch.ones_like(c), T, p, z, m0, torch.ones_like(T), volume=volume,
                         rtol=1e-10, atol=1e-18, normalize=False)
    n0 = s.site_concentrations(z, G)
    n = s.site_concentrations(result.z, result.Gamma)
    atoms = T.new_tensor([0., 2., 4.])
    gas = result.mass / mech.gas.mw[0]
    torch.testing.assert_close(2 * gas + n @ atoms, 2 * c[:, 0] * volume + n0 @ atoms, rtol=2e-10, atol=0)
    torch.testing.assert_close(result.z.sum(1), torch.ones_like(T), rtol=2e-11, atol=0)
    if variable:
        # H2 + V -> X は反応一回につき一サイトを生成。
        assert (result.Gamma > G).all()
        torch.testing.assert_close(result.Gamma[:, 0] - G[:, 0], n[:, 1] - n0[:, 1], rtol=1e-9, atol=0)
        return
    torch.testing.assert_close(result.Gamma, G, atol=0, rtol=0)
    pressure = gas * R_J_KMOL * T / volume
    f, b, _ = s.directional_reaction_rates(T, pressure, (gas / volume)[:, None], result.z, G)
    assert (f > 0).all()
    torch.testing.assert_close(f, b, atol=0, rtol=2e-9)
    K = 2 * torch.exp(300 / T)
    quotient = result.z[:, 1] / (result.z[:, 0].square() * pressure / P_ATM)
    torch.testing.assert_close(quotient, K, atol=0, rtol=2e-9)
    # 原子収支から気相圧力を消去し、唯一の物理解を独立に求める。Y は不活性。
    from scipy.optimize import brentq

    for j in range(len(T)):
        def equilibrium(x, i=j):
            pv = P_ATM * volume + (z[i, 1] - x) * GAMMA / 2 * R_J_KMOL * T[i]
            return float(x - K[i] * (1 - z[i, 2] - x)**2 * pv / (P_ATM * volume))

        root = brentq(equilibrium, 0., 1 - float(z[j, 2]))
        assert float(result.z[j, 1]) == pytest.approx(root, rel=2e-9, abs=0)


def test_sticking_uses_surface_order_and_caps_after_coverage():
    doc = _model(sticking=True, motz=True, coverage=True)
    entry = doc["surface-reactions"][0]
    entry["equation"] = "H2 + X => Y"
    entry["orders"] = {"X": 2.}
    entry["coverage-dependencies"]["V"]["m"] = -1.
    s = mechanism_from_doc(doc).surface
    T, p, c, z, G = _state(s)
    f = s.reaction_rates(T, p, c, z, G)
    g = (.4 / z[:, 0]).clamp_max(1.)
    collision = c[:, 0] * torch.sqrt(R_J_KMOL * T / (2 * math.pi * s.mw_all[0]))
    torch.testing.assert_close(f[:, 0], g / (1 - g / 2) * collision * z[:, 1].square(), rtol=2e-14, atol=0)


def test_xml_uses_species_standard_concentrations(tmp_path):
    import shutil

    from .test_chemkin import SETS

    directory = tmp_path / "kinetics"
    shutil.copytree(SETS["features"][1], directory)
    xml = directory / "kinetics.surface.xml"
    xml.write_text(xml.read_text().replace("H(S) 1.000000000000000000e+00 1", "H(S) 2 1"))
    with pytest.warns(RuntimeWarning, match="ConservationOfSites"):
        surf = Mechanism.from_opensmoke(directory).surface
    # H(S) + O(S) <=> OH(S) + PT(S) : Σν_s=0, Σσν_s=-1, Π(c°)^ν=2
    assert surf.kinetics.site_change[0, 3].item() == -1
    assert surf.kinetics.delta_sigma_log_gamma0[3].item() == pytest.approx(math.log(2))


@pytest.mark.parametrize("change", ["orders", "sections", "motz", "occupancy"])
def test_surface_invalid_data_rejected(change):
    doc = _model()
    if change == "orders":
        doc["surface-reactions"][0]["orders"] = {"V": 1.}
    elif change == "sections":
        doc["phases"][1]["reactions"] = ["absent"]
    elif change == "motz":
        doc["surface-reactions"][0]["Motz-Wise"] = True
    else:
        doc["species"][2]["sites"] = 0.
    with pytest.raises((ValueError, NotImplementedError)):
        mechanism_from_doc(doc)


def test_normalization_is_per_site_phase():
    mech = mechanism_from_doc(_model())
    mech.surface.phase_names = ["alpha", "beta"]
    mech.surface.site_phase = torch.tensor([0, 1, 0])
    reactor = HeterogeneousBatchReactor(mech)
    z = torch.tensor([[.41, 1.01, .59], [.19, 1., .8]], dtype=DTYPE)
    normalized = reactor.normalize_sites(z, .02)
    assert torch.equal(normalized[:, 1], torch.ones_like(z[:, 1]))
    torch.testing.assert_close(normalized[:, 0] + normalized[:, 2], torch.ones_like(z[:, 0]), atol=1e-15, rtol=0)


@pytest.mark.parametrize("a", [0., -1.])
def test_conventional_nonpositive_surface_prefactor_is_not_logarithmic(a):
    doc = _model()
    doc["surface-reactions"][0]["rate-constant"]["A"] = a
    with pytest.raises(ValueError, match="頻度因子"):
        mechanism_from_doc(doc)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_trial_coverage_with_zero_exponent_does_not_enter_log(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    mech = mechanism_from_doc(_model(sticking=True, coverage=True)).to(device=device, dtype=DTYPE)
    T, p, c, z, gamma = (v.to(device) for v in _state(mech.surface))
    valid = mech.surface.rate_constants(T, p, c, z, gamma)
    trial = z.clone()
    trial[:, 2] = -6e-10  # 陽的な予測で負になる。速度定数が依存するのは V だけ。
    trial.requires_grad_()
    actual = mech.surface.rate_constants(T, p, c, trial, gamma)
    torch.testing.assert_close(actual, valid, rtol=0., atol=0.)
    grad, = torch.autograd.grad(actual.sum(), trial)
    assert torch.isfinite(grad).all() and (grad[:, 0] > 0).all() and (grad[:, 2] == 0).all()
