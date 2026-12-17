"""Maestri et al., AIChE J. 55 (2009), Tables 3–5. 正方向は気相で吸熱となる向き。"""

import math

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.constants import R_KCAL_MOL
from pyopensmoke.surface import UBIQEP_ADSORPTION, UBIQEP_DESORPTION, UBIQEP_SURFACE, build_ubiqep

from .test_chemkin import SETS


def _example():
    # 気相 A, B, C, D, A2, AB。サイト *, A*, B*, C*, D*, AB*。
    # 機構内の文字名に依存せず、気相と吸着状態それぞれの生成エンタルピーから差を取る。
    def heat(q, gas=None, coeff=0., coverage=()):
        return {"q0": q, "gas_index": gas, "temperature_coefficient": coeff, "coverage": list(coverage)}

    heats = [heat(0), heat(40, coeff=1.5, coverage=[(1, -3.)]), heat(60), heat(21), heat(13), heat(12),
             heat(4, gas=4), heat(6, gas=5)]
    roles = [
        {"A": 0, "Star": 0, "AStar": 1},
        {"A2": 4, "A": 0, "Star": 0, "AStar": 1},
        {"A2": 4, "A": 0, "Star": 0, "AStar": 1},
        {"AB": 5, "A": 0, "B": 1, "Star": 0, "AStar": 1, "BStar": 2},
        {"AB": 5, "A": 0, "B": 1, "ABStar": 5, "Star": 0, "AStar": 1, "BStar": 2},
        {"A": 0, "B": 1, "C": 2, "D": 3, "AStar": 1, "BStar": 2, "CStar": 3, "DStar": 4},
        {"A": 0, "B": 1, "C": 2, "AStar": 1, "BStar": 2, "CStar": 3},
        {"A": 0, "C": 2, "D": 3, "AStar": 1, "CStar": 3, "DStar": 4},
    ]
    pairs = []
    for cls, indices in enumerate(roles, 1):
        f, b = ((UBIQEP_ADSORPTION, UBIQEP_DESORPTION) if cls < 5 else (UBIQEP_SURFACE, UBIQEP_SURFACE))
        pairs.append({"A": .2, "beta": .1, "sigma": .4, "class": cls, "type": f, "indices": indices,
                      "adsorbing_gas": [0, 4, 4, 5][cls-1] if cls < 5 else None,
                      "reverse": {"A": 1.e10, "beta": -.1, "sigma": .4, "type": b}})
    return build_ubiqep(300., heats, pairs, np.ones(12), 6)


def test_all_ubi_classes_from_state_enthalpies():
    u = _example()
    T = torch.tensor([300., 900., 900.], dtype=torch.float64)
    z = T.new_zeros((len(T), 6))
    z[:, 1] = T.new_tensor([.2, .2, .7])
    z[:, 0] = 1 - z[:, 1]
    h = T.new_zeros((len(T), 12))
    h[:, :6] = T.new_tensor([52., 54., 21., 19., 29., 11.])
    ef, eb, dh = u.activation_energies(T, z, h / (T[:, None] * R_KCAL_MOL))
    for j, temp in enumerate(T):
        qa = 40 - 1.5 * (temp.item() - 300) * R_KCAL_MOL - 3 * z[j, 1].item()
        a, b, c, d, ab = 52 - qa, 54 - 60, 21 - 21, 19 - 13, 11 - 12
        h_reaction = [a-52, 2*a-29, 2*a-29, a+b-11, a+b-ab, a+b-c-d, a+b-2*c, 2*a-c-d]
        reduced = 1 / (1 / qa + 1 / 60)
        extra = [0, 0, qa / 2 - 4, reduced - 6, reduced, reduced, reduced, qa / 2]
        for i, delta in enumerate(h_reaction):
            barrier = 0 if i < 2 else .4 * (delta + extra[i])
            top = max(0., delta, barrier)
            assert dh[j, i] == pytest.approx(delta, abs=1e-12)
            assert ef[j, i] == pytest.approx(top, abs=1e-12)
            assert eb[j, i] == pytest.approx(top - delta, abs=1e-12)
    assert (ef >= 0).all() and (eb >= 0).all()
    torch.testing.assert_close(ef - eb, dh, atol=1e-13, rtol=0)


def test_both_negative_barriers_are_clamped_without_reversing_enthalpy():
    u = _example()
    u.q0[6] = 50.
    T = torch.tensor([300.], dtype=torch.float64)
    h = T.new_zeros((1, 12))
    h[0, 0] = 42. / (300 * R_KCAL_MOL)
    ef, eb, dh = u.activation_energies(T, T.new_zeros((1, 6)), h)
    # A2 + 2* -> 2A*, ΔH=84−80=4, 未補正の障壁は -10.4, -14.4。
    assert ef[0, 2] == pytest.approx(4., abs=1e-12)
    assert eb[0, 2] == 0.
    assert ef[0, 2] - eb[0, 2] == dh[0, 2]


@pytest.mark.parametrize("reader", ["xml", "chemkin"])
def test_wgs_exchange_uses_products_in_reduced_heat(reader):
    dic, folder = SETS["sphere"]
    mech = Mechanism.from_input_dic(dic) if reader == "chemkin" else Mechanism.from_opensmoke(folder)
    s = mech.surface
    u = s.kinetics.ubiqep
    T = torch.tensor([400., 800., 1200.], dtype=torch.float64)
    z = T.new_zeros((3, s.n_site))
    for sp, amount in {"CO2": .1, "H2O": .2, "COOH": .4, "OH": .15, "O": .15}.items():
        z[:, s.site_index(sp + "_s_")] = amount
    h = s.thermo.h_over_RT(T)
    ef, eb, dh = u.activation_energies(T, z, h)
    ht = mech.gas.thermo.h_over_RT(T) * (R_KCAL_MOL * T[:, None])
    gas = {name: ht[:, mech.gas.index(name)] for name in ("COOH", "OH", "CO2", "H2O")}
    dt = (T - 300.) * R_KCAL_MOL
    q_cooh, q_oh = 62.2 - 2.5*dt, 70 - 2*dt - 33*.15 + 25*.2 - 25*.15
    q_co2, q_water = 5.2 - 2*dt, 10.8 - 2.5*dt + 25*.15 - 4.5*.2
    delta = gas["COOH"] + gas["OH"] - gas["CO2"] - gas["H2O"] + q_co2 + q_water - q_oh - q_cooh
    top = .01 * (delta + 1 / (1/q_cooh + 1/q_oh))
    expected = torch.maximum(top.clamp_min(0.), delta)
    assert u.ubi_class[-1] == 6
    torch.testing.assert_close(dh[:, -1], delta, atol=1e-12, rtol=0)
    torch.testing.assert_close(ef[:, -1], expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(eb[:, -1], expected - delta, atol=1e-12, rtol=0)


def test_ubi_prefactors_are_independent_of_barriers():
    u = _example()
    T = torch.tensor([600.], dtype=torch.float64)
    z, h = T.new_zeros((1, 6)), T.new_zeros((1, 12))
    G = T.new_full((1,), 2.e-8)
    old = u.rate_constants(T, z, G, h)
    u.lnA_reverse += math.log(3)
    new = u.rate_constants(T, z, G, h)
    torch.testing.assert_close(old[:, ::2], new[:, ::2], rtol=0, atol=0)
    torch.testing.assert_close(old[:, 1::2]*3, new[:, 1::2], rtol=2e-14, atol=0)


def test_legacy_logarithmic_ubi_prefactor_is_announced():
    from pyopensmoke.surface import _lnA_from_ubi

    for a in (0., -2.):
        with pytest.warns(RuntimeWarning, match="ln"):
            assert _lnA_from_ubi(a) == a


def test_wgs_enthalpy_cycle_and_prefactor_residual():
    # 反応対 6−7+8−9 は気相も表面も元に戻る。残るのは独立な A と β の比だけ。
    mech = Mechanism.from_input_dic(SETS["sphere"][0])
    s, T = mech.surface, torch.tensor([400., 800., 1600.], dtype=torch.float64)
    u = s.kinetics.ubiqep
    path = T.new_tensor([0., 0., 0., 0., 0., 1., -1., 1., -1., 0.])
    assert torch.count_nonzero(s.kinetics.nu_net[:, ::2] @ path) == 0
    z = T.new_full((len(T), s.n_site), 1 / s.n_site)
    h = s.thermo.h_over_RT(T)
    k = u.rate_constants(T, z, s.site_density.expand(len(T)), h)
    log_ratio = (k[:, ::2].log() - k[:, 1::2].log()) @ path
    prefactors = u.lnA_direct - u.lnA_reverse + (T/300.).log()[:, None] * (u.beta_direct - u.beta_reverse)
    torch.testing.assert_close(log_ratio, prefactors @ path, rtol=0, atol=1.e-12)
