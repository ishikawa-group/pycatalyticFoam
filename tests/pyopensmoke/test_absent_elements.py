"""保存元素を含まない閉鎖反応器に、微量の偽の生成物を持ち込まない。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.reactors import HeterogeneousBatchReactor, HomogeneousBatchReactor

CASE = Path(__file__).resolve().parents[2] / "tutorials" / "case_homohet"


def _feed(m):
    # 同じ H2/O2 比で希釈率だけを変える。最初のサイト種は Rh(s)。
    names = m.gas.species_names
    Y = torch.zeros(4, len(names), dtype=torch.float64)
    h2 = torch.tensor([.002985, .001, .0001, .00001], dtype=Y.dtype)
    Y[:, names.index("H2")] = h2
    Y[:, names.index("O2")] = h2 * (.011845 / .002985)
    Y[:, names.index("N2")] = 1. - Y.sum(1)
    z = torch.zeros(4, m.surface.n_site, dtype=Y.dtype)
    z[:, 0] = 1.
    return Y, z


@pytest.mark.parametrize("method", ["radau", "bdf"])
def test_closed_hydrogen_oxidation_has_exactly_zero_carbon(method):
    m = Mechanism.from_input_dic(CASE / "kinetic/input.dic")
    r = HeterogeneousBatchReactor(m, alfa_catalyst=10.)
    Y, z = _feed(m)
    surf = m.surface
    carbon = surf.composition[:, surf.element_names.index("C")]
    assert np.count_nonzero(carbon @ surf.kinetics.stoich.nu_net) == 0
    assert np.all(carbon >= 0) and np.count_nonzero(carbon) > 0
    assert not torch.cat((Y, z), dim=1)[:, carbon > 0].any()
    out = r.integrate(1e-4, Y, 573.15, 101325., z, 4e-10, 2.66666666666666e-7,
                      normalize=False, method=method)
    assert not torch.cat((out.Y, out.z), dim=1)[:, carbon > 0].any()
    assert (out.Y[:, m.gas.species_names.index("H2O")] > 0).all()


def test_element_support_is_local_and_includes_adsorbates_and_traces():
    m = Mechanism.from_input_dic(CASE / "kinetic/input.dic")
    r = HeterogeneousBatchReactor(m, homogeneous_reactions=True)
    Y, z = _feed(m)
    co = m.gas.species_names.index("CO")
    ads = m.surface.site_index("CO(s)")
    z[1, ads] = 1e-30
    Y[2, co] = 1e-30
    # 4 行目では O が存在しない。C のある行でも CO の生成は不可。
    Y[3, m.gas.species_names.index("N2")] += Y[3, m.gas.species_names.index("O2")]
    Y[3, m.gas.species_names.index("O2")] = 0.
    Y[3, m.gas.species_names.index("C")] = 1e-30
    mass = Y.new_full((4,), 4e-10)
    y0 = r.pack(Y, mass, m.surface.site_density.expand(4, -1), z, Y.new_full((4,), 573.15))
    _, upper = r.bounds()
    yg, mg, gamma, zg, tg = r.unpack(r._bound_by_elements(y0, upper))
    assert yg[:, co].tolist() == zg[:, ads].tolist() == [0., 1., 1., 0.]
    assert (mg == 1).all() and (gamma == 1).all() and (tg == upper[-1]).all()
    # 2、3 行目は全元素が存在する。温度・質量・被覆率を含め補間値をそのまま残す。
    proposal = torch.linspace(1e-14, .3, y0.numel(), dtype=Y.dtype).view_as(y0)
    assert torch.equal(r._bound_by_elements(y0, proposal)[1:3], proposal[1:3])
    # 気相だけの閉鎖系では吸着相から原子を供給できない。
    gas = HomogeneousBatchReactor(m)
    y = torch.cat((Y, y0[:, -1:]), dim=1)
    assert gas._bound_by_elements(y, gas.bounds()[1])[:, co].tolist() == [0., 0., 1., 0.]


def test_unbalanced_element_does_not_impose_an_extra_bound():
    m = Mechanism.from_input_dic(CASE / "kinetic/input.dic")
    surf = m.surface
    co = m.gas.species_names.index("CO")
    c = surf.element_names.index("C")
    surf.composition[co, c] += 1
    assert np.any(surf.composition[:, c] @ surf.kinetics.stoich.nu_net != 0)
    r = HeterogeneousBatchReactor(m)
    Y, z = _feed(m)
    y0 = r.pack(Y, Y.new_ones(4), surf.site_density.expand(4, -1), z, Y.new_full((4,), 573.15))
    assert (r._bound_by_elements(y0, r.bounds()[1])[:, co] == 1).all()
