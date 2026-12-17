"""ISAT の線形補間後にも、セルごとに保存元素の制約を課す。"""

from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam import CatalyticFoam

from ._cases import HOMOHET


@pytest.mark.parametrize("phase", ["het", "hom"])
def test_isat_cannot_introduce_absent_elements(phase):
    s = CatalyticFoam.from_openfoam(HOMOHET, verbose=False, compile_chemistry=False)
    s._use_isat = lambda name: name == phase
    gas = s.species.index("CO")
    site = s.site_species.index("CO(s)")

    def interpolation(dt, state, params):
        mapped = state.clone()
        mapped[:, gas] = 1e-20
        if phase == "het":
            r = s._het_reactor_obj()
            r.unpack(mapped)[3][:, site] = 1e-20
        return mapped

    table = SimpleNamespace(integrate_batch=interpolation)
    if phase == "het":
        s._isat_het = table
        s._heterogeneous_chemistry(0., 1e-4)
        assert not s._catalytic_theta()[:, site].any()
    else:
        s._isat_hom = table
        s._homogeneous_chemistry(0., 1e-4)
    assert not s.Y[gas].internal.any()
    assert torch.equal(s._Y_matrix().sum(1), torch.ones_like(s.p.internal))
