"""(d) isatOptions の読み込み：上流の項目名・既定値・スケーリングの組み立て。"""
from pathlib import Path

import numpy as np
import pytest

from pyisat import IsatPhaseOptions, read_isat_options, read_isat_options_file

ROOT = Path(__file__).resolve().parents[2]


def test_case_isat_options():
    opts = read_isat_options_file(ROOT / "tutorials/case_isat/constant/solverOptions")
    het = opts.Heterogeneous
    assert het.ISAT is True
    assert het.tolerance == 5e-3
    assert het.numberSubSteps == 1
    assert (het.searchMRU, het.searchMFU) == (True, True)
    assert (het.maxSizeMRU, het.maxSizeMFU, het.maxSearchMRU, het.maxSearchMFU) == (250, 250, 100, 100)
    assert het.maxSizeBT == 100000 and het.clearingIfFull is False and het.cleanAndBalance is True
    assert het.balanceFactorRetrieve == 5.0 and het.balanceFactorAddition == 0.1
    assert (het.maxTimeOldCoeff, het.maxGrowCoeff, het.minUsedCoeff, het.maxHeightCoeff) == (0.7, 0.5, 0.01, 5.0)
    assert het.luFactorization == "Full" and het.lu_solver == 0
    assert het.qrFactorization == "NoPivoting" and het.qr_type == 2
    assert het.scalingFactors == {"T": 1.0, "others": 1.0}
    assert het.scalingErrors == {"T": 1.0, "mass": 1.0, "gamma": 1.0, "others": 1.0}
    # 均一側は off → 上流は他を読まないので既定値のまま
    hom = opts.Homogeneous
    assert hom.ISAT is False and hom.tolerance == 1e-4 and hom.maxHeightCoeff == 20.0
    assert opts.mass_fractions_tol() == 1e-8


def test_case_isat_options_file_directly():
    # isatOptions 単体（ISAT {...} だけのファイル）でも読める
    opts = read_isat_options_file(ROOT / "tutorials/case_isat/constant/isatOptions")
    assert opts.Heterogeneous.tolerance == 5e-3


def test_case_options_both_off():
    opts = read_isat_options_file(ROOT / "tutorials/case/constant/solverOptions")
    assert opts.Homogeneous.ISAT is False and opts.Heterogeneous.ISAT is False


def test_defaults_are_lookup_or_default_values():
    d = {"Homogeneous": {"ISAT": "on", "scalingFactors": {"T": 1e4, "others": 1.0},
                         "scalingErrors": {"T": 1.0, "others": 1.0}},
         "Heterogeneous": {"ISAT": "off"}}
    opts = read_isat_options(d)
    hom = opts.Homogeneous
    ref = IsatPhaseOptions()
    for name in ("tolerance", "numberSubSteps", "maxSizeMRU", "maxSizeMFU", "maxSizeBT", "maxSearchMRU",
                 "maxSearchMFU", "maxTimeOldCoeff", "maxGrowCoeff", "maxHeightCoeff", "minUsedCoeff",
                 "balanceFactorRetrieve", "balanceFactorAddition", "luFactorization", "qrFactorization"):
        assert getattr(hom, name) == getattr(ref, name), name
    assert (hom.tolerance, hom.maxSizeMRU, hom.maxSizeMFU, hom.maxSearchMRU, hom.maxSearchMFU) == (1e-4, 100, 100, 10, 30)
    assert (hom.maxHeightCoeff, hom.maxGrowCoeff, hom.minUsedCoeff) == (20.0, 0.5, 0.01)
    assert (hom.luFactorization, hom.qrFactorization) == ("Partial", "Full")
    # 均一 ISAT on の副作用：massFractionsTol が tolerance になる
    assert opts.mass_fractions_tol() == 1e-4
    sf, se = hom.homogeneous_scaling(["H2", "O2", "N2"])
    np.testing.assert_allclose(sf, [1, 1, 1, 1e-4])
    np.testing.assert_allclose(se, [1, 1, 1, 1])


def test_heterogeneous_scaling_layout():
    opts = IsatPhaseOptions(ISAT=True, scalingFactors={"T": 2.0, "others": 1.0, "H2": 0.5, "Rh(s)": 4.0},
                            scalingErrors={"T": 3.0, "others": 1.0, "gamma": 7.0, "O2": 9.0})
    sf, se = opts.heterogeneous_scaling(["H2", "O2", "N2"], ["Rh(s)", "H(s)"], n_site_phases=1)
    # [H2, O2, N2, mass, gamma, Rh(s), H(s), T]
    np.testing.assert_allclose(sf, [2.0, 1.0, 1.0, 1.0, 1.0, 0.25, 1.0, 0.5])
    np.testing.assert_allclose(se, [1.0, 9.0, 1.0, 1.0, 7.0, 1.0, 1.0, 3.0])


def test_required_keys():
    with pytest.raises(KeyError):
        read_isat_options({"Homogeneous": {"tolerance": 1e-4}, "Heterogeneous": {"ISAT": "off"}})
    with pytest.raises(KeyError):
        read_isat_options({"Homogeneous": {"ISAT": "on", "scalingFactors": {"others": 1.0},
                                           "scalingErrors": {"T": 1.0, "others": 1.0}},
                           "Heterogeneous": {"ISAT": "off"}})
    with pytest.raises(ValueError):
        read_isat_options({"Homogeneous": {"ISAT": "on", "qrFactorization": "Bogus",
                                           "scalingFactors": {"T": 1.0, "others": 1.0},
                                           "scalingErrors": {"T": 1.0, "others": 1.0}},
                           "Heterogeneous": {"ISAT": "off"}})
