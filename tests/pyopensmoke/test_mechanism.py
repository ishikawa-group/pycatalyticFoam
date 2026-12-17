"""Mechanism の要約・検査・デバイス/精度の移動。"""

import copy
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.constants import R_J_KMOL
from pyopensmoke.reactors import HeterogeneousBatchReactor

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = [
    "tutorials/case/kinetic/kinetics",
    "tutorials/case_homohet/kinetic/kinetics",
    "tutorials/sphere/WGS_UBI/kinetics",
    "tests/pyopensmoke/data/mechanisms/features/kinetics",
    "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics",
]


@pytest.mark.parametrize("folder", FOLDERS)
def test_validate_checks_shipped_reactions_and_ubi_references(folder):
    issues = Mechanism.from_opensmoke(ROOT / folder).validate()
    if folder.startswith("tutorials/case"):
        # R41 の気相ラベルは HCOO + CO2 − H で C2O4 が残る（実反応の元素は保存）。
        assert len(issues) == 1 and "UBI-QEP 気相参照 反応 21" in issues[0]
    else:
        assert issues == []


def test_validate_detects_broken_balance_and_units():
    mech = Mechanism.from_opensmoke(ROOT / FOLDERS[3])
    broken = copy.deepcopy(mech)
    broken.gas.composition = broken.gas.composition.copy()
    broken.gas.composition[broken.gas.index("H2O"), broken.gas.element_names.index("O")] = 2.0
    broken.surface.site_density = broken.surface.site_density * 1e5
    issues = broken.validate()
    assert any("気相" in s and "元素収支" in s for s in issues)
    assert any("サイト密度" in s for s in issues)


def test_summary_lists_counts(capsys):
    text = Mechanism.from_opensmoke(ROOT / FOLDERS[4]).summary()
    assert "gas reactions      : 325" in text
    assert "surface reactions  : 24" in text
    assert "site species       : 11" in text


def _state(mech, B=4, dtype=torch.float64, device="cpu"):
    gen = torch.Generator().manual_seed(0)
    X = torch.rand(B, mech.gas.n_species, generator=gen, dtype=torch.float64)
    X = X / X.sum(dim=1, keepdim=True)
    z = torch.rand(B, mech.surface.n_site, generator=gen, dtype=torch.float64)
    z = z / z.sum(dim=1, keepdim=True)
    T = torch.linspace(600.0, 1400.0, B, dtype=torch.float64)
    p = torch.full((B,), 101325.0, dtype=torch.float64)
    c = X * (p / (R_J_KMOL * T))[:, None]
    return [v.to(device=device, dtype=dtype) for v in (T, p, X, c, z)]


def _rates(mech, T, p, X, c, z):
    gas, surf = mech.gas, mech.surface
    Gamma = surf.site_density[None].expand(T.shape[0], -1)
    return {
        "cp": gas.cp_mass(T, X), "mu": gas.viscosity(T, X), "D": gas.mixture_diffusion(T, p, X),
        "R_gas": gas.production_rates(T, p, c), "R_surf": surf.production_rates(T, p, c, z, Gamma)[0],
    }


@pytest.mark.parametrize("folder", [FOLDERS[0], FOLDERS[3]])
def test_float32_matches_float64(folder):
    """float32 でも同じ式で計算できる（GRI3.0 の低温では平衡定数が float32 の範囲を超えるので対象外）。"""
    mech64 = Mechanism.from_opensmoke(ROOT / folder)
    mech32 = mech64.to(dtype=torch.float32)
    ref = _rates(mech64, *_state(mech64))
    got = _rates(mech32, *_state(mech64, dtype=torch.float32))
    for key in ref:
        assert got[key].dtype == torch.float32
        scale = ref[key].abs().max() + 1e-300
        assert float(((got[key].double() - ref[key]).abs() / scale).max()) < 1e-3, key


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA なし")
def test_cuda_rates_and_reactor_match_cpu():
    mech = Mechanism.from_opensmoke(ROOT / FOLDERS[0])
    mech_gpu = mech.to(device="cuda")
    ref = _rates(mech, *_state(mech))
    got = _rates(mech_gpu, *_state(mech, device="cuda"))
    for key in ref:
        assert torch.allclose(got[key].cpu(), ref[key], rtol=1e-10, atol=1e-30), key
    gas = mech.gas
    Y0 = torch.zeros(2, gas.n_species, dtype=torch.float64)
    Y0[:, gas.index("H2")], Y0[:, gas.index("O2")], Y0[:, gas.index("N2")] = 0.002985, 0.011845, 0.98517
    z0 = torch.zeros(2, mech.surface.n_site, dtype=torch.float64)
    z0[:, 0] = 1.0
    args = (1e-6, Y0, torch.tensor([573.15, 600.0]), 101325.0, z0, 1e-9, 2.7e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cpu = HeterogeneousBatchReactor(mech, alfa_catalyst=10.0).integrate(*args)
        gpu = HeterogeneousBatchReactor(mech_gpu, alfa_catalyst=10.0).integrate(
            args[0], Y0.cuda(), args[2].double().cuda(), 101325.0, z0.cuda(), 1e-9, 2.7e-7)
    assert np.allclose(gpu.y.cpu().numpy(), cpu.y.numpy(), rtol=1e-8, atol=1e-14)
