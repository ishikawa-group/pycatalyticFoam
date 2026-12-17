"""Cantera 互換 YAML の読み書き。

- XML → YAML → 読み込みで、物性・反応速度が丸め誤差の範囲で一致する（UBI-QEP・Langmuir・輸送係数の拡張節を含む）。
- 書き出した YAML を Cantera が読み、Cantera の反応速度と一致する（GRI3.0 + Pt 表面）。
  残る差は気体定数の違い（OpenSMOKE 8314.4621、Cantera 8314.46261815 J/(kmol K)）による 1e-7 程度だけ。
- Cantera の ck2yaml で作った YAML（cm, mol, cal/mol の単位）を読み、同じファイルを読んだ Cantera と一致する。
"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.constants import R_J_KMOL
from pyopensmoke.yamlio import parse_equation

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data" / "mechanisms"
FOLDERS = {
    "case": ROOT / "tutorials/case/kinetic/kinetics",
    "homohet": ROOT / "tutorials/case_homohet/kinetic/kinetics",
    "sphere": ROOT / "tutorials/sphere/WGS_UBI/kinetics",
    "features": DATA / "features/kinetics",
    "gri30_pt": DATA / "gri30_pt/kinetics",
}


def rel_error(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / (np.abs(b) + np.abs(b).max() * 1e-12 + 1e-300)))


def random_state(mech, B=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(B, mech.gas.n_species, generator=g, dtype=torch.float64)
    X = X / X.sum(dim=1, keepdim=True)
    T = torch.linspace(600.0, 1500.0, B, dtype=torch.float64)
    p = torch.full((B,), 2.0e5, dtype=torch.float64)
    c = X * (p / (R_J_KMOL * T))[:, None]
    z = None
    if mech.surface is not None:
        z = torch.rand(B, mech.surface.n_site, generator=g, dtype=torch.float64)
        z = z / z.sum(dim=1, keepdim=True)
    return T, p, X, c, z


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = {}
    tmp = tmp_path_factory.mktemp("yaml")
    for name, folder in FOLDERS.items():
        mech = Mechanism.from_opensmoke(folder)
        path = tmp / f"{name}.yaml"
        mech.to_yaml(path)
        out[name] = (mech, path)
    return out


@pytest.mark.parametrize("name", list(FOLDERS))
def test_round_trip_reproduces_rates(name, exported):
    mech, path = exported[name]
    loaded = Mechanism.from_yaml(path)
    T, p, X, c, z = random_state(mech)
    assert rel_error(loaded.gas.mw, mech.gas.mw) < 1e-12
    assert rel_error(loaded.gas.cp_mass(T, X), mech.gas.cp_mass(T, X)) < 1e-12
    assert rel_error(loaded.gas.production_rates(T, p, c), mech.gas.production_rates(T, p, c)) < 1e-12
    if mech.gas.transport is not None:
        assert rel_error(loaded.gas.viscosity(T, X), mech.gas.viscosity(T, X)) < 1e-12
        assert rel_error(loaded.gas.conductivity(T, X), mech.gas.conductivity(T, X)) < 1e-12
        assert rel_error(loaded.gas.mixture_diffusion(T, p, X), mech.gas.mixture_diffusion(T, p, X)) < 1e-12
        assert rel_error(loaded.gas.thermal_diffusion_ratios(T, X), mech.gas.thermal_diffusion_ratios(T, X)) < 1e-12
    if mech.surface is not None:
        Gamma = mech.surface.site_density[None].expand(T.shape[0], -1)
        expected = mech.surface.production_rates(T, p, c, z, Gamma)
        actual = loaded.surface.production_rates(T, p, c, z, Gamma)
        for a, b in zip(actual[:2], expected[:2]):
            assert rel_error(a, b) < 1e-12
        assert rel_error(loaded.surface.heat_release(T, p, c, z, Gamma),
                         mech.surface.heat_release(T, p, c, z, Gamma)) < 1e-12
        assert loaded.surface.kinetics.kind == mech.surface.kinetics.kind


def _cantera_rates(ct, path, mech, T, P, seed):
    gas = ct.Solution(str(path), "gas")
    surf = ct.Interface(str(path), mech.surface.material_name, [gas])
    rng = np.random.default_rng(seed)
    gas.TPX = T, P, rng.dirichlet(np.ones(gas.n_species))
    surf.TP = T, P
    surf.coverages = rng.dirichlet(np.ones(surf.n_species))
    return gas, surf


def _compare_with_cantera(ct, path, mech, skip_gas=(), skip_surface=()):
    worst_gas = worst_surface = 0.0
    for seed, T in enumerate((700.0, 1100.0, 1600.0)):
        gas, surf = _cantera_rates(ct, path, mech, T, 2.0e5, seed)
        Tt = torch.tensor([T], dtype=torch.float64)
        p = torch.tensor([2.0e5], dtype=torch.float64)
        c = torch.tensor(gas.concentrations)[None]  # Cantera と同じ濃度（気体定数の違いを入れない）
        if mech.gas.kinetics is not None:
            mine = mech.gas.reaction_rates(Tt, p, c)[0].numpy()
            theirs = gas.net_rates_of_progress
            eqs = [gas.reaction(j).equation for j in range(gas.n_reactions)]
            assert set(skip_gas) <= set(eqs), set(skip_gas) - set(eqs)
            keep = [j for j, e in enumerate(eqs) if e not in skip_gas]
            assert len(mine) == len(theirs)
            worst_gas = max(worst_gas, rel_error(mine[keep], theirs[keep]))
        z = torch.tensor(surf.coverages)[None]
        mine = mech.surface.reaction_rates(Tt, p, c, z, mech.surface.site_density[None])[0].numpy()
        theirs = surf.net_rates_of_progress
        eqs = [surf.reaction(j).equation for j in range(surf.n_reactions)]
        assert set(skip_surface) <= set(eqs), set(skip_surface) - set(eqs)
        keep = [j for j, e in enumerate(eqs) if e not in skip_surface]
        n = len(theirs)  # Langmuir 反応は Cantera 側にない（YAML では末尾の拡張節）
        for j in keep:
            worst_surface = max(worst_surface, abs(mine[:n][j] - theirs[j]) / (abs(theirs[j]) + 1e-300))
    return worst_gas, worst_surface


def test_cantera_reads_exported_gri30_pt(exported):
    ct = pytest.importorskip("cantera")
    mech, path = exported["gri30_pt"]
    loaded = Mechanism.from_yaml(path)
    gas_err, surf_err = _compare_with_cantera(ct, path, loaded)
    # 気相：平衡定数の ln(P_atm/RT) と sticking の sqrt(R) に気体定数の違いが入る
    assert gas_err < 1e-6, gas_err
    assert surf_err < 1e-7, surf_err


def test_cantera_reads_exported_features(exported):
    """Cantera と模型が違う反応を除けば一致する。

    - 分数次数 < 1（FORD）：OpenSMOKE は濃度 0 付近を平滑化する（表面の濃度 ~1e-8 kmol/m² では差が大きい）
    - H2 の sticking：この乱数列には被覆率補正後の確率が 1 を超える状態がある。Cantera は上限を掛けない
    """
    ct = pytest.importorskip("cantera")
    mech, path = exported["features"]
    loaded = Mechanism.from_yaml(path)
    gas_err, surf_err = _compare_with_cantera(
        ct, path, loaded,
        skip_gas=("H + HO2 => H2 + O2", "HO2 + OH => H2O + O2", "H2 + 0.5 O2 => H2O"),
        skip_surface=("H2 + 2 PT(S) => 2 H(S)", "OH(S) => OH + PT(S)"),
    )
    assert gas_err < 1e-6, gas_err
    assert surf_err < 1e-7, surf_err


def test_cantera_ignores_ubiqep_extension(exported):
    ct = pytest.importorskip("cantera")
    mech, path = exported["case"]
    gas = ct.Solution(str(path), "gas")
    surf = ct.Interface(str(path), mech.surface.material_name, [gas])
    assert surf.n_reactions == 0  # UBI-QEP は opensmoke-ubiqep 節だけにある
    assert Mechanism.from_yaml(path).surface.kinetics.kind == "ubiqep"


def test_reads_ck2yaml_output_like_cantera(tmp_path):
    """ck2yaml（cm, mol, cal/mol）で変換した GRI3.0 + Pt を、単位換算を含めて Cantera と同じに読む。"""
    ct = pytest.importorskip("cantera")
    src = DATA / "gri30_pt" / "chemkin"
    surface_file = tmp_path / "Surface.sur"
    surface_file.write_text("".join(line for line in (src / "Surface.sur").read_text().splitlines(True)
                                    if not line.startswith("MATERIAL")))
    out = tmp_path / "mech.yaml"
    subprocess.run([sys.executable, "-m", "cantera.ck2yaml", f"--input={src / 'Kinetics.kin'}",
                    f"--thermo={src / 'Thermo.tdc'}", f"--surface={surface_file}", f"--output={out}"],
                   check=True, capture_output=True)
    mech = Mechanism.from_yaml(out)
    assert mech.surface.n_site == 11 and mech.gas.kinetics.n_reactions == 325
    gas_err, surf_err = _compare_with_cantera(ct, out, mech)
    assert gas_err < 1e-6, gas_err
    assert surf_err < 1e-7, surf_err
    # 同じ CHEMKIN を OpenSMOKE の前処理器で変換した XML とは、定数の違いの分だけずれる：
    # OpenSMOKE は R = 1.98701 cal/(mol K)（8.3144621/4.18443）、Cantera は 1.98720（4.184 J/cal）なので
    # E/R が 1.0e-4 違い、600 K で速度定数が最大 1.1 %、1500 K で 0.44 % ずれる。原子量の違いは 5e-5。
    xml = Mechanism.from_opensmoke(FOLDERS["gri30_pt"])
    assert rel_error(mech.gas.mw, xml.gas.mw) < 1e-4
    ratio = (mech.gas.kinetics.e_over_r / xml.gas.kinetics.e_over_r)[xml.gas.kinetics.e_over_r != 0]
    assert torch.allclose(ratio, torch.full_like(ratio, (8.3144621 / 4.18443) / (8.31446261815324 / 4.184)),
                          rtol=1e-6)
    T = torch.tensor([600.0, 1500.0], dtype=torch.float64)
    k_err = ((mech.gas.kinetics.rate_constants(T) - xml.gas.kinetics.rate_constants(T)).abs()
             / xml.gas.kinetics.rate_constants(T).abs()).amax(dim=1)
    assert float(k_err[0]) < 0.012 and float(k_err[1]) < 0.005


def test_equation_parser():
    assert parse_equation("H + O2 (+M) <=> HO2 (+M)") == ({"H": 1.0, "O2": 1.0}, {"HO2": 1.0}, True, "(+M)")
    assert parse_equation("2 O + M <=> O2 + M") == ({"O": 2.0}, {"O2": 1.0}, True, "M")
    assert parse_equation("H + OH (+H2O) <=> H2O (+H2O)")[3] == "(+H2O)"
    assert parse_equation("H2 + 0.5 O2 => H2O") == ({"H2": 1.0, "O2": 0.5}, {"H2O": 1.0}, False, None)
    assert parse_equation("CH2(S) + O = CO + H2")[2] is True


def _write(tmp_path, text):
    path = tmp_path / "m.yaml"
    path.write_text(text)
    return path


HEADER = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [H, O, N]
  species: [H2, O2, H, NO]
  kinetics: gas
  reactions: all
species:
- name: H2
  composition: {H: 2}
  thermo: {model: NASA7, temperature-ranges: [200.0, 1000.0, 3500.0], data: [[2.3, 0.008, 0, 0, 0, -917.9, 0.68], [3.3, 0, 0, 0, 0, -950.1, -3.2]]}
- name: O2
  composition: {O: 2}
  thermo: {model: NASA7, temperature-ranges: [200.0, 1000.0, 3500.0], data: [[3.7, 0, 0, 0, 0, -1063.9, 3.6], [3.2, 0, 0, 0, 0, -1088.4, 5.4]]}
- name: H
  composition: {H: 1}
  thermo: {model: NASA7, temperature-ranges: [200.0, 1000.0, 3500.0], data: [[2.5, 0, 0, 0, 0, 25473.6, -0.44], [2.5, 0, 0, 0, 0, 25473.6, -0.44]]}
- name: NO
  composition: {N: 1, O: 1}
  thermo: {model: NASA7, temperature-ranges: [200.0, 1000.0, 3500.0], data: [[4.2, 0, 0, 0, 0, 9844.6, 2.3], [3.3, 0, 0, 0, 0, 9920.9, 6.4]]}
reactions:
"""


def test_yaml_unit_conversion_and_species_named_no(tmp_path):
    """'NO' は真偽値でなく化学種名。cm·mol·cal/mol の頻度因子と活性化エネルギーを SI に換算する。"""
    path = _write(tmp_path, HEADER + "- equation: H2 + M <=> 2 H + M\n  type: three-body\n"
                  "  rate-constant: {A: 4.577e+19, b: -1.4, Ea: 1.0438e+05}\n  efficiencies: {H2: 2.5}\n")
    mech = Mechanism.from_yaml(path)
    assert mech.gas.species_names == ["H2", "O2", "H", "NO"]
    kin = mech.gas.kinetics
    # H2 + M は 2 次：cm³/(mol s) → m³/(kmol s) は 1e-6 × 1e3
    assert abs(float(torch.exp(kin.lnA[0])) / (4.577e19 * 1e-3) - 1.0) < 1e-12
    assert abs(float(kin.e_over_r[0]) / (1.0438e5 * 4184.0 / 8314.46261815324) - 1.0) < 1e-12
    assert float(kin.thirdbody_eff_minus_one[0, 0]) == 1.5


@pytest.mark.parametrize("entry, error", [
    ("- equation: H2 + O2 <=> 2 H + O2\n  type: pressure-dependent-Arrhenius\n  rate-constants: []\n",
     NotImplementedError),
    ("- equation: H2 + O2 <=> 2 H + O2\n  rate-constant: {A: 1.0e13 cm^3/mol/s, b: 0, Ea: 0}\n", NotImplementedError),
])
def test_unsupported_yaml_inputs_raise(tmp_path, entry, error):
    with pytest.raises(error):
        Mechanism.from_yaml(_write(tmp_path, HEADER + entry))


def test_external_reference_raises(tmp_path):
    path = _write(tmp_path, HEADER.replace("species: [H2, O2, H, NO]", "species: [{gri30.yaml/species: [H2]}]")
                  + "- equation: H2 + O2 <=> 2 H + O2\n  rate-constant: {A: 1.0, b: 0, Ea: 0}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError):
            Mechanism.from_yaml(path)


def test_phase_selection_and_unsupported_collider_forms(tmp_path, exported):
    mech, path = exported["gri30_pt"]
    loaded = Mechanism.from_yaml(path, gas_phase="gas", surface_phase=mech.surface.material_name)
    assert loaded.surface.n_site == 11
    with pytest.raises(ValueError):
        Mechanism.from_yaml(path, surface_phase="no-such-phase")
    explicit = "- equation: 2 H + H2 => 2 H2\n  type: three-body\n  rate-constant: {A: 1.0e18, b: -1.0, Ea: 0}\n"
    with pytest.raises(NotImplementedError):
        Mechanism.from_yaml(_write(tmp_path, HEADER + explicit))
    with pytest.raises(NotImplementedError):
        Mechanism.from_yaml(_write(tmp_path, HEADER + "- units: {length: m}\n"
                                   "- equation: H2 + O2 <=> 2 H + O2\n  rate-constant: {A: 1.0, b: 0, Ea: 0}\n"))
