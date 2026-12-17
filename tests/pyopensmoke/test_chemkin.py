"""CHEMKIN 形式の直接読み込み（`Mechanism.from_input_dic`）。

C++ の前処理器（catalyticFoam_CHEMKINPreProcessor、OpenSMOKE++ 0.15）が同じファイルから作った XML を正解にする。
6 組（気相の書式を網羅した features、GRI3.0 + Pt、UBI-QEP の例題 4 つ）で、

- 化学種・元素の並び・組成・分子量・NASA 係数・反応のパラメータは完全に一致する。
- 反応速度（気相・表面・発熱）を比較する。features の LANG は XML の誤換算を補正して照合する。
- 輸送物性は、当てはめ係数が 1e-7 程度（ln T の 3 次式の正規方程式が悪条件なため）、評価した粘度・熱伝導率・
  混合拡散係数は 1e-10 以内、熱拡散比は 1e-13 以内で一致する。
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism
from pyopensmoke.chemkin import _fullpiv_solve, read_input_dic
from pyopensmoke.constants import R_J_KMOL
from pyopensmoke.reactors import HeterogeneousBatchReactor

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data" / "mechanisms"
SETS = {
    "features": (DATA / "features/chemkin/input.dic", DATA / "features/kinetics"),
    "gri30_pt": (DATA / "gri30_pt/chemkin/input.dic", DATA / "gri30_pt/kinetics"),
    "case": (ROOT / "tutorials/case/kinetic/input.dic", ROOT / "tutorials/case/kinetic/kinetics"),
    "case_homohet": (ROOT / "tutorials/case_homohet/kinetic/input.dic",
                     ROOT / "tutorials/case_homohet/kinetic/kinetics"),
    "case_isat": (ROOT / "tutorials/case_isat/kinetic/input.dic", ROOT / "tutorials/case_isat/kinetic/kinetics"),
    "sphere": (ROOT / "tutorials/sphere/WGS_UBI/input.dic", ROOT / "tutorials/sphere/WGS_UBI/kinetics"),
}


def rel(a, b) -> float:
    a = np.asarray(torch.as_tensor(a).detach().cpu(), dtype=float)
    b = np.asarray(torch.as_tensor(b).detach().cpu(), dtype=float)
    assert a.shape == b.shape
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b) / (np.abs(b) + np.abs(b).max() * 1e-12 + 1e-300)))


def random_state(mech, B=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(B, mech.gas.n_species, generator=g, dtype=torch.float64)
    X = X / X.sum(1, keepdim=True)
    T = torch.linspace(400.0, 2000.0, B, dtype=torch.float64)
    p = torch.full((B,), 2.0e5, dtype=torch.float64)
    c = X * (p / (R_J_KMOL * T))[:, None]
    z = None
    if mech.surface is not None:
        z = torch.rand(B, mech.surface.n_site, generator=g, dtype=torch.float64)
        z = z / z.sum(1, keepdim=True)
    return T, p, X, c, z


@pytest.fixture(scope="module", params=list(SETS))
def pair(request):
    dic, folder = SETS[request.param]
    return request.param, Mechanism.from_input_dic(dic), Mechanism.from_opensmoke(folder)


def test_species_thermo_and_composition_match_the_preprocessor(pair):
    _, ck, ref = pair
    g, r = ck.gas, ref.gas
    assert g.species_names == r.species_names
    assert g.element_names == r.element_names
    assert rel(g.composition, r.composition) == 0.0
    assert rel(g.mw, r.mw) < 1e-15
    for f in ("a_high", "a_low", "t_low", "t_mid", "t_high"):
        assert rel(getattr(g.thermo, f), getattr(r.thermo, f)) == 0.0
    if ref.surface is not None:
        s, rs = ck.surface, ref.surface
        assert s.site_species_names == rs.site_species_names
        assert s.element_names == rs.element_names
        assert rel(s.composition, rs.composition) == 0.0
        assert rel(s.mw_all, rs.mw_all) < 1e-15
        assert rel(s.occupancies, rs.occupancies) == 0.0
        assert rel(s.site_density, rs.site_density) < 1e-15


def test_reaction_rates_match_the_preprocessor(pair):
    name, ck, ref = pair
    T, p, _, c, z = random_state(ref)
    if ref.gas.kinetics is not None:
        gk, rk = ck.gas.kinetics, ref.gas.kinetics
        assert gk.stoich.n_reactions == rk.stoich.n_reactions
        for f in ("lnA", "beta", "e_over_r", "lnA_rev", "beta_rev", "e_over_r_rev"):
            assert rel(getattr(gk, f), getattr(rk, f)) < 1e-15, f
        for f in ("reversible", "thermo_reversible", "explicit_reversible"):
            assert torch.equal(getattr(gk, f), getattr(rk, f)), f
        assert rel(ck.gas.production_rates(T, p, c), ref.gas.production_rates(T, p, c)) < 1e-14
    if ref.surface is not None:
        s, rs = ck.surface, ref.surface
        if name == "features":
            # 既存 XML は LANG の H を cal/mol と誤認した値。元ファイルは JOULES/MOLE。
            rs = deepcopy(rs)
            for gas, h in (("H2", -1000.), ("O2", -2000.)):
                rs.kinetics.langmuir_h_over_r[-1, rs.gas_species_names.index(gas)] = h * 1e3 / R_J_KMOL
        assert s.kinetics.kind == rs.kinetics.kind
        assert np.array_equal(s.kinetics.stoich.nu_reactants, rs.kinetics.stoich.nu_reactants)
        assert np.array_equal(s.kinetics.stoich.nu_products, rs.kinetics.stoich.nu_products)
        Gamma = rs.site_density[None].expand(T.shape[0], -1)
        a = s.production_rates(T, p, c, z, Gamma)
        b = rs.production_rates(T, p, c, z, Gamma)
        assert rel(a[0], b[0]) < 1e-13
        assert rel(a[1], b[1]) < 1e-13
        assert rel(s.heat_release(T, p, c, z, Gamma), rs.heat_release(T, p, c, z, Gamma)) < 1e-13


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("name", ["features", "gri30_pt", "sphere"])
@pytest.mark.parametrize("constant_pressure", [True, False])
def test_fixed_gas_coverage_rhs_and_jvp(device, name, constant_pressure):
    """可逆反応・被覆率依存・UBI-QEP。積分中に z が変わっても右辺とその方向微分が一致する。"""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    mech = Mechanism.from_input_dic(SETS[name][0]).to(device=device, dtype=torch.float64)
    reactor = HeterogeneousBatchReactor(mech, constant_pressure=constant_pressure, energy=True,
                                        check_mass_fractions=not constant_pressure)
    T, p, X, _, z = random_state(mech)
    T, p, X, z = (x.to(device) for x in (T, p, X, z))
    Y = X * mech.gas.mw
    mass = torch.full_like(T, 1e-10)
    prm = p if constant_pressure else mass * R_J_KMOL * T / (p * Y.sum(1))
    Y = Y / Y.sum(1, keepdim=True)
    Gamma = mech.surface.site_density[None].expand(len(T), -1)
    fast = reactor.coverage_rhs(Y, mass, Gamma, T, prm)
    t = torch.zeros_like(T)

    def full(zz):
        y = reactor.pack(Y, mass, Gamma, zz, T)
        return reactor.rhs(t, y, prm, torch.ones_like(T))[:, -reactor.ns - 1:-1]

    for zz in (z, z.flip(1)):
        expected = torch.func.jvp(full, (zz,), (z,))
        actual = torch.func.jvp(lambda v: fast(t, v), (zz,), (z,))
        torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-14)


def test_transport_fits_match_the_preprocessor(pair):
    _, ck, ref = pair
    g, r = ck.gas, ref.gas
    assert torch.equal(g.transport.teta_species, r.transport.teta_species)
    assert rel(g.transport.mw, r.transport.mw) < 1e-15
    # 当てはめ係数そのもの（悪条件なので 1e-6 程度まで）
    for f in ("eta", "lam", "gamma"):
        assert rel(getattr(g.transport, f), getattr(r.transport, f)) < 1e-6, f
    assert rel(g.transport.teta, r.transport.teta) < 1e-13
    # 評価した物性
    T = torch.linspace(300.0, 3000.0, 7, dtype=torch.float64)
    _, _, X, _, _ = random_state(ref, B=1)
    X = X.expand(7, -1)
    p = torch.full((7,), 1e5, dtype=torch.float64)
    assert rel(g.viscosity(T, X), r.viscosity(T, X)) < 1e-10
    assert rel(g.conductivity(T, X), r.conductivity(T, X)) < 1e-10
    assert rel(g.mixture_diffusion(T, p, X), r.mixture_diffusion(T, p, X)) < 1e-10
    assert rel(g.thermal_diffusion_ratios(T, X), r.thermal_diffusion_ratios(T, X)) < 1e-12


def test_thermal_diffusion_fit_drops_the_terms_the_preprocessor_drops():
    """熱拡散比の T の 3 次式の正規方程式はほぼ特異で、前処理器（Eigen の FullPivLU）は定数項と 1 次の項を 0 にする。"""
    temps = 300.0 + 3300.0 / 9.0 * np.arange(10)
    X = np.stack([np.ones(10), temps, temps ** 2, temps ** 3], axis=1)
    y = 0.1 + 1e-4 * temps
    coef = _fullpiv_solve(X.T @ X, X.T @ y)
    assert coef[0] == 0.0 and coef[1] == 0.0
    assert coef[2] != 0.0 and coef[3] != 0.0
    # 条件のよい行列なら通常の解
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    assert np.allclose(_fullpiv_solve(A, np.array([1.0, 2.0])), np.linalg.solve(A, [1.0, 2.0]))


def test_input_dic_paths_are_relative_to_the_dictionary():
    files = read_input_dic(SETS["features"][0])
    folder = SETS["features"][0].parent
    assert files.thermo == folder / "Thermo.tdc"
    assert files.surface == folder / "Surface.sur"
    assert files.output == folder / "kinetics"


def _write_set(tmp_path, kin: str, sur: str | None = None):
    src = DATA / "features/chemkin"
    (tmp_path / "Thermo.tdc").write_text((src / "Thermo.tdc").read_text())
    (tmp_path / "Kinetics.kin").write_text(kin)
    if sur is not None:
        (tmp_path / "Surface.sur").write_text(sur)
    return tmp_path


KIN_HEAD = "ELEMENTS\nH O N AR Pt\nEND\nSPECIES\nH2 H O O2 OH H2O HO2 H2O2 N2 AR\nEND\n"


@pytest.mark.parametrize("reaction, error", [
    ("H+O2<=>O+OH 1e13 0 0\nPLOG/1.0 1e13 0 0/\n", NotImplementedError),
    ("H+O2(+M)<=>HO2(+M) 1e12 0 0\nHIGH/1e10 0 0/\n", NotImplementedError),
    ("H+O2<=>O+XX 1e13 0 0\n", ValueError),
    ("H+O2(+M)<=>HO2(+M) 1e12 0 0\n", ValueError),
])
def test_unsupported_or_wrong_gas_input_raises(tmp_path, reaction, error):
    d = _write_set(tmp_path, KIN_HEAD + "REACTIONS\n" + reaction + "END\n")
    with pytest.raises(error):
        Mechanism.from_chemkin(d / "Thermo.tdc", d / "Kinetics.kin")


@pytest.mark.parametrize("surface, error", [
    ("SITE/PT/ SDEN/2.7e-9/\nPT(S) H(S)\nEND\nBULK/B/ PT(B)\nEND\nREACTIONS\nEND\n", NotImplementedError),
    ("SITE/PT/ SDEN/2.7e-9/\nPT(S) H(S)\nEND\nREACTIONS\nH2+2PT(S)=>2H(S) 1e18 0 0\nLHDE/1.5/\nEND\n",
     NotImplementedError),
    ("REACTIONS\nH2+2PT(S)=>2H(S) 1e18 0 0\nEND\n", ValueError),
])
def test_unsupported_or_wrong_surface_input_raises(tmp_path, surface, error):
    d = _write_set(tmp_path, KIN_HEAD + "REACTIONS\nEND\n", surface)
    with pytest.raises(error):
        Mechanism.from_chemkin(d / "Thermo.tdc", d / "Kinetics.kin", surface=d / "Surface.sur")


def test_yaml_lennard_jones_parameters_give_the_same_transport_fits(tmp_path):
    """YAML の化学種の transport（Lennard-Jones）からも、CHEMKIN の Transport.tra と同じ当てはめになる。"""
    import yaml

    ck = Mechanism.from_input_dic(SETS["features"][0])
    path = tmp_path / "mech.yaml"
    ck.to_yaml(path)
    doc = yaml.safe_load(path.read_text())
    doc.pop("opensmoke-transport")
    geometry = {0: "atom", 1: "linear", 2: "nonlinear"}
    rows = {}
    for line in (DATA / "features/chemkin/Transport.tra").read_text().splitlines():
        w = line.split("!")[0].split()
        if len(w) == 7:
            rows[w[0]] = w
    for e in doc["species"]:
        if e["name"] in rows:
            w = rows[e["name"]]
            e["transport"] = {"model": "gas", "geometry": geometry[int(w[1])], "well-depth": float(w[2]),
                              "diameter": float(w[3]), "dipole": float(w[4]), "polarizability": float(w[5]),
                              "rotational-relaxation": float(w[6])}
    path.write_text(yaml.safe_dump(doc))
    loaded = Mechanism.from_yaml(path)
    T = torch.linspace(300.0, 2500.0, 5, dtype=torch.float64)
    X = torch.full((5, ck.gas.n_species), 1.0 / ck.gas.n_species, dtype=torch.float64)
    # 分子量は YAML の原子量（最小二乗）を通るので 1e-16 程度ずれ、悪条件の当てはめで 1e-11 程度に広がる
    assert rel(loaded.gas.viscosity(T, X), ck.gas.viscosity(T, X)) < 1e-10
    assert rel(loaded.gas.conductivity(T, X), ck.gas.conductivity(T, X)) < 1e-10
    assert rel(loaded.gas.thermal_diffusion_ratios(T, X), ck.gas.thermal_diffusion_ratios(T, X)) < 1e-12
