"""同じ物理量を異なる単位で入力。XML は既に SI と E/R に変換済み。"""

import math

import pytest
import torch
import yaml

from pyopensmoke import Mechanism

from .test_chemkin import SETS, random_state

# mol と molecule を独立に換算する。経路ごとの既定定数も検査対象に含める。
NA_CK, NA_CT = 6.022141793e23, 6.02214076e23
R_CK, R_CT = 8.3144621, 8.31446261815324
UNITS = [
    ("CAL", "cal/mol", 4.18443, 4.184),
    ("KCAL", "kcal/mol", 4184.43, 4184.),
    ("JOULES", "J/mol", 1., 1.),
    ("KJOULES", "kJ/mol", 1000., 1000.),
    ("KELVINS", "K", R_CK, R_CT),
    ("EVOLTS", "eV", NA_CK * 1.6021765314e-19, NA_CT * 1.602176634e-19),
]


@pytest.fixture(scope="module")
def canonical(tmp_path_factory):
    # features の第 2（被覆率依存）、第 4（可逆な表面二分子）、第 10 反応（気相＋表面、LANG）。
    # XML 中の H/R は SI へ換算済みなので、ここではその値自体を共通の基準とする。
    mech = Mechanism.from_opensmoke(SETS["features"][1])
    path = tmp_path_factory.mktemp("si") / "features.yaml"
    mech.to_yaml(path)
    return mech, path


@pytest.mark.parametrize("ck_unit,yaml_unit,j_ck,j_ct", UNITS)
@pytest.mark.parametrize("quantity", ["MOLES", "MOLECULES"])
def test_same_surface_rates_in_three_formats(tmp_path, canonical, ck_unit, yaml_unit, j_ck, j_ct, quantity):
    reference, template = canonical
    dic, _ = SETS["features"]
    src = dic.parent
    # SDEN は REACTIONS の単位と独立な mol/cm²。二次反応の A と一次吸着定数 K0 は N_A で割る。
    n = NA_CK if quantity == "MOLECULES" else 1.
    ck = tmp_path / "Surface.sur"
    ck.write_text(f"""SITE/PT/ SDEN/2.7063e-9/
    PT(S) H(S) H2O(S) OH(S) O(S)
END
REACTIONS {ck_unit} {quantity}
2H(S)=>H2+2PT(S) {3.7e21/n} 0 {67400/j_ck}
COV /H(S) 0.5 0 {-6000/j_ck}/
H(S)+O(S)<=>OH(S)+PT(S) {3.7e21/n} 0 {11500/j_ck}
H2+O(S)=>H2O(S) {1.e15/n} 0 {50000/j_ck}
LANG /H2 {200/n} 0 {-4184.43/j_ck} 1/
LANG /O2 {50/n} 0.5 {-8368.86/j_ck} 1/
END
""")
    direct = Mechanism.from_chemkin(src / "Thermo.tdc", src / "Kinetics.kin", ck)
    doc = yaml.safe_load(template.read_text())
    doc["phases"][0].update(kinetics="none", reactions="none")
    n = NA_CT if quantity == "MOLECULES" else 1.
    doc["units"] = {"quantity": "molec" if n > 1 else "mol", "length": "cm", "activation-energy": yaml_unit}
    doc["phases"][1]["site-density"] = 2.7063e-9 * n
    doc["surface-reactions"] = [doc["surface-reactions"][i] for i in (1, 3)]
    desorption, exchange = doc["surface-reactions"]
    desorption["coverage-dependencies"]["H(S)"]["E"] = -6000 * R_CT / (R_CK * j_ct)
    lh = doc["opensmoke-surface-reactions"]["reactions"][0]
    for entry, a, energy in ((desorption, 3.7e21, 67400.), (exchange, 3.7e21, 11500.), (lh, 1.e15, 50000.)):
        # E/R を固定するため、J/mol での E は R の差だけ変える。
        entry["rate-constant"].update(A=a/n, Ea=energy * R_CT / (R_CK * j_ct))
    path = tmp_path / "rates.yaml"
    path.write_text(yaml.safe_dump(doc))
    loaded = Mechanism.from_yaml(path)
    T, p, _, c, z = random_state(reference)
    G = reference.surface.site_density[None].expand(len(T), -1)
    rates = reference.surface.directional_reaction_rates(T, p, c, z, G)
    # 金属上の反応を濃度積、LANG を濃度の無次元化から別に計算。
    sites = z * G
    h2 = c[:, reference.gas.index("H2")]
    o2 = c[:, reference.gas.index("O2")]
    k1 = .2 * torch.exp(4184.43 / (R_CK*T))
    k2 = .05 * T.sqrt() * torch.exp(8368.86 / (R_CK*T))
    expected = 1.e12 * torch.exp(-50000 / (R_CK*T)) * h2 * sites[:, 4] / (1 + k1*h2 + k2*o2).square()
    torch.testing.assert_close(rates[0][:, 9], expected, atol=0, rtol=3e-14)
    for mech in (direct, loaded):
        s = mech.surface
        assert math.isclose(s.site_density.item(), G[0].item(), rel_tol=1e-14)
        for actual, ref in zip(s.directional_reaction_rates(T, p, c, z, G), rates):
            torch.testing.assert_close(actual, ref[:, [1, 3, 9]], atol=0, rtol=1e-13)
