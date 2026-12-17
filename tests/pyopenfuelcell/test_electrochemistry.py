"""電位の方程式・Butler–Volmer・Nernst の試験（ガスの組成は固定）。"""

import math

import pytest
import torch

from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh
from pyopenfuelcell import FuelCell
from pyopenfuelcell.electrochemistry import F_CONST, nernst_potential
from pyopenfuelcell.gas import GasMixture
from pyopenfuelcell.potential import ElectricRegion
from pyopenfuelcell.regions import RegionSpec, build_regions


def _small_cell(**kw):
    return FuelCell.planar(dimension=2, cells_length=6, **kw)


def test_reversible_potential_matches_tabulated_gibbs_energy():
    """H2 + 0.5 O2 → H2O(g) の標準起電力。NIST-JANAF の ΔG_f(H2O, g) は 1000 K で −192.59 kJ/mol（E0 = 0.998 V）。"""
    T = torch.tensor([1000.0], dtype=torch.float64)
    p = torch.tensor([1.0e5], dtype=torch.float64)
    fuel = GasMixture.from_names(["H2", "H2O"])
    air = GasMixture.from_names(["O2", "N2"])
    E_a = nernst_potential(fuel, {"H2": -1.0, "H2O": 1.0}, 2.0, p, T, torch.tensor([[1.0, 1.0]]))
    E_c = nernst_potential(air, {"O2": -0.5}, -2.0, p, T, torch.tensor([[1.0, 0.0]]))
    E0 = float(E_c - E_a)
    assert abs(E0 - 192590.0 / (2 * F_CONST)) < 3e-3
    # 組成の依存：E = E0 + RT/(2F) ln(X_H2 X_O2^0.5 / X_H2O)
    X = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    E_a2 = nernst_potential(fuel, {"H2": -1.0, "H2O": 1.0}, 2.0, p, T, X)
    E_c2 = nernst_potential(air, {"O2": -0.5}, -2.0, p, T, torch.tensor([[0.21, 0.79]], dtype=torch.float64))
    expect = E0 + 8.314462618 * 1000.0 / (2 * F_CONST) * math.log(0.21 ** 0.5)
    assert abs(float(E_c2 - E_a2) - expect) < 1e-10


BLOCK = """
convertToMeters 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1)
           (0 0 3) (1 0 3) (1 1 3) (0 1 3) );
blocks ( hex (0 1 2 3 4 5 6 7) a (1 1 4) simpleGrading (1 1 1)
         hex (4 5 6 7 8 9 10 11) b (1 1 6) simpleGrading (1 1 1) );
boundary ( low { type patch; faces ((0 3 2 1)); } high { type patch; faces ((8 9 10 11)); } );
"""


def test_ohmic_stack_conserves_current_across_conductivity_jump():
    """2 層の直列抵抗。全部の面を同じ電流が通り、集電体の電流は厳密な直列抵抗と一致する（調和平均）。"""
    mesh = block_fv_mesh(parse_foam_text(BLOCK), dtype=torch.float64)
    region = build_regions(mesh, [RegionSpec("e", "electric", ("a", "b"))])["e"]
    sig = torch.where(region.mesh.C[:, 2] < 1, torch.tensor(20.0), torch.tensor(1.0)).double()
    er = ElectricRegion(region, sig, 0.0, collector="high", collector_value=1.0)
    er.phi.boundary[region.mesh.patch_index("low")] = type(er.phi.patch_field("high"))(
        region.mesh.patch("low"), region.mesh, 1, {"type": "fixedValue", "value": 0.0})
    er.solve()
    m = region.mesh
    flux = er.last_flux
    I_high = er.collector_current()
    I_low = float(flux[m.patch("low").slice].sum())
    # 電流は高い電位の high から入って low へ出る。内部面の向き（+z）の電流はどこも I_high（負）
    torch.testing.assert_close(flux[: m.n_internal_faces], torch.full((m.n_internal_faces,), I_high,
                                                                       dtype=torch.float64))
    assert abs(I_high + I_low) < 1e-12
    # 面の導電率は調和平均なので、離散解は厳密な直列抵抗 R = L_a/σ_a + L_b/σ_b（面積 1）と一致する
    R = 1.0 / 20.0 + 2.0 / 1.0
    assert abs(I_high + 1.0 / R) < 1e-12


@pytest.mark.parametrize("control", [{"voltage": 0.8}, {"current_density": 5000.0}])
def test_charge_balance_and_control(control):
    cell = _small_cell()
    s = cell.solver(solve_flow=False, **control)
    for _ in range(25):
        rec = s.coupling_step()
    # 燃料極・空気極の反応電流と集電体の電流が一致（電荷の保存）。電位は PCG（相対残差 1e-12）で解くので、
    # 直接法の丸めの程度（1e-10）ではなく 1e-7 で見る
    assert abs(rec["I_anode"] - rec["I_cathode"]) < 1e-7 * abs(rec["I_anode"])
    assert abs(rec["collector_current"] - rec["I_cathode"]) < 1e-7 * abs(rec["I_cathode"])
    assert rec["I_anode"] > 0  # SOFC の向き
    if "voltage" in control:
        assert abs(rec["voltage"] - 0.8) < 1e-12
    else:
        assert abs(rec["current_density"] - 5000.0) < 1e-7 * 5000.0
        assert 0.5 < rec["voltage"] < 1.2
    # イオンの領域には固定値が無いので、電子 + イオンの電流の湧き出しの合計は 0
    total = sum(float((er.S * er.mesh.V).sum()) for er in s.electric.values())
    assert abs(total) < 1e-7 * rec["I_anode"]


def test_electrolysis_reverses_current():
    """SOEC（上流 run/SOEC の条件）：電流の向きが逆で、電圧は開回路電圧より高い。上流と同じく反応の向き（n の符号）も
    逆にしているので、各電極の反応電流 ∫j dV は正のまま。"""
    from pyopenfuelcell import Electrolyzer

    cell = Electrolyzer.planar(dimension=2, cells_length=6)
    s = cell.solver(solve_flow=False)
    for _ in range(25):
        rec = s.coupling_step()
    assert rec["current_density"] == pytest.approx(-8000.0, rel=1e-7)
    assert rec["I_anode"] == pytest.approx(-rec["collector_current"], rel=1e-7)
    assert rec["voltage"] > 1.0


@pytest.mark.parametrize("dimension", [2, 3])
def test_iterative_and_direct_potential_solvers_agree(dimension):
    """電位の PCG（変数分離の前処理）と疎行列の直接法が同じ解を与える。"""
    kw = {"cells_length": 6} if dimension == 2 else {"cells_length": 4, "cells_channel_width": 4, "cells_rib": 2}
    out = {}
    for solver in ("pcg", "direct"):
        s = FuelCell.planar(dimension=dimension, **kw).solver(current_density=5000.0, solve_flow=False,
                                                               linear_solver=solver)
        expect = ("pcg", "separable") if solver == "pcg" else ("direct", None)
        assert all((er.solver, er._pcg and er._pcg.preconditioner) == expect for er in s.electric.values())
        for _ in range(4):
            rec = s.coupling_step()
        out[solver] = (rec, {k: er.phi.internal.clone() for k, er in s.electric.items()})
    for k, phi in out["pcg"][1].items():
        assert float((phi - out["direct"][1][k]).abs().max()) < 1e-7
    assert out["pcg"][0]["voltage"] == pytest.approx(out["direct"][0]["voltage"], abs=1e-7)
