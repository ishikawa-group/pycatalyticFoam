"""上流 run/SOEC との比較で分かった、定常解だけでは検出できない差の回帰試験。"""

import pytest
import torch

from pyopenfoam.matrix import FvMatrix
from pyopenfuelcell import Electrolyzer
from pyopenfuelcell.flow import relax_diagonal_dominance


@pytest.fixture(scope="module")
def planar(tmp_path_factory):
    cell = Electrolyzer.planar(cells_length=8, cells_channel_width=4, cells_rib=2, cells_channel_height=4,
                               cells_interconnect=2, cells_electrode=2, cells_cl=2, cells_mpl=2, cells_electrolyte=2)
    # 分割前のメッシュだけを使う。時刻ディレクトリも C++ の解も不要。
    return cell, cell.write(tmp_path_factory.mktemp("soec"))


def test_momentum_relaxes_boundary_diagonal(planar):
    cell, _ = planar
    fuel = cell.solver().fluids["fuel"]
    eq = FvMatrix(fuel.U)
    eq.diag.fill_(3.0)
    pi = fuel.mesh.patch_index(fuel.inlet_patch)
    ids = fuel.mesh.patches[pi].face_cells
    eq.internal_coeffs[pi].fill_(2.0)
    relax_diagonal_dominance(eq, 0.5)
    assert torch.all(eq.D()[ids] == 10.0)  # (3 + 2) / 0.5
    torch.testing.assert_close(eq.source[ids], 5.0 * fuel.U.internal[ids])


def test_upstream_initial_fields_and_backflow(planar):
    cell, case = planar
    s = cell.solver(upstream_soec=case)
    fuel, air = s.fluids["fuel"], s.fluids["air"]
    assert s.max_phi_step == 0.2
    for fl, p0, p_out in ((fuel, 101325.0, 100000.0), (air, 100000.0, 101325.0)):
        fl.correct()
        assert torch.all(fl.p.internal == p0)
        assert torch.all(fl.p.patch_field(fl.outlet_patch).value == p_out)
        assert not fl.phi.any()
    assert torch.allclose(fuel.Y[:, 0], torch.full_like(fuel.Y[:, 0], 1 / 11))
    assert torch.all(fuel.Ya[0].patch_field("fuelOutlet").value == 0.1)
    assert float(fuel.D[:, 0].max()) == pytest.approx(0.000727985451758599, rel=1e-8)
    s.update_reactions()
    # 面積・反応層の厚みが等しければ初回（一様場）の積分電流は分割数によらない。
    assert s.reaction_currents() == pytest.approx({"anode": -0.46119587, "cathode": 16.691472}, rel=1e-7)
    assert s.electric["phiI"].reference_cells.tolist() == [0, 2, 4, 6]

    corrected = cell.solver().fluids["fuel"]
    assert corrected.inlet_species == "totalFlux"
    assert torch.all(corrected.Y[:, 0] == 0.1)
    assert torch.all(corrected.p.internal == 1e5)
    assert corrected.patch_mass_flow("fuelInlet") < 0
    for fl, ux in ((fuel, 0.5), (corrected, 0.0)):
        fl.phi[fl.mesh.patch("fuelOutlet").slice] = -1.0
        fl._update_inlet_outlet()
        assert fl.outlet_mean_velocity() == pytest.approx(ux)


def test_upstream_startup_and_thermal_secant(planar):
    cell, case = planar
    s = cell.solver(upstream_soec=case, thermal=True)
    th = s.thermal
    assert th.secant and th.reaction_entropy == "upstream"
    first = s.coupling_step()
    assert first["U_fuel_out"] == pytest.approx(0.60824, abs=1e-4)
    assert first["voltage"] == pytest.approx(1.07937, abs=1e-4)
    assert th.initial_convection is None and not th._c_sec.any()
    assert all(f._initial_convection is None for f in s.fluids.values())
    second = s.coupling_step()
    assert second["U_fuel_out"] < 0
    assert second["T_mean"] < first["T_mean"] < s.T0
    assert float(th._c_sec.max()) > 0


def test_secant_holds_small_changes_and_subtracts_implicit_heat(planar):
    cell, _ = planar
    th = cell.solver(thermal=True).thermal
    T = th.T.internal.clone()
    assert not th._secant_coefficient(T).any()
    th.Q.fill_(-10.0)
    th.dQdT.fill_(-2.0)
    assert torch.all(th._secant_coefficient(T + 2.0) == 3.0)
    th.Q.zero_()
    assert torch.all(th._secant_coefficient(T + 2.05) == 3.0)
    th.Q.fill_(1.0)
    assert not th._secant_coefficient(T + 3.0).any()


def test_partition_limiter_uses_each_ranks_outward_direction(planar):
    cell, case = planar
    fuel = cell.solver(upstream_soec=case).fluids["fuel"]
    conv = fuel._initial_convection
    m = fuel.mesh
    face = int(conv.cut[0])
    flux = torch.zeros_like(fuel.phi)
    flux[face] = 1.0
    # 一様場に丸め誤差がある場合の NVDTVD の分岐を、実機の丸め方によらず検査する。
    conv.owner[face] = -torch.finfo(m.dtype).eps
    eq = conv.div(flux, fuel.Ya[0])
    assert eq.diag[m.owner[face]] == 1.0
    assert eq.upper[face] == 0.0
    assert eq.diag[m.neighbour[face]] == pytest.approx(-0.5)
    assert eq.lower[face] == pytest.approx(-0.5)
