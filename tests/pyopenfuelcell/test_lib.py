"""等温リチウムイオン電池。閉じた系の電荷・Li 収支と上流例題の電圧を確認する。"""

import pytest
import torch

from pyopenfuelcell.battery import LithiumIonBattery
from pyopenfuelcell.battery.model import D_SOLID, F_CONST, RADIUS, Particles

# openFuelCell2 72e4415、OpenFOAM v2606、上流の 1, 120, 240 s の Battery 行。
REFERENCE = {
    "LIB_DFN": (3.9833638203855153, 3.9689513064357387, 3.9616552552135302),
    "LIB_NP": (4.0081468125535746, 4.0064847569585975, 4.0062342352206093),
}


@pytest.mark.parametrize("case", REFERENCE)
def test_discharge(case):
    """断面一様なので 2 次元でも上流 3 次元と同じ電圧。Li 移動量は I t/F。"""
    s = LithiumIonBattery(case, dimension=2)
    assert s.mesh.n_cells == 29 and s.salt.n_cells == 27
    assert s.mesh.patch("frontAndBack").is_empty
    assert s.cs.shape == (24, 12)
    assert s.temperature == 298.15
    current, ce = (1e-3, 1000) if case == "LIB_DFN" else (1e-5, 10)
    assert torch.all(s.ce == ce)
    start = s.report()
    assert start["voltage"] == pytest.approx(4.01)
    history = s.run()
    assert len(history) == 240
    for step, expected in zip((1, 120, 240), REFERENCE[case]):
        row = history[step - 1]
        assert row["time"] == step
        assert row["voltage"] == pytest.approx(expected, abs=1e-9)
        assert row["lithiumElectrolyte"] == pytest.approx(start["lithiumElectrolyte"], abs=1e-17)
        for side, sign in (("negative", -1), ("positive", 1)):
            assert row["I" + side] == pytest.approx(sign * current, abs=1e-12)
            assert row["J" + side] == pytest.approx(-sign * current, abs=1e-13)
            transferred = row["lithium" + side.capitalize()] - start["lithium" + side.capitalize()]
            assert transferred == pytest.approx(sign * current * step / F_CONST, abs=2e-16)


@pytest.mark.parametrize("case", REFERENCE)
def test_open_circuit(case):
    """一様な平衡状態に反応電流・拡散・温度変化が生じない。"""
    s = LithiumIonBattery(case, dimension=2, ny=2, current_density=0)
    initial = s.cs.clone()
    s.run(3)
    assert float(s.voltage) == pytest.approx(4.01, abs=1e-13)
    torch.testing.assert_close(s.cs, initial, rtol=0, atol=1e-10)
    assert s.j_f.abs().max() < 1e-12
    assert s.i_phi.abs().max() < 1e-14
    assert torch.all(s.ce == s.c_ref)
    assert s.temperature == 298.15


def _net_outflow(mesh, flux):
    net = torch.zeros_like(mesh.V)
    net.index_add_(0, mesh.own_int, flux)
    net.index_add_(0, mesh.neighbour, -flux)
    return net


@pytest.mark.parametrize("case", REFERENCE)
@pytest.mark.parametrize("direction", [1, -1])
def test_local_balances(case, direction):
    """電流の向きを変え、全セルで電解質の電荷・塩と固相の Li を照合する。"""
    s = LithiumIonBattery(case, dimension=2, ny=2, dt=0.5, current_density=0.1 * direction)
    s.step()
    previous = s.ce.clone()
    solid = s.cs_average
    s.step()
    assert (4.01 - s.voltage) * direction > 0
    m = s.salt
    source = s.j_volume * m.V
    assert torch.all(source[m.cell_zones["separator"]] == 0)
    torch.testing.assert_close(_net_outflow(m, s.i_phi), source, atol=1e-14, rtol=0)
    stored = (s.ce - previous) * m.V * s.porosity / s.dt
    net = stored + _net_outflow(m, s.molar_flux)
    factor = 0.6 if case == "LIB_DFN" else 1.0
    torch.testing.assert_close(net, factor * source / F_CONST, atol=1e-21, rtol=0)
    change = -3 * s.dt * s.j_f / (RADIUS * F_CONST)
    torch.testing.assert_close(s.cs_average - solid, change, atol=3e-11, rtol=0)
    if case == "LIB_NP":
        # PF₆⁻ は無反応。Li⁺ と同じ濃度変化を負イオンの泳動・拡散だけで満たす。
        pf6 = s.molar_flux - s.i_phi / F_CONST
        torch.testing.assert_close(stored, -_net_outflow(m, pf6), atol=1e-21, rtol=0)


@pytest.mark.parametrize("n", [2, 12, 31])
def test_spherical_diffusion(n):
    """球の解析解 c(r,t)=c0+a(r²+6Dt)。一定流束 −2aDR の下で殻中心の値が厳密に進む。"""
    dt = 3.0
    p = Particles(n, dt, "cpu")
    radius = (torch.arange(n, dtype=torch.float64) + 0.5) * RADIUS / n
    a = -1000 / RADIUS**2
    initial = 20000 + a * radius.square()
    j = -2 * a * D_SOLID * RADIUS * F_CONST
    final = initial @ p.euler + p.response * j
    torch.testing.assert_close(final, initial + 6 * a * D_SOLID * dt, atol=5e-11, rtol=0)


@pytest.mark.parametrize("options", [{"dimension": 2, "nz": 2}, {"case": "SOFC"}, {"n_radial": 1}, {"dt": 0}])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        LithiumIonBattery(**options)
