# ruff: noqa: N999
"""低温 PEMFC の面反応。2 次元断面で電流列、膜、気液の境界と主メッシュを照合する。"""

import math

import pytest
import torch

from pyopenfoam import fvc
from pyopenfuelcell import FuelCell, pemfc_surface_properties
from pyopenfuelcell.pem import liquid_enthalpy
from pyopenfuelcell.pem_surface import WATER
from pyopenfuelcell.two_phase import RHO


def _solver(properties=None, **kw):
    return FuelCell.planar(cell_type="PEMFC_surface", dimension=2, cells_length=8, properties=properties).solver(**kw)


def test_defaults_and_upstream_first_step():
    s = _solver()
    data = s.cell.properties.surface
    assert not s.electric and not s.reactions and s.dissolved is None
    assert s.T0 == 353.15 and s.current_density == 8000 and s.interface_heat
    assert data["asr"] == 1e-5 and data["fuel"]["j0"] == 2000 and data["air"]["j0"] == 0.0024
    d = data["membrane"]
    assert d["gas_rate"] == d["liquid_rate"] == 2e-6
    assert d["liquid_lambda"] == 15.8 and d["drag"] == 0.12 and d["rho_on_ew"] == 1964
    assert s.cell.spec.cells_electrolyte == 10 and (s.membrane.hydration == 8).all()
    assert (s.fluids["air"].alpha == 1).all()
    r = s.run(1)[0]
    # 上流 72e4415 の反応更新。初回の一様な膜では 2 次元の面積・水量・熱量は 3 次元の半分。
    assert r["voltage"] == pytest.approx(0.547582443131, abs=1e-10)
    assert r["membrane_water"] * 2 == pytest.approx(2.09941026842e-5, rel=1e-10)
    assert r["water_balance"] * 2 == pytest.approx(1.57821338391e-7, rel=1e-9)
    assert r["heat"] * 2 == pytest.approx(0.589799164358, rel=1e-10)
    assert r["sorption_heat"] * 2 == pytest.approx(-0.00649035313468, rel=1e-10)
    assert abs(r["water_balance"] + float(s.membrane.relaxation)) < 1e-17


def test_series_resistance_and_inverse_voltage():
    s = _solver()
    m = s.membrane
    # 半分ずつ λ=4,8 の 2 層。奇数列だけ全厚で λ=8。
    m.hydration[(m.mesh.C[:, 2] < 0) & (m.columns % 2 == 0)] = 4
    s.update_reactions()
    factor = math.exp(1268 * (1 / 303 - 1 / s.T0))
    r4, r8 = (1e-5 / ((0.514 * w - 0.326) * factor) for w in (4, 8))
    assert m.resistance[::2].tolist() == pytest.approx([r4 + r8] * 4, rel=1e-11)
    assert m.resistance[1::2].tolist() == pytest.approx([2 * r8] * 4, rel=1e-11)
    assert (s.surface.j[::2] < s.surface.j[1::2]).all()
    # 列ごとに起電力 − 電圧 = 両極の過電圧 + 膜・接触の電圧降下。
    rx = s.surface
    gas = s.fluids["fuel"].gas
    loss = rx.j * (m.resistance + 1e-5)
    for name in ("fuel", "air"):
        j0 = rx.electrodes[name].exchange(s.fluids[name])
        loss += gas.R * s.T0 / gas.F * torch.asinh(rx.j / (2 * j0))
    torch.testing.assert_close(rx.E - loss, torch.full_like(loss, rx.voltage), rtol=0, atol=1e-10)
    assert float((rx.j @ rx.area) / rx.area.sum()) == pytest.approx(8000, abs=1e-6)
    assert (fvc.div_flux(m.mesh, m.current) * m.mesh.V).abs().max() < 1e-14
    pot = _solver(voltage=rx.voltage)
    pot.membrane.hydration[(m.mesh.C[:, 2] < 0) & (m.columns % 2 == 0)] = 4
    pot.update_reactions()
    torch.testing.assert_close(pot.surface.j, rx.j, rtol=1e-9, atol=0)


def test_phase_flux_and_dry_start():
    s = _solver()
    air = s.fluids["air"]
    side = s.surface.electrodes["air"]
    s.update_reactions()
    assert (side.liquid > 0).all() and (air.alpha == 1).all()
    assert not s.membrane.liquid_out["air"].any()
    assert not air.liquid_source.any()
    alpha = air.gas_fraction.patch_field(side.name).value
    assert ((alpha > 0) & (alpha < 1)).all()
    for U, flux, a, rho, rate in ((air.U, air.gas_flux, alpha, air.rho_b[side.b], side.total),
                                  (air.water_velocity, air.water_flux, 1 - alpha, RHO, side.liquid)):
        q = (U.patch_field(side.name).value * air.mesh.Sf[side.faces]).sum(-1)
        torch.testing.assert_close(q, flux[side.faces], rtol=1e-13, atol=0)
        torch.testing.assert_close(a * rho * q, -rate, rtol=1e-11, atol=0)
    air._time_scale()
    air._transport_alpha()
    assert (air.alpha[side.cells] < 1).all() and (air.alpha >= 0).all()
    torch.testing.assert_close(air.liquid_mass_flux[side.faces], -side.liquid, rtol=1e-11, atol=0)
    # 初回は内部の流束も相間移動も 0。局所刻みで増えた液量が注入量に一致する。
    assert float(((1 - air.alpha) * air.rdt) @ air.mesh.V * RHO) == pytest.approx(float(side.liquid.sum()), rel=1e-10)


@pytest.mark.parametrize("thermal", [False, True])
def test_mass_species_and_membrane_balance(thermal):
    p = pemfc_surface_properties()
    p.surface["membrane"]["relax"] = False
    s = _solver(p, thermal=thermal)
    s.run(6)
    assert s.history[-1]["I_anode"] == pytest.approx(s.history[-1]["I_cathode"], abs=1e-13)
    m = s.membrane
    assert abs(float(m.balance)) < 1e-17 and (m.hydration > 0).all()
    assert m.liquid_out["air"].abs().sum() > 0
    total = 0.
    for name, side in s.surface.electrodes.items():
        fl = s.fluids[name]
        assert not s.species_sources(name)[0].any()
        torch.testing.assert_close(fl.phi[side.faces], -side.total)
        total += side.total.sum()
        mol = side.current / (2 * fl.gas.F)
        torch.testing.assert_close(side.production[:, 0] / fl.gas.W[0], -mol / (1 if name == "fuel" else 2))
        torch.testing.assert_close(side.production[:, 1], m.gas_out[name] * WATER)
        if name == "air":
            torch.testing.assert_close(side.liquid, WATER * (mol + m.liquid_out[name]))
            total += side.liquid.sum()
        for k in range(fl.n - 1):
            flux = fl.patch_species_flow(side.name)[k] + fl.patch_species_diffusion(side.name, k)
            assert float(flux + side.production[:, k].sum()) == pytest.approx(0., abs=1e-17)
        bc = m.boundaries[name]
        f = bc.patch.slice
        diffusion = m.rho_on_ew * m.D[bc.patch.face_cells] * bc.delta_coeffs * m.mesh.magSf[f]
        outward = m.drag[f] * bc.value - diffusion * (bc.value - m.hydration[bc.patch.face_cells])
        torch.testing.assert_close(outward, (m.gas_out[name] + m.liquid_out[name])[m.order[name]],
                                   rtol=0, atol=1e-17)
    assert abs(float(total)) < 1e-17
    if thermal:
        assert torch.isfinite(s.thermal.T.internal).all()


def test_heat_of_reaction_and_sorption():
    p = pemfc_surface_properties()
    p.surface["membrane"]["sorption_heat"] = 1200.
    s = _solver(p, thermal=True, interface_heat=False)
    s.update_reactions()
    rx, m = s.surface, s.membrane
    T = torch.full_like(rx.area, s.T0)
    h = WATER * liquid_enthalpy(T)
    exchange = 0.
    for name, fl in s.fluids.items():
        gas = fl.gas
        molar = gas.R * T[:, None] * gas.h_over_RT(T)
        h -= molar[:, 0] * (1 if name == "fuel" else 0.5)
        vapour = molar[:, 1] / gas.W[1]
        exchange += (m.gas_out[name] * (liquid_enthalpy(T) - vapour) * WATER).sum()
    exchange -= 1200 * m.balance
    power = (rx.area * rx.j * (-h / (2 * gas.F) - rx.voltage)).sum()
    s.thermal.map_to_cell()
    assert float(s.thermal.Q @ s.cell.mesh.V) == pytest.approx(float(power + exchange), rel=1e-12)
    assert not s.thermal.rhoCpPhi[rx.main_faces].any()


def test_reject_electrolysis():
    with pytest.raises(ValueError, match="fuel-cell"):
        _solver(current_density=-8000.).update_reactions()


def test_harmonic_interface_temperature_and_no_potential_equation(tmp_path):
    s = _solver(thermal=True)
    assert s.report()["lambda_mean"] == 8
    s.thermal.T.internal.fill_(350.)
    s.thermal.T.internal[s.membrane.main] = 360.
    s.thermal.map_to_fluids()
    s.update_reactions()
    assert s.solve_electric() == {}
    # 片側の輸送層セルは 4 µm、膜セルは 2 µm。harmonic では距離で逆数を重み付けする。
    expected = 3 / (2 / 350 + 1 / 360)
    for t in s.surface.gas_thermodynamics(s, harmonic=True)[:2]:
        torch.testing.assert_close(t, torch.full_like(t, expected), rtol=1e-12, atol=0)
    s.write_vtk(tmp_path)
    assert (tmp_path / "electrolyte.vtu").is_file()
