"""流体の領域（SIMPLEC・化学種・DGM）と電気化学の連成の試験（2 次元の小さいセル）。"""

import pytest
import torch

from pyopenfuelcell import FuelCell
from pyopenfuelcell.electrochemistry import F_CONST


@pytest.fixture(scope="module", params=["fixedValue", "totalFlux"])
def coupled(request):
    cell = FuelCell.planar(dimension=2, cells_length=12)
    s = cell.solver(voltage=0.7, fluid_options={"inlet_species": request.param})
    s.run(80)
    return request.param, s


def test_mass_and_species_balance(coupled):
    """収束後：各流体の領域で、出入りの質量流量 = 電極反応の ∫ṁ dV、化学種の境界の流出（対流 + 拡散）= ∫S dV。"""
    _, s = coupled
    for name, fl in s.fluids.items():
        S, mdot = s.species_sources(name)
        net = fl.patch_mass_flow(fl.inlet_patch) + fl.patch_mass_flow(fl.outlet_patch)
        src = float((mdot * fl.mesh.V).sum())
        assert abs(net - src) < 1e-6 * abs(src)  # 反応の更新の 1 反復の遅れの分だけずれる
        for sp, b in fl.species_balance(S).items():
            assert abs(b["imbalance"]) < 5e-3 * abs(b["source"]), (name, sp, b)


def test_reaction_rates_match_current(coupled):
    """H2 の消費 = I/(2F)、O2 の消費 = I/(4F)（物質量）。電荷の保存も成り立つ。"""
    _, s = coupled
    r = s.report()
    assert abs(r["I_anode"] - r["I_cathode"]) < 1e-8 * r["I_anode"]
    for name, sp, n in (("fuel", "H2", 2.0), ("air", "O2", 4.0)):
        fl = s.fluids[name]
        S, _ = s.species_sources(name)
        k = fl.species.index(sp)
        mol = -float((S[:, k] * fl.mesh.V).sum()) / float(fl.gas.W[k])
        assert mol == pytest.approx(r["I_anode"] / (n * F_CONST), rel=1e-10)


def test_inlet_species_option(coupled):
    """上流と同じ固定値の入口では、拡散で H2 が余分に入り、利用率が 1 を超えうる。totalFlux では入口の拡散は 0 で、
    H2 の利用率 < 1。"""
    mode, s = coupled
    fl = s.fluids["fuel"]
    k = fl.species.index("H2")
    W = float(fl.gas.W[k])
    conv_in = -float(fl.patch_species_flow(fl.inlet_patch)[k]) / W * 2.0 * F_CONST
    diff_in = -fl.patch_species_diffusion(fl.inlet_patch, k) / W * 2.0 * F_CONST
    util = s.report()["I_anode"] / conv_in
    if mode == "fixedValue":
        assert diff_in > 0.1 * conv_in
    else:
        assert diff_in == 0.0
        assert 0.0 < util < 1.0


def test_flow_fields_are_physical(coupled):
    _, s = coupled
    for fl in s.fluids.values():
        assert bool(torch.isfinite(fl.U.internal).all())
        assert float(fl.p.internal.min()) > 0.99e5
        Y = fl.Y
        assert float(Y.min()) >= 0.0 and float(Y.max()) <= 1.0
        torch.testing.assert_close(Y.sum(-1), torch.ones_like(Y[:, 0]))
    # 空気は入口から出口へ流れ、出口の O2 は入口より少ない
    air = s.fluids["air"]
    assert air.patch_mass_flow(air.inlet_patch) < 0 < air.patch_mass_flow(air.outlet_patch)
    assert float(air.outlet_mean_mass_fractions()[0]) < 0.23


def test_soec_produces_hydrogen_with_porous_fsg():
    """SOEC（上流 run/SOEC）：多孔質は porousFSG（DGM の面の補正なし）、燃料の入口は水蒸気だけ。
    H2 の正味の流出 = |I|/(2F)、O2 の正味の流出 = |I|/(4F)、空気の出口の O2 は入口より多い。"""
    from pyopenfuelcell import Electrolyzer

    s = Electrolyzer.planar(dimension=2, cells_length=12).solver()
    s.run(80)
    r = s.report()
    assert r["current_density"] == pytest.approx(-8000.0, rel=1e-6)
    I = abs(r["collector_current"])
    fuel, air = s.fluids["fuel"], s.fluids["air"]
    assert fuel.fsg_active and not fuel.dgm_active
    for fl, sp, n in ((fuel, "H2", 2.0), (air, "O2", 4.0)):
        k = fl.species.index(sp)
        net = sum(float(fl.patch_species_flow(p)[k]) + fl.patch_species_diffusion(p, k)
                  for p in (fl.inlet_patch, fl.outlet_patch))
        assert net / float(fl.gas.W[k]) == pytest.approx(I / (n * F_CONST), rel=1e-3)
    assert r["Y_O2_out"] > 0.23 and r["Y_H2_out"] > 0.0


def test_write_vtk(tmp_path):
    from pyopenfoam.vtk import write_vtu  # noqa: F401  （VTK の書き出しが使えること）

    s = FuelCell.planar(dimension=2, cells_length=6).solver(voltage=0.7)
    s.run(2)
    paths = s.write_vtk(tmp_path)
    assert sorted(p.name for p in paths) == sorted(["phiEA.vtu", "phiEC.vtu", "phiI.vtu", "air.vtu", "fuel.vtu",
                                                     "main.vtu"])
    text = (tmp_path / "fuel.vtu").read_text()
    for name in ("Y_H2", "X_H2O", "D_H2", "\"j\"", "\"eta\"", "\"U\""):
        assert name in text


def test_run_stops_when_steady():
    s = FuelCell.planar(dimension=2, cells_length=6).solver(voltage=0.7)
    hist = s.run(400, steady_tol=1e-6)
    assert hist[-1]["steady"] and len(hist) < 400


def test_fluid_solvers_without_separable_preconditioner():
    """変数分離の前処理が使えない格子（断面が大きいなど）でも、Jacobi の PCG・BiCGStab で同じ解になる。"""
    jac = {"p_solver": {"solver": "pcg", "preconditioner": "jacobi", "tolerance": 1e-12, "maxIter": 20000},
           "Y_solver": {"solver": "bicgstab", "preconditioner": "jacobi", "tolerance": 1e-11, "maxIter": 20000}}
    out = {}
    for name, fo in (("jacobi", jac), ("auto", {})):
        s = FuelCell.planar(dimension=2, cells_length=8).solver(voltage=0.7, fluid_options=fo)
        s.run(30)
        out[name] = s.report()
        if name == "jacobi":
            assert all((fl._p_pcg.preconditioner, fl._Y_krylov.preconditioner) == ("jacobi", "jacobi")
                       for fl in s.fluids.values())
    assert out["jacobi"]["current_density"] == pytest.approx(out["auto"]["current_density"], rel=1e-7)
    assert out["jacobi"]["Y_H2_out"] == pytest.approx(out["auto"]["Y_H2_out"], rel=1e-6)
