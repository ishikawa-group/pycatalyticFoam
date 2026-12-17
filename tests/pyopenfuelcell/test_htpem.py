"""高温 PEM（HTPEMEC・HTPEMFC、上流 run/HTPEMEC・run/HTPEMFC）の試験：プロトン伝導の量論、重力（p_rgh）、
limitedLinearV、固定温度の壁（2 次元の小さいセル、壁の試験だけ 3 次元）。"""

import pytest
import torch

from pyopenfoam import fvc
from pyopenfuelcell import Electrolyzer, FuelCell
from pyopenfuelcell.electrochemistry import F_CONST
from pyopenfuelcell.flow import limited_linear_v_weights, limited_linear_weights
from pyopenfuelcell.gas import R_GAS, GasMixture


def _cell(cell_type, **kw):
    cls = Electrolyzer if cell_type == "HTPEMEC" else FuelCell
    return cls.planar(cell_type=cell_type, dimension=2, cells_length=12, **kw)


@pytest.fixture(scope="module", params=["HTPEMEC", "HTPEMFC"])
def htpem(request):
    # 上流の設定（化学種の limitedLinear 1、緩和がほぼ無い）では、空気の入口の近くで制限関数が 1 ステップごとに
    # 切り替わる周期 2 の振動が残る（Y で最大 5e-3、両極の電流の差 3e-5〜3e-4。C++ 版も同じ）。収支の試験は風上差分で収束させる
    s = _cell(request.param).solver(fluid_options={"Y_scheme": ("upwind",)})
    s.run(300)
    return request.param, s


def test_limited_linear_v_matches_scalar_for_one_component():
    """速度が 1 成分だけなら limitedLinearV の r は、その成分のスカラーの limitedLinear と同じ。"""
    s = _cell("HTPEMEC").solver()
    fl = s.fluids["fuel"]
    m = fl.mesh
    g = torch.Generator().manual_seed(0)
    ux = torch.rand(m.n_cells, generator=g, dtype=m.dtype)
    fl.U.internal = torch.stack([ux, torch.zeros_like(ux), torch.zeros_like(ux)], -1)
    fl.U.correct_boundary_conditions()
    phi = torch.randn(m.n_faces, generator=g, dtype=m.dtype)
    gradU = fvc.grad(fl.U, None).internal
    w_v = limited_linear_v_weights(m, phi, fl.U.internal, gradU, 1.0)
    w_s = limited_linear_weights(m, phi, ux, gradU[:, :, 0], 1.0)
    torch.testing.assert_close(w_v, w_s, rtol=0, atol=1e-14)


def test_mass_and_species_balance_with_gravity(htpem):
    """重力（p_rgh）を入れても、各流体の領域で質量と化学種の収支が閉じる。"""
    _, s = htpem
    for name, fl in s.fluids.items():
        assert fl.g is not None
        S, mdot = s.species_sources(name)
        net = fl.patch_mass_flow(fl.inlet_patch) + fl.patch_mass_flow(fl.outlet_patch)
        src = float((mdot * fl.mesh.V).sum())
        # 空気極は H2O と O2 の湧き出しがほぼ打ち消すので、正味の湧き出しではなく入口の流量（連続の式の誤差の尺度）で比べる
        inflow = abs(fl.patch_mass_flow(fl.inlet_patch))
        assert abs(net - src) < 1e-6 * inflow, (name, net, src, inflow)
        for sp, b in fl.species_balance(S).items():
            assert abs(b["imbalance"]) < 5e-3 * max(abs(b["source"]), 1e-12), (name, sp, b)


def test_proton_conductor_stoichiometry(htpem):
    """プロトン伝導：水素極で H2 が I/(2F) 生成（電解）・消費（燃料電池）、酸素極で O2 が I/(4F)、H2O が I/(2F)。"""
    kind, s = htpem
    r = s.report()
    I = r["I_anode"]
    assert abs(r["I_anode"] - r["I_cathode"]) < 1e-8 * abs(I)
    sign = 1.0 if kind == "HTPEMEC" else -1.0  # 電解で H2・O2 が増え H2O が減る
    for name, sp, n, sgn in (("fuel", "H2", 2.0, sign), ("air", "O2", 4.0, sign), ("air", "H2O", 2.0, -sign)):
        fl = s.fluids[name]
        S, _ = s.species_sources(name)
        k = fl.species.index(sp)
        mol = float((S[:, k] * fl.mesh.V).sum()) / float(fl.gas.W[k])
        assert mol == pytest.approx(sgn * abs(I) / (n * F_CONST), rel=1e-10), (name, sp)
    # 燃料極の水蒸気は反応しない（プロトンだけが電解質を通る）
    fl = s.fluids["fuel"]
    S, _ = s.species_sources("fuel")
    assert float(S[:, fl.species.index("H2O")].abs().max()) == 0.0


def test_hydrostatic_pressure_and_outlet(htpem):
    """熱力学の圧力 = p_rgh + ρ g·x（セル）。出口の p_rgh は固定値のまま。"""
    _, s = htpem
    for fl in s.fluids.values():
        # p_thermo は圧力補正の前の ρ で作るので、収束すれば一致する
        torch.testing.assert_close(fl.p_thermo, fl.p.internal + fl.rho * fl.gh, rtol=1e-10, atol=0.0)
        out = fl.p.patch_field(fl.outlet_patch).value
        assert torch.all(out == s.p_out[fl.name])


def test_htpemfc_air_has_three_species_with_nitrogen_closing():
    s = _cell("HTPEMFC").solver()
    air = s.fluids["air"]
    assert air.species == ["O2", "H2O", "N2"]
    assert float(air.y_in[2]) == pytest.approx(0.769)
    assert s.current_density == 8000.0 and s.max_phi_step == 0.2


@pytest.mark.parametrize("cell_type", ["HTPEMEC", "HTPEMFC"])
def test_total_heat_equals_enthalpy_minus_work(cell_type):
    """部分モルエントロピー：両極の反応熱 + Joule 熱 = I (−ΔH/(2F) − V)（燃料電池で I > 0、電解で I < 0）。"""
    s = _cell(cell_type).solver(solve_flow=False, thermal=True)
    th = s.thermal
    s.thermal = None  # 温度を初期値に止め、電気化学だけを収束させる（ΔH を 1 つの温度で評価するため）
    for _ in range(60):
        s.coupling_step()
    th.map_to_cell()
    r = s.report()
    gas = GasMixture.from_names(["H2", "H2O", "O2"])
    T = torch.tensor([s.T0], dtype=torch.float64)
    h = gas.h_over_RT(T)[0] * R_GAS * s.T0
    dH = float(h[1] - h[0] - 0.5 * h[2])
    Q = float((th.Q * s.cell.mesh.V).sum())
    ref = r["collector_current"] * (-dH / (2.0 * F_CONST) - r["voltage"])
    assert Q == pytest.approx(ref, rel=2e-3)


def test_fixed_temperature_walls_3d():
    """3 次元では interconnect0・1 の温度を固定値にする（上流 run/HTPEM* の 0.orig/T）。"""
    cell = Electrolyzer.planar(cell_type="HTPEMEC", cells_length=4, cells_channel_width=2, cells_rib=1,
                               cells_interconnect=1, cells_channel_height=2, cells_electrode=1, cells_mpl=1,
                               cells_cl=1, cells_electrolyte=1)
    s = cell.solver(thermal=True)
    s.run(3)
    T = s.thermal.T
    for patch in ("interconnect0", "interconnect1"):
        assert torch.all(T.patch_field(patch).value == 443.15)
    assert s.thermal.relax and not s.thermal.secant


def test_inlet_face_temperature_changes_only_inlet_density():
    """``T_inlet``（HTPEMFC の燃料の既定 353.15 K、D29）は入口の面の密度だけを変える：質量流量 ∝ 1/T。"""
    cell = _cell("HTPEMFC")
    assert cell.properties.fluid_options["fuel"]["T_inlet"] == 353.15
    cold = cell.solver().fluids["fuel"]
    cell.properties.fluid_options["fuel"].pop("T_inlet")
    base = cell.solver().fluids["fuel"]
    ratio = cold.patch_mass_flow(cold.inlet_patch) / base.patch_mass_flow(base.inlet_patch)
    assert ratio == pytest.approx(434.15 / 353.15, rel=1e-12)
    torch.testing.assert_close(cold.rho, base.rho, rtol=0, atol=0)


def test_htpemfc_fuel_inlet_is_80c_in_main_and_fluid_mesh():
    """D29：HTPEMFC の燃料の入口は主メッシュも流体の入口の面も 353.15 K（空気の入口と壁は 434.15 K）。"""
    cell = _cell("HTPEMFC")
    s = cell.solver(thermal=True)
    th = s.thermal
    assert th.inlet_T == {"fuel": 353.15, "air": 434.15}
    assert th.fluid_inlet_T == {"fuel": 353.15, "air": 434.15}
    s.run(2)
    assert torch.all(th.T.patch_field("fuelInlet").value == 353.15)
    assert torch.all(th.T.patch_field("airInlet").value == 434.15)
    fuel = s.fluids["fuel"]
    pin = fuel.mesh.patch(fuel.inlet_patch)
    ni = fuel.mesh.n_internal_faces
    assert torch.all(fuel.T_b[pin.start - ni:pin.start - ni + pin.size] == 353.15)
