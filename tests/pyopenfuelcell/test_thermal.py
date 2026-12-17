"""熱の連成（主メッシュの温度の式、反応熱・Joule 熱）の試験（2 次元の小さいセル）。"""

import dataclasses

import pytest
import torch

from pyopenfuelcell import FuelCell, sofc_properties
from pyopenfuelcell.electrochemistry import F_CONST, R_GAS
from pyopenfuelcell.gas import GasMixture
from pyopenfuelcell.thermal import reconstruct


def _identity_terms(reaction_entropy):
    """流れを止めて電気化学だけを収束させ、総発熱と I (−ΔH/(2F) − V) を返す。"""
    s = FuelCell.planar(dimension=2, cells_length=10).solver(
        current_density=5000.0, solve_flow=False, thermal=True,
        thermal_options={"reaction_entropy": reaction_entropy})
    th = s.thermal
    s.thermal = None  # 温度を初期値に止める（ΔH を 1 つの温度で評価するため）
    for _ in range(60):
        s.coupling_step()
    th.map_to_cell()
    r = s.report()
    gas = GasMixture.from_names(["H2", "H2O", "O2"])
    h = gas.h_over_RT(torch.tensor([s.T0], dtype=torch.float64))[0] * R_GAS * s.T0
    dH = float(h[1] - h[0] - 0.5 * h[2])
    Q = float((th.Q * s.cell.mesh.V).sum())
    return s, Q, r["collector_current"] * (-dH / (2.0 * F_CONST) - r["voltage"])


def test_total_heat_equals_enthalpy_minus_work():
    """部分モルエントロピー（既定）：両極の反応熱 + Joule 熱 = I (−ΔH/(2F) − V)（エネルギーの保存）。

    残りの差は Joule 熱の評価（面の電流からの再構成）と離散の散逸 Σ flux Δφ の差。"""
    _, Q, ref = _identity_terms("partial")
    assert Q == pytest.approx(ref, rel=2e-3)


def test_upstream_entropy_overestimates_heat():
    """上流の式（純物質のエントロピー）は Nernst の活量の項の分だけ発熱が過大（水素が多い燃料で正）。"""
    s, Q, ref = _identity_terms("upstream")
    _, Q_partial, _ = _identity_terms("partial")
    excess = 0.0
    for name, rx in s.reactions.items():
        cells, _, _ = s._links[name]
        fl = s.fluids[rx.fluid]
        X = torch.clamp(fl.gas.mole_fractions(fl.Y[cells]), min=rx.x_min)
        lnx = sum(nu * torch.log(X[:, fl.gas.index(sp)]) for sp, nu in rx.stoich.items())
        T = fl.T[cells]
        excess += float((-rx.j * R_GAS * T * lnx / (abs(rx.n_e) * F_CONST) * fl.mesh.V[cells]).sum())
    assert excess > 0.1 * ref
    assert Q - Q_partial == pytest.approx(excess, rel=1e-10)


def test_overpotential_and_joule_heat_equal_irreversible_loss():
    """過電圧の熱 Σ j sign(n) η V + 離散の Joule 熱 Σ flux Δφ = I (E_rev − V)。"""
    s, _, _ = _identity_terms("partial")
    loss = 0.0
    for name, rx in s.reactions.items():
        cells, _, _ = s._links[name]
        sign = 1.0 if rx.n_e > 0 else -1.0
        loss += float((rx.j * sign * rx.eta * s.fluids[rx.fluid].mesh.V[cells]).sum())
    for er in s.electric.values():
        m = er.mesh
        ni = m.n_internal_faces
        loss += float((er.last_flux[:ni] * (er.phi.internal[m.own_int] - er.phi.internal[m.neighbour])).sum())
    r = s.report()
    E = float(s.reactions["cathode"].E.mean() - s.reactions["anode"].E.mean())
    assert loss == pytest.approx(r["collector_current"] * (E - r["voltage"]), rel=2e-3)


@pytest.mark.parametrize("dimension", [2, 3])
def test_reconstruct_uniform_vector(dimension):
    """一様なベクトルの面の流束から、セルのベクトルを厳密に戻す（2 次元は empty の向きを 0 にする）。"""
    m = FuelCell.planar(dimension=dimension, cells_length=6).regions["phiI"].mesh
    u = torch.tensor([1.5, 0.0 if dimension == 2 else -0.3, 0.7], dtype=torch.float64)
    assert torch.allclose(reconstruct(m, m.Sf @ u), u.expand(m.n_cells, 3), atol=1e-12)


def test_zero_source_keeps_uniform_temperature():
    """発熱 0、入口の温度 = 初期温度なら、流れ（触媒層の質量の湧き出しを含む）があっても温度は一様のまま。

    面の向き（部分メッシュの反転面）と ∇·(ρc_pφ T) − (∇·ρc_pφ) T の組の整合を確かめる。"""
    props = sofc_properties()
    props = dataclasses.replace(props, thermal=dict(props.thermal, inlet_temperature={"fuel": 973.15, "air": 973.15}))
    s = FuelCell.planar(dimension=2, cells_length=10, properties=props).solver(voltage=0.7, thermal=True)
    th = s.thermal
    orig = th.map_to_cell

    def no_heat():
        orig()
        th.Q.zero_()
        th.dQdT.zero_()

    th.map_to_cell = no_heat
    s.run(20)
    assert float(th.rhoCpPhi.abs().max()) > 0.0
    assert float((th.T.internal - 973.15).abs().max()) < 1e-8


@pytest.fixture(scope="module")
def heated():
    s = FuelCell.planar(dimension=2, cells_length=10).solver(current_density=8000.0, thermal=True)
    s.run(60)
    return s


def test_thermal_run_maps_temperature(heated):
    """温度が流体の領域へ写され（セル・入口の面）、発熱で上がり、入口の冷たいガスで下がる。"""
    s = heated
    th = s.thermal
    T = th.T.internal
    assert float(T.max()) > s.T0 + 1.0
    assert float(T.min()) < s.T0 - 1.0
    for name, fl in s.fluids.items():
        assert torch.equal(fl.T, T[fl.region.sub.cell_map])
        m = fl.mesh
        pin = m.patch(fl.inlet_patch)
        ni = m.n_internal_faces
        assert torch.all(fl.T_b[pin.start - ni: pin.start - ni + pin.size] == th.inlet_T[name])
    r = s.history[-1]
    assert r["T_max"] == pytest.approx(float(T.max()))
    assert abs(r["T_residual"]) < 1.0


def test_write_vtk_has_temperature(heated, tmp_path):
    heated.write_vtk(tmp_path)
    text = (tmp_path / "main.vtu").read_text()
    for name in ("\"T\"", "\"Qdot\"", "\"k\"", "\"zone\""):
        assert name in text


def test_soec_thermal_converges_endothermic():
    """SOEC（thermalSecant）：熱中立電圧より低い電圧では吸熱で入口より冷え、反復が定常に収束する。

    secant の係数は収束すれば解を変えない（secant を切った解と一致する）。"""
    from pyopenfuelcell import Electrolyzer

    out = {}
    for secant in (True, False):
        s = Electrolyzer.planar(dimension=2, cells_length=10).solver(
            current_density=-8000.0, thermal=True, thermal_options={"secant": secant})
        s.run(150)
        out[secant] = s
    s = out[True]
    assert s.thermal.secant
    assert float(s.thermal._c_sec.min()) >= 0.0
    T = s.thermal.T.internal
    assert s.report()["voltage"] < 1.25 and float(T.mean()) < s.T0 - 10.0
    last = s.history[-10:]
    assert max(r["T_mean"] for r in last) - min(r["T_mean"] for r in last) < 1e-6
    assert float((out[False].thermal.T.internal - T).abs().max()) < 1e-4


def test_steady_energy_balance(heated):
    """収束後：流れが持ち出す熱 Σ_b ρc_pφ T_b − Σ_c T_c (∇·ρc_pφ)_c = 総発熱（入口からは熱伝導させない。上流の k の入口）。"""
    s = heated
    th = s.thermal
    th.map_to_cell()
    m = s.cell.mesh
    phi, T = th.rhoCpPhi, th.T.internal
    ni = m.n_internal_faces
    div = torch.zeros_like(T).index_add(0, m.owner[:ni], phi[:ni]).index_add(0, m.neighbour, -phi[:ni])
    inlets = {fl.inlet_patch: th.inlet_T[name] for name, fl in s.fluids.items()}
    out = 0.0
    for p in m.patches:
        if p.is_empty or p.size == 0:
            continue
        cells = m.owner[p.start:p.start + p.size]
        div.index_add_(0, cells, phi[p.start:p.start + p.size])
        Tb = torch.full_like(T[cells], inlets[p.name]) if p.name in inlets else T[cells]
        out += float((phi[p.start:p.start + p.size] * Tb).sum())
    Q = float((th.Q * m.V).sum())
    assert out - float((div * T).sum()) == pytest.approx(Q, rel=2e-3)


def test_steady_stop_watches_temperature(monkeypatch):
    """定常の判定に温度も入る：電圧などが一定でも、主メッシュの温度が動いているあいだは止めない。"""
    s = FuelCell.planar(dimension=2, cells_length=6).solver(voltage=0.7, solve_flow=False)

    def fake_step():
        k = len(s.history)
        rec = {"voltage": 0.7, "current_density": 1.0, "Y_H2_out": 0.1,
               "T_min": 900.0, "T_mean": 950.0 + (k if k < 30 else 0.0), "T_max": 990.0}
        s.history.append(rec)
        return rec

    monkeypatch.setattr(s, "coupling_step", fake_step)
    s.run(100, steady_tol=1e-9, steady_window=5)
    assert len(s.history) == 35
