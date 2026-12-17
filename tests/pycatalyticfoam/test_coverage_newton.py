"""定常被覆率の直接解、相ごとの保存、セルごとの Radau への切り替え。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pycatalyticfoam import steady
from pyopensmoke import Mechanism
from pyopensmoke.reactors import HeterogeneousBatchReactor


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_two_phases_and_partial_fallback(device, monkeypatch):
    # dθ₀/dt = Y₀ − θ₀² は θ₀=0 で微分が 0 になり、Newton の行列が特異になる。
    # 第 2 相は θ₂=0.25 に緩和。1 行目は初期収束、3 行目だけ Radau が必要。
    surface = SimpleNamespace(n_phases=2, site_phase=torch.tensor([0, 0, 1, 1], device=device),
                              n_gas=1, composition=np.ones((5, 1)), bulk_species_names=[])

    def rates(Y, mass, Gamma, T, prm):
        def rhs(t, z):
            a, b = Y[:, 0] - z[:, 0].square(), 0.25 - z[:, 2]
            return torch.stack([a, -a, b, -b], dim=1)

        return rhs

    r = SimpleNamespace(mech=SimpleNamespace(surface=surface), coverage_rhs=rates)
    z = torch.tensor([[0.5, 0.5, 0.25, 0.75], [0.8, 0.2, 0.7, 0.3],
                      [0.0, 1.0, 0.1, 0.9]], dtype=torch.float64, device=device)
    ones = z.new_ones(3)
    st = steady._GroupState(r, torch.arange(3, device=device), z.new_tensor([[0.25], [0.04], [0.36]]),
                            ones, z.new_ones(3, 2), z.clone(), ones, ones, ones)
    original = steady.solve_batch
    inputs = []

    def capture(rhs, y0, *args, **kwargs):
        inputs.append(y0.clone())
        return original(rhs, y0, *args, **kwargs)

    monkeypatch.setattr(steady, "solve_batch", capture)
    stats = {}
    out, res = steady.relax_coverages(st, 1e-7, 1e-7, 1e-12, method="newton", stats=stats, newton_max_change=None)
    assert res < 1e-7
    assert stats["coverage_cells"] == 3 and stats["coverage_initial"] == stats["coverage_radau"] == 1
    assert inputs and all(len(x) == 1 for x in inputs)
    torch.testing.assert_close(inputs[0], z[2:])
    torch.testing.assert_close(st.z, z)
    assert out.min() >= 0
    torch.testing.assert_close(out.reshape(3, 2, 2).sum(2), z.new_ones(3, 2), atol=1e-14, rtol=0)
    torch.testing.assert_close(out[:, 0], z.new_tensor([0.5, 0.2, 0.6]), atol=1e-7, rtol=0)
    torch.testing.assert_close(out[:, 2], z.new_full((3,), 0.25), atol=1e-7, rtol=0)
    # 既定では、Newton 法で大きく動いた 2 行目（θ₀ 0.8 → 0.2）も元の値から Radau で積分し直す
    inputs.clear()
    stats = {}
    out2, _ = steady.relax_coverages(st, 1e-7, 1e-7, 1e-12, method="newton", stats=stats)
    assert stats["coverage_radau"] == 2
    torch.testing.assert_close(inputs[0], z[1:])
    torch.testing.assert_close(out2, out, atol=1e-7, rtol=0)


def test_newton_h2_rh_matches_radau_per_cell(device):
    mech = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(mech.to(device=device, dtype=torch.float64))
    one = torch.ones(4, device=device, dtype=torch.float64)
    Y, z = one.new_zeros(4, r.ng), one.new_zeros(4, r.ns)
    z[:, 0] = 1.0
    Y[:, :3] = Y.new_tensor([[0.002985, 0.011845, 0.0], [0.00297, 0.0117, 0.00016],
                             [0.0022, 0.0059, 0.0065], [0.0015, 0.0, 0.013]])
    Y[:, mech.gas.species_names.index("N2")] = 1.0 - Y.sum(1)
    # 入口の気相で一度緩和した初期値から、O₂ の残るセルと尽きたセルを同時に解く。
    st = steady._GroupState(r, torch.arange(4, device=device), Y[:1].expand_as(Y), one * 1e-11,
                            r.mech.surface.site_density[None].expand(4, -1), z, one * 573.15,
                            one * 101325.0, one * 1e-8)
    args = (1e-6, 1e-7, 1e-12)
    st.z, _ = steady.relax_coverages(st, *args)
    st.Y = Y
    ref, rs = steady.relax_coverages(st, *args)
    assert rs < 1e-6
    carbon = mech.surface.composition[r.ng:, mech.surface.element_names.index("C")] > 0
    mask = torch.as_tensor(carbon, device=device)
    assert not st.z[:, mask].any() and not ref[:, mask].any()
    for reuse in (True, False):
        stats = {}
        out, res = steady.relax_coverages(st, *args, method="newton", stats=stats, reuse_rates=reuse,
                                          newton_max_change=None)
        assert res < 1e-6 and stats["coverage_radau"] == 0
        assert out.min() >= 0
        assert steady.coverage_rate(st, out).abs().max() < 1e-6
        torch.testing.assert_close(out.sum(1), one, atol=1e-14, rtol=0)
        torch.testing.assert_close(out, ref, rtol=0, atol=1e-8)
        carbon = mech.surface.composition[r.ng:, mech.surface.element_names.index("C")] > 0
        assert torch.count_nonzero(out[:, torch.as_tensor(carbon, device=device)]) == 0


def test_steady_element_bounds_include_gas_and_adsorbed_traces(device):
    m = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(m.to(device=device, dtype=torch.float64))
    one = torch.ones(3, dtype=torch.float64, device=device)
    Y, z = one.new_zeros(3, r.ng), one.new_zeros(3, r.ns)
    Y[:, :2] = Y.new_tensor([0.002985, 0.011845])
    Y[:, m.gas.species_names.index("N2")] = 1 - Y.sum(1)
    z[:, 0] = 1.
    ads = m.surface.site_index("CO(s)")
    Y[1, m.gas.species_names.index("CO")] = 1e-30
    z[2, ads] = 1e-30
    st = steady._GroupState(r, torch.arange(3, device=device), Y, one * 1e-11,
                            r.mech.surface.site_density[None].expand(3, -1), z, one * 573.15,
                            one * 101325., one * 1e-8)
    assert steady.coverage._site_upper_bounds(st)[:, ads].tolist() == [0., 1., 1.]
    assert steady.coverage._trace_rows(st, 1e-12).tolist() == [False, True, True]


def test_cells_sent_back_to_radau_keep_the_radau_solution(device):
    """Radau に戻したセルは Radau の解のまま返す。相ごとの合計を 1 に割り直すと、合計のずれが 1e-11 程度でも
    速い吸脱着のせいで max|dθ/dt| が許容値を大きく超え、外側の反復が終わらなくなる。"""
    mech = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(mech.to(device=device, dtype=torch.float64))
    one = torch.ones(4, device=device, dtype=torch.float64)
    Y, z = one.new_zeros(4, r.ng), one.new_zeros(4, r.ns)
    z[:, 0] = 1.0
    Y[:, :3] = Y.new_tensor([[0.002985, 0.011845, 0.0], [0.00297, 0.0117, 0.00016],
                             [0.0022, 0.0059, 0.0065], [0.0015, 0.0, 0.013]])
    Y[:, mech.gas.species_names.index("N2")] = 1.0 - Y.sum(1)
    st = steady._GroupState(r, torch.arange(4, device=device), Y, one * 1e-11,
                            r.mech.surface.site_density[None].expand(4, -1), z, one * 573.15,
                            one * 101325.0, one * 1e-8)
    args = (1e-6, 1e-7, 1e-12)
    ref, rs = steady.relax_coverages(st, *args)
    assert rs < 1e-6
    stats = {}
    # 裸の面からは Newton 法の解が大きく動くので、既定の安全策で全セルが Radau に戻る
    out, res = steady.relax_coverages(st, *args, method="newton", stats=stats)
    assert stats["coverage_radau"] == 4
    assert res < 1e-6
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_newton_falls_back_for_elements_present_only_at_rounding_level():
    """炭素の無い例題 case の、反応物がまだ届かず N2 だけのセル（3 回目の化学の反復の入力、TSUBAME で採取）。
    気相に丸めの CO2（1.6e-25）が残る。値が 0 かどうかで判定すると炭素が「ある」ことになり、Newton 法は
    C(s) を 0.33 まで育てた解に収束した（面が C(s) で埋まると抜けられない）。微量の炭素を消さずに
    時間積分側に戻せば、newton_max_change が無くても Radau と同じ解になる。"""
    mech = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(mech.to(dtype=torch.float64))
    gas, names = mech.gas.species_names, list(mech.surface.site_species_names)
    Y = torch.zeros(1, r.ng, dtype=torch.float64)
    for k, v in {"H2": 8.0e-17, "O2": 7.7e-16, "H2O": 5.7e-19, "CO2": 1.6e-25}.items():
        Y[0, gas.index(k)] = v
    Y[0, gas.index("N2")] = 1.0 - Y.sum()
    z = torch.zeros(1, r.ns, dtype=torch.float64)
    z[0, names.index("Rh(s)")] = 1.0
    one = torch.ones(1, dtype=torch.float64)
    st = steady._GroupState(r, torch.arange(1), Y, one * 4e-10, r.mech.surface.site_density[None], z,
                            one * 573.15, one * 101325.0, one * 2.7e-7)
    args = (1e-6, 1e-7, 1e-12)
    radau, _ = steady.relax_coverages(st, *args)
    out, res = steady.relax_coverages(st, *args, method="newton", newton_max_change=None)
    assert res < 1e-6
    torch.testing.assert_close(out, radau, rtol=0, atol=1e-12)
    carbon = torch.as_tensor(mech.surface.composition[r.ng:, mech.surface.element_names.index("C")] > 0)
    assert out[:, carbon].max() < 1e-15
    old, _ = steady._newton_coverages(st, 1e-6, True, trace=0.0)  # 直す前の判定
    assert old[0, names.index("C(s)")] > 0.1


def _co_o2_state(r, mech, xco, z, device):
    """気相 CO/O2/N2（500 K）を止めた壁の 1 セル。この条件では O(s) 側と CO(s) 側の 2 つの安定な解がある。"""
    gas = mech.gas.species_names
    mw = {"CO": 28.010, "O2": 31.998, "N2": 28.014}
    x = {"CO": xco, "O2": 0.02, "N2": 0.98 - xco}
    mean = sum(x[k] * mw[k] for k in x)
    Y = torch.zeros(1, r.ng, dtype=torch.float64, device=device)
    for k, xk in x.items():
        Y[0, gas.index(k)] = xk * mw[k] / mean
    one = torch.ones(1, dtype=torch.float64, device=device)
    return steady._GroupState(r, torch.arange(1, device=device), Y, one * 1e-11,
                              r.mech.surface.site_density[None], z, one * 500.0, one * 101325.0, one * 1e-8)


def test_change_limit_keeps_newton_off_an_unstable_state():
    """dx/dt = x(1−x)(x−0.5)、θ=(x, 1−x) の 2 種：x=0 と 1 が安定、0.5 が不安定。x=0.45 から Newton 法だけで解くと
    不安定な 0.5 に収束する。既定では 1 回で 0.02 より大きく動いたセルを Radau に戻すので、安定な 0 に行く。"""
    surface = SimpleNamespace(n_phases=1, site_phase=torch.tensor([0, 0]), n_gas=1,
                              composition=np.ones((3, 1)), bulk_species_names=[])

    def rates(Y, mass, Gamma, T, prm):
        def rhs(t, z):
            g = z[:, 0] * (1.0 - z[:, 0]) * (z[:, 0] - 0.5)
            return torch.stack([g, -g], dim=1)

        return rhs

    r = SimpleNamespace(mech=SimpleNamespace(surface=surface), coverage_rhs=rates)
    z = torch.tensor([[0.45, 0.55]], dtype=torch.float64)
    one = z.new_ones(1)
    st = steady._GroupState(r, torch.arange(1), z.new_ones(1, 1), one, z.new_ones(1, 2), z.clone(), one, one, one)
    plain, _ = steady.relax_coverages(st, 1e-9, 1e-8, 1e-14, method="newton", newton_max_change=None)
    assert plain[0, 0].item() == pytest.approx(0.5, abs=1e-8)
    guarded, res = steady.relax_coverages(st, 1e-9, 1e-8, 1e-14, method="newton")
    assert res < 1e-9 and guarded[0, 0].item() < 1e-7


def test_newton_with_the_safeguards_follows_radau_on_a_bistable_surface():
    """CO/O2 の Rh（500 K）は O(s) 側と CO(s) 側に安定な解がある。裸の面から Newton 法だけで解くと、計算機の丸め
    次第で不安定な CO(s) 側の解に収束することがある（Mac で確認）。安全策（大きく動いたセルは Radau）があれば、
    裸の面からでも、気相を少し変えた続きの解き直しでも、時間積分と同じ解になる。"""
    mech = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(mech.to(dtype=torch.float64))
    names = list(mech.surface.site_species_names)
    bare = torch.zeros(1, r.ns, dtype=torch.float64)
    bare[0, names.index("Rh(s)")] = 1.0
    args = (1e-6, 1e-7, 1e-12)
    st = _co_o2_state(r, mech, 0.01, bare, "cpu")
    radau, _ = steady.relax_coverages(st, *args)
    assert radau[0, names.index("O(s)")] > 0.6
    stats = {}
    guarded, res = steady.relax_coverages(st, *args, method="newton", stats=stats)
    assert res < 1e-6 and stats["coverage_radau"] == 1
    torch.testing.assert_close(guarded, radau, rtol=0, atol=1e-6)
    # Radau で緩和した値から、気相を少し変えて Newton 法で解き直す（solve_steady の 2 回目以降の反復）
    ref, _ = steady.relax_coverages(_co_o2_state(r, mech, 0.0101, radau, "cpu"), *args)
    out, _ = steady.relax_coverages(_co_o2_state(r, mech, 0.0101, radau, "cpu"), *args, method="newton")
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_radau_graph_replays_three_distinct_stages_without_output_aliasing():
    t = torch.arange(5, device="cuda", dtype=torch.float64)
    z = torch.stack([t, 2 * t], dim=1)

    def rhs(clock, value):
        return value.square() - clock[:, None]

    stages = steady.coverage._capture_radau_stages(rhs, t, z)
    times = torch.cat((t, t - 1, t + 2))
    states = torch.cat((z, z + 1, z - 2))
    first = stages(times, states)
    second = stages(-times, states + 3)
    torch.testing.assert_close(first, rhs(times, states), atol=0, rtol=0)
    torch.testing.assert_close(second, rhs(-times, states + 3), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_radau_graph_preserves_guarded_fallback():
    mech = Mechanism.from_opensmoke(Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics")
    r = HeterogeneousBatchReactor(mech.to(device="cuda", dtype=torch.float64))
    z = torch.zeros(1, r.ns, device="cuda", dtype=torch.float64)
    z[0, list(mech.surface.site_species_names).index("Rh(s)")] = 1.0
    st = _co_o2_state(r, mech, 0.01, z, "cuda")
    args = (1e-6, 1e-7, 1e-12)
    reference, _ = steady.relax_coverages(st, *args, method="newton")
    st.radau_graph = True
    stats = {}
    out, res = steady.relax_coverages(st, *args, method="newton", stats=stats)
    assert stats["coverage_radau"] == 1 and res < 1e-6
    torch.testing.assert_close(out, reference, rtol=0, atol=0)


def test_radau_graph_masks_are_local_to_the_pt_interval(device):
    path = Path(__file__).resolve().parents[1] / "pyopensmoke/data/mechanisms/gri30_pt/kinetics"
    mech = Mechanism.from_opensmoke(path).to(device=device, dtype=torch.float64)
    r = HeterogeneousBatchReactor(mech)
    z = torch.full((1, r.ns), 1 / r.ns, device=device, dtype=torch.float64)
    st = _co_o2_state(r, mech, 0.01, z, device)
    prepared = steady.coverage._prepare_graph_state(st)
    assert prepared is not st and not hasattr(mech.surface, "_fixed_rate_masks")
    rhs = steady._coverage_rhs(prepared, True)
    ref = steady._coverage_rhs(st, True)
    t = torch.zeros_like(st.T)
    torch.testing.assert_close(rhs(t, z), ref(t, z), rtol=0, atol=0)
    if device == "cuda":
        stages = steady.coverage._capture_radau_stages(rhs, t, z)
        states = (z, z * 0.9, z * 1.1)
        result = stages(t.repeat(3), torch.cat(states))
        torch.testing.assert_close(result, torch.cat([ref(t, x) for x in states]), rtol=0, atol=0)


def test_radau_graph_passes_through_on_cpu(monkeypatch):
    z = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    one = z.new_ones(1)
    st = steady._GroupState(None, torch.arange(1), z, one, one, z, one, one, one, True)
    monkeypatch.setattr(steady, "_coverage_rhs", lambda *_: lambda t, x: x)
    monkeypatch.setattr(steady.coverage, "_capture_radau_stages", lambda *_: pytest.fail("CUDA on CPU"))

    def solve(rhs, state, *args, **kwargs):
        assert kwargs["rhs_tiled"] is None
        return torch.zeros_like(state)

    monkeypatch.setattr(steady, "solve_batch", solve)
    result, res = steady.relax_coverages(st, 1e-6, 1e-7, 1e-12)
    assert res == 0 and not result.any()
