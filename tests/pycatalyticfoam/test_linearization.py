"""反応ソースと被覆率の応答を含む微分。"""

import torch

from pycatalyticfoam.steady import (
    _group_state,
    gas_linearization,
    linearized_source,
    relax_coverages,
    wall_linearization,
)

from ._cases import plug_flow


def test_source_matches_a_short_reactor_integration(tmp_path):
    """準定常の被覆率でのソース S = ρ dY/dt が、反応器を短い時間 δ 積分した変化 ρ ΔY/δ と一致する。"""
    s = plug_flow(tmp_path, "src")
    g = s.catalyst_groups()[0]
    st = _group_state(s, g)
    ode = s.settings.ode_heterogeneous
    z, res = relax_coverages(st, 1e-8, ode.rel_tolerance, ode.abs_tolerance)
    assert res < 1e-8
    f, d = linearized_source(st, z)
    delta = 1e-9  # 被覆率は気相の変化に速く応じるので、δ が長いと平均の速度が瞬間の速度からずれる
    out = st.reactor.integrate(delta, st.Y, st.T, st.prm, z, st.mass, st.area, rtol=1e-11, atol=1e-18,
                               volume=g.topology.volume, normalize=False)
    i = s.species.index("H2")
    rate = (out.Y[:, i] - st.Y[:, i]) / delta
    assert torch.allclose(f[:, i], rate, rtol=1e-4, atol=0.0)
    # 被覆率の応答込みの微分 dS/dY を差分で確かめる（Y_H2 を少し変えて被覆率を緩和し直す）。この条件では
    # 表面が H(s) で覆われていて H2 について負の次数なので、対角は正（陰には入れず陽に扱われる）
    eps = 1e-5 * float(st.Y[:, i].abs().max())
    st.Y = st.Y.clone()
    st.Y[:, i] += eps
    st.z = z
    z2, res2 = relax_coverages(st, 1e-8, 1e-10, 1e-16)
    assert res2 < 1e-7  # 右辺の丸め誤差で 1e-8 程度が下限
    f2, _ = linearized_source(st, z2)
    torch.testing.assert_close(d[:, i], (f2[:, i] - f[:, i]) / eps, rtol=1e-3, atol=0.0)


def test_temperature_derivatives_include_the_coverage_response(tmp_path):
    """エネルギー式ありの壁のセル：被覆率の応答込みの微分の温度の列と行を差分で確かめる。気相反応のセルの
    微分（自動微分）も差分と比べる。"""
    s = plug_flow(tmp_path, "dT", homogeneous=True, energy=True)
    g = s.catalyst_groups()[0]
    st = _group_state(s, g)
    z, _ = relax_coverages(st, 1e-9, 1e-10, 1e-16)
    st.z = z
    f, J = wall_linearization(st, z, energy=True)
    ng = s.n_species
    eps = 1e-3  # K
    T_saved = st.T.clone()
    st.T = T_saved + eps
    z2, res2 = relax_coverages(st, 1e-9, 1e-10, 1e-16)
    assert res2 < 1e-7
    f2, _ = wall_linearization(st, z2, energy=True)
    st.T = T_saved
    i = s.species.index("H2")
    torch.testing.assert_close(J[:, i, ng], (f2[:, i] - f[:, i]) / eps, rtol=2e-3, atol=0.0)
    torch.testing.assert_close(J[:, ng, ng], (f2[:, ng] - f[:, ng]) / eps, rtol=2e-3, atol=0.0)
    assert float(f[:, ng].abs().max()) > 0  # 表面反応の発熱が温度の速さに入っている
    cells = s.topology.non_catalytic_cells[:50]
    fg, Jg = gas_linearization(s, cells, energy=True)
    s.T.internal = s.T.internal.index_add(0, cells, torch.full_like(cells, 1.0, dtype=s.T.internal.dtype) * eps)
    fg2, _ = gas_linearization(s, cells, energy=True)
    torch.testing.assert_close(Jg[:, :, ng], (fg2 - fg) / eps, rtol=1e-4, atol=1e-12)
