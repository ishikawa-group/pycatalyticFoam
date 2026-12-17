"""(b) 硬い反応系（Robertson）を scipy solve_ivp で直接積分し、ISAT 化学アダプタを通す試験。"""
import itertools

import numpy as np
import pytest
import torch

from pyisat import ISAT, IsatChemistry, IsatPhaseOptions, mapping_gradient, numerical_jacobian

solve_ivp = pytest.importorskip("scipy.integrate").solve_ivp

TOL = 1e-4
DT = 0.2


def _f(y, k):
    y1, y2, y3 = y
    return np.array([-0.04 * k * y1 + 1e4 * y2 * y3,
                     0.04 * k * y1 - 1e4 * y2 * y3 - 3e7 * y2 ** 2,
                     3e7 * y2 ** 2])


def _jac(y, k):
    _y1, y2, y3 = y
    return np.array([[-0.04 * k, 1e4 * y3, 1e4 * y2],
                     [0.04 * k, -1e4 * y3 - 6e7 * y2, -1e4 * y2],
                     [0.0, 6e7 * y2, 0.0]])


def direct(dt, y0, params):
    """1 行ずつ Radau で積分（バッチに依らない → replay と sequential が一致するはず）。"""
    k = params["k"].cpu().numpy()
    out = np.empty(tuple(y0.shape))
    for i, y in enumerate(y0.cpu().numpy()):
        kk = float(k[i])
        sol = solve_ivp(lambda t, yy, kk=kk: _f(yy, kk), (0.0, dt), y, method="Radau", rtol=1e-10, atol=1e-14,
                        jac=lambda t, yy, kk=kk: _jac(yy, kk))
        out[i] = sol.y[:, -1]
    return torch.from_numpy(out).to(y0)


def rhs(y, params):
    k = params["k"]
    y1, y2, y3 = y.unbind(1)
    return torch.stack([-0.04 * k * y1 + 1e4 * y2 * y3,
                        0.04 * k * y1 - 1e4 * y2 * y3 - 3e7 * y2 ** 2,
                        3e7 * y2 ** 2], dim=1)


def _initial(B):
    s = torch.linspace(0, 1, B, dtype=torch.float64)
    y3 = 0.2 * s
    y2 = 2e-5 * (1 - s)
    y1 = 1 - y2 - y3
    return torch.stack([y1, y2, y3], dim=1), {"k": torch.ones(B, dtype=torch.float64)}


def _transport(y):
    return 0.85 * y + 0.15 * torch.roll(y, 1, dims=0)


def _chem(mode, **kw):
    counter = itertools.count()
    opts = IsatPhaseOptions(ISAT=True, tolerance=TOL, maxSizeBT=100000, qrFactorization="NoPivoting",
                            luFactorization="Full", scalingFactors={"T": 1.0, "others": 1.0},
                            scalingErrors={"T": 1.0, "others": 1.0})
    return IsatChemistry.from_options(opts, np.ones(3), np.ones(3), direct, rhs, mode=mode,
                                      clock=lambda: float(next(counter)), **kw)


def test_stiff_kinetics_retrieval_error_and_counters():
    B, steps = 60, 6
    chem = _chem("replay")
    y, params = _initial(B)
    max_err_retrieved = 0.0
    retrieved = []
    for _ in range(steps):
        y_isat = chem.integrate_batch(DT, y, params)
        y_ref = direct(DT, y, params)
        st = chem.last_stats
        assert st.retrieved + st.grown + st.added == B
        retrieved.append(st.retrieved)
        err = (y_isat - y_ref).norm(dim=1)
        # DI したセルは DI の解そのもの
        assert err.max() < 1e-3
        max_err_retrieved = max(max_err_retrieved, float(err.max()))
        y = _transport(y_isat)
    isat = chem.isat.stats
    assert isat.nAdd == chem.totals.added and isat.nGrow == chem.totals.grown and isat.nUse == chem.totals.retrieved
    assert retrieved[-1] > 0.5 * B  # 表が育つと大半が検索で済む
    assert max_err_retrieved < 3 * TOL
    assert chem.totals.direct >= chem.totals.grown + chem.totals.added


def test_replay_matches_sequential():
    """DI をバッチ化しても、上流どおり 1 セルずつ処理した結果・統計と一致する。"""
    B, steps = 40, 4
    seq, rep = _chem("sequential"), _chem("replay")
    y_s, params = _initial(B)
    y_r = y_s.clone()
    for _ in range(steps):
        out_s = seq.integrate_batch(DT, y_s, params)
        out_r = rep.integrate_batch(DT, y_r, params)
        assert torch.equal(out_s, out_r)
        assert (seq.last_stats.retrieved, seq.last_stats.grown, seq.last_stats.added) == \
               (rep.last_stats.retrieved, rep.last_stats.grown, rep.last_stats.added)
        y_s, y_r = _transport(out_s), _transport(out_r)
    assert seq.isat.size == rep.isat.size
    assert [leaf.index for leaf in seq.isat.tree.leaves()] == [leaf.index for leaf in rep.isat.tree.leaves()]
    assert rep.totals.direct >= seq.totals.direct  # replay は予想外れの分だけ余分に DI する
    assert seq.totals.direct_wasted == 0 and seq.totals.direct_fallback == 0


def test_speculative_gradients_and_chunks_give_same_result():
    B = 30
    y, params = _initial(B)
    ref = _chem("sequential")
    a = _chem("replay", speculative_gradients=True)
    b = _chem("replay", chunk_size=7)
    for _ in range(3):
        o = ref.integrate_batch(DT, y, params)
        torch.testing.assert_close(a.integrate_batch(DT, y, params), o, rtol=0, atol=1e-15)
        torch.testing.assert_close(b.integrate_batch(DT, y, params), o, rtol=0, atol=0)
        y = _transport(o)


def test_flow_map_fallback_without_rhs():
    """rhs を渡さないときは DI の差分で勾配を作る（上流にない代替）。誤差の上限は同程度。"""
    counter = itertools.count()
    isat = ISAT(np.ones(3), TOL, 3, clock=lambda: float(next(counter)))
    isat.set_qr_type(2)
    chem = IsatChemistry(isat, np.ones(3), direct, None)
    B = 30
    y, params = _initial(B)
    for _ in range(4):
        out = chem.integrate_batch(DT, y, params)
        ref = direct(DT, y, params)
        assert float((out - ref).norm(dim=1).max()) < 3 * TOL
        y = _transport(out)
    assert chem.totals.retrieved > 0


def test_numerical_jacobian_matches_analytic():
    y, params = _initial(5)
    cell = torch.arange(5)
    J = numerical_jacobian(lambda rows, c: rhs(rows, {"k": params["k"][c]}), y, cell)
    for i in range(5):
        Ja = _jac(y[i].numpy(), 1.0)
        np.testing.assert_allclose(J[i].numpy(), Ja, rtol=1e-4, atol=1e-6 * np.abs(Ja).max())


def test_mapping_gradient_conventions():
    """upstream：上流の引数取り違えを再現（Δt<1 なら nsub=0・dt=numberSubSteps、J は行だけ sF 倍）。"""
    y, params = _initial(3)
    sF = torch.tensor([1.0, 1e3, 2.0], dtype=torch.float64)
    phi0 = y * sF
    yF = direct(DT, y, params)
    phiF = yF * sF
    cell = torch.arange(3)

    def f(rows, c):
        return rhs(rows, {"k": params["k"][c]})

    A_up = mapping_gradient(f, phi0, phiF, sF, DT, 1, cell, "upstream")
    A_co = mapping_gradient(f, phi0, phiF, sF, DT, 1, cell, "consistent")
    S = np.diag(sF.numpy())
    for i in range(3):
        J0 = numerical_jacobian(f, y[i:i + 1], cell[i:i + 1])[0].numpy()
        JF = numerical_jacobian(f, yF[i:i + 1], cell[i:i + 1])[0].numpy()
        expect_up = np.linalg.inv(np.eye(3) - S @ J0 * 1.0)
        expect_co = np.linalg.inv(np.eye(3) - S @ JF @ np.linalg.inv(S) * DT)
        np.testing.assert_allclose(A_up[i].numpy(), expect_up, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(A_co[i].numpy(), expect_co, rtol=1e-9, atol=1e-12)
    # Δt >= 1 では upstream も部分段に入る（nsub = int(Δt)）
    A_up2 = mapping_gradient(f, phi0, phiF, sF, 2.5, 3, cell, "upstream")
    assert torch.isfinite(A_up2).all()


def test_upstream_convention_runs_through_adapter():
    chem = _chem("replay", mapping_convention="upstream")
    y, params = _initial(30)
    for _ in range(3):
        out = chem.integrate_batch(DT, y, params)
        y = _transport(out)
    st = chem.totals
    assert st.retrieved + st.grown + st.added == 90


def test_non_unit_scaling():
    """sF != 1（φ = y·sF）でも、スケール空間の検索誤差が tol 程度に収まる（consistent 規約）。"""
    sF = np.array([1.0, 1e3, 2.0])
    counter = itertools.count()
    opts = IsatPhaseOptions(ISAT=True, tolerance=TOL, qrFactorization="NoPivoting",
                            scalingFactors={"T": 1.0, "others": 1.0}, scalingErrors={"T": 1.0, "others": 1.0})
    chem = IsatChemistry.from_options(opts, sF, np.ones(3), direct, rhs, clock=lambda: float(next(counter)))
    y, params = _initial(60)
    worst = 0.0
    for _ in range(6):
        out = chem.integrate_batch(DT, y, params)
        ref = direct(DT, y, params)
        worst = max(worst, float(((out - ref) * torch.as_tensor(sF)).norm(dim=1).max()))
        y = _transport(out)
    assert worst < 3 * TOL
    assert chem.last_stats.retrieved > 0.5 * 60
