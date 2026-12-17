"""バッチ反応器を、上流 catalyticFoam の BatchReactor* + OpenSMOKE++ Gear 法の解と比べる。

参照解 `data/reactor_reference.json` は `reference_cpp/make_reactor_reference.py` が
`solver/ode/BatchReactor*.C` をそのままコンパイルしたドライバで作った（初期値・上下限は DI 経路と同じ）。
上流と同じ許容誤差（rtol 1e-7, atol 1e-12）のケースは両ソルバの打ち切り誤差の差（〜1e-6）まで、
厳しい許容誤差（rtol 1e-10）のケースは 1e-6 未満の相対差で一致することを確かめる。
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from pyopensmoke import Mechanism
from pyopensmoke.ode import batched_jacobian
from pyopensmoke.reactors import HeterogeneousBatchReactor, HomogeneousBatchReactor, normalize_fractions

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = json.loads((Path(__file__).parent / "data" / "reactor_reference.json").read_text())
_MECHS = {}


def mechanism(folder):
    if folder not in _MECHS:
        _MECHS[folder] = Mechanism.from_opensmoke(ROOT / folder)
    return _MECHS[folder]


def run_case(ref, times, **options):
    """参照ケースの全時刻を、終端時刻だけが違うバッチとして 1 回で積分する。"""
    mech = mechanism(ref["folder"])
    B = len(times)
    Y0 = torch.tensor([ref["Y"]] * B, dtype=torch.float64)
    dt = torch.tensor(times, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if ref["kind"] == "het":
            reactor = HeterogeneousBatchReactor(mech, ref["constant_pressure"], ref["energy"],
                                                ref["homogeneous_reactions"], ref["reaction_heat"], ref["alfa"])
            z0 = torch.tensor([ref["z"]] * B, dtype=torch.float64)
            return reactor.integrate(dt, Y0, ref["T"], ref["P"], z0, ref["mass"], ref["area"], volume=ref["volume"],
                                     rtol=ref["rtol"], atol=ref["atol"], normalize=False, **options)
        reactor = HomogeneousBatchReactor(mech, ref["constant_pressure"], ref["energy"])
        return reactor.integrate(dt, Y0, ref["T"], p=ref["P"], rho=ref["rho"], rtol=ref["rtol"], atol=ref["atol"],
                                 normalize=False, **options)


@pytest.mark.parametrize("method", ["radau", "bdf"])
@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_reactor_matches_opensmoke_gear(name, method):
    ref = REFERENCE[name]
    out = run_case(ref, ref["times"], method=method)
    expected = np.array(ref["y"])
    actual = out.y.numpy()
    significant = np.abs(expected) > 1e-6
    rel = np.abs(actual - expected)[significant] / np.abs(expected)[significant]
    tol = 2e-5 if ref["rtol"] >= 1e-8 else 1e-6
    assert rel.max() < tol, (name, rel.max())
    # 微量成分（|y| ≤ 1e-6）は絶対差で比べる
    assert np.abs(actual - expected)[~significant].max(initial=0.0) < 1e-9


@pytest.mark.parametrize("method,t_end", [("Radau", 1e-5), ("BDF", 1e-4)])
def test_heterogeneous_reactor_matches_scipy(method, t_end):
    """同じ右辺を scipy の Radau / BDF（rtol 1e-10）で解いた結果と一致する（ODE ソルバ単体の確認）。"""
    ref = REFERENCE["case_tight"]
    mech = mechanism(ref["folder"])
    reactor = HeterogeneousBatchReactor(mech, alfa_catalyst=ref["alfa"])
    Y0 = torch.tensor([ref["Y"]], dtype=torch.float64)
    z0 = torch.tensor([ref["z"]], dtype=torch.float64)
    out = reactor.integrate(t_end, Y0, ref["T"], ref["P"], z0, ref["mass"], ref["area"], rtol=1e-10, atol=1e-16,
                            normalize=False)
    p = torch.tensor([ref["P"]], dtype=torch.float64)
    area = torch.tensor([ref["area"]], dtype=torch.float64)

    def f(t, y):
        return reactor.rhs(torch.tensor([t]), torch.tensor(y)[None], p, area)[0].numpy()

    def jac(t, y):
        return batched_jacobian(lambda tt, yy: reactor.rhs(tt, yy, p, area), torch.tensor([t]),
                                torch.tensor(y)[None])[0].numpy()

    y0 = reactor.pack(Y0, torch.tensor([ref["mass"]], dtype=torch.float64), mech.surface.site_density[None], z0,
                      torch.tensor([ref["T"]], dtype=torch.float64))[0].numpy()
    sol = solve_ivp(f, (0.0, t_end), y0,
                    method=method, jac=jac, rtol=1e-10, atol=1e-16)
    expected = sol.y[:, -1]
    significant = np.abs(expected) > 1e-6
    rel = np.abs(out.y[0].numpy() - expected)[significant] / np.abs(expected)[significant]
    assert rel.max() < 1e-7


def test_jacobian_by_forward_mode_matches_finite_differences():
    ref = REFERENCE["homohet_energy"]
    mech = mechanism(ref["folder"])
    reactor = HeterogeneousBatchReactor(mech, energy=True, homogeneous_reactions=True, alfa_catalyst=10.0)
    out = run_case(ref, [1e-5])
    y = out.y
    t = torch.zeros(1, dtype=torch.float64)
    p = torch.tensor([ref["P"]], dtype=torch.float64)
    area = torch.tensor([ref["area"]], dtype=torch.float64)

    def f(tt, yy):
        return reactor.rhs(tt, yy, p, area)

    J_ad = batched_jacobian(f, t, y, "vmap")
    J_fd = batched_jacobian(f, t, y, "fd")
    assert torch.isfinite(J_ad).all()
    scale = J_ad.abs().amax(dim=2, keepdim=True) + 1e-300
    assert float(((J_ad - J_fd).abs() / scale).max()) < 1e-5


def test_normalization_matches_upstream():
    Y = torch.tensor([[0.5, 0.5 + 1e-7]], dtype=torch.float64)
    with pytest.warns(RuntimeWarning):
        Yn = normalize_fractions(Y, 1e-8, "質量分率")
    assert abs(float(Yn.sum()) - 1.0) < 1e-15
    z = torch.tensor([[0.2, 0.8 + 1e-7]], dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zn = normalize_fractions(z, 1e-6, "サイト分率")  # 許容内なので警告しない
    assert abs(float(zn.sum()) - 1.0) < 1e-15


def test_cells_are_independent_in_a_batch():
    """異なる温度のセルをまとめて積分しても、1 セルずつ積分した結果と同じ。"""
    ref = REFERENCE["case_upstream"]
    mech = mechanism(ref["folder"])
    reactor = HeterogeneousBatchReactor(mech, alfa_catalyst=10.0)
    T = torch.tensor([560.0, 600.0, 640.0], dtype=torch.float64)
    Y0 = torch.tensor([ref["Y"]] * 3, dtype=torch.float64)
    z0 = torch.tensor([ref["z"]] * 3, dtype=torch.float64)
    batch = reactor.integrate(1e-5, Y0, T, ref["P"], z0, ref["mass"], ref["area"])
    for i in range(3):
        single = reactor.integrate(1e-5, Y0[i:i + 1], T[i:i + 1], ref["P"], z0[i:i + 1], ref["mass"], ref["area"])
        assert torch.allclose(batch.y[i], single.y[0], rtol=1e-12, atol=1e-20)


def test_python_inputs_keep_double_precision():
    """Python のリスト・数値で渡しても float32 を経由せず、テンソルで渡したときと同じになる。"""
    ref = REFERENCE["case_upstream"]
    mech = mechanism(ref["folder"])
    reactor = HeterogeneousBatchReactor(mech, alfa_catalyst=10.0)
    a = reactor.integrate(1e-6, [ref["Y"]], ref["T"], ref["P"], [ref["z"]], ref["mass"], ref["area"])
    b = reactor.integrate(torch.tensor(1e-6, dtype=torch.float64), torch.tensor([ref["Y"]], dtype=torch.float64),
                          torch.tensor([ref["T"]], dtype=torch.float64), torch.tensor([ref["P"]], dtype=torch.float64),
                          torch.tensor([ref["z"]], dtype=torch.float64), torch.tensor([ref["mass"]], dtype=torch.float64),
                          torch.tensor([ref["area"]], dtype=torch.float64))
    assert a.y.dtype == torch.float64
    assert torch.equal(a.y, b.y)


@pytest.mark.slow
def test_compiled_reactor_matches_eager():
    """右辺・ヤコビアン・反復本体を torch.compile しても（GPU の既定）、eager と丸め誤差の範囲で同じ解。"""
    ref = REFERENCE["case_upstream"]
    mech = mechanism(ref["folder"])
    T = torch.tensor([560.0, 600.0, 640.0], dtype=torch.float64)
    Y0 = torch.tensor([ref["Y"]] * 3, dtype=torch.float64)
    z0 = torch.tensor([ref["z"]] * 3, dtype=torch.float64)
    out = {}
    for comp in (False, True):
        reactor = HeterogeneousBatchReactor(mech, alfa_catalyst=10.0, compile=comp)
        out[comp] = reactor.integrate(1e-4, Y0, T, ref["P"], z0, ref["mass"], ref["area"], normalize=False)
    assert out[True].stats.n_iterations == out[False].stats.n_iterations
    assert torch.allclose(out[True].y, out[False].y, rtol=1e-9, atol=1e-18)
