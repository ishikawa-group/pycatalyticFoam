"""解法による辞書の上書き。反復の外で記録し、一時的な設定は例外時も戻す。"""

import warnings
from contextlib import contextmanager
from copy import copy

from pyopenfoam.schemes import InterpolationSpec

from . import defaults


def _warn(solver, message):
    # step を繰り返す場合も同じ置き換えはソルバーごとに 1 回だけ伝える。
    if message not in solver._transport_warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=4)
        solver._transport_warnings.add(message)


def _log(solver, item, old, new, restore):
    message = f"override {item}: {old} -> {new} (restore with {restore})"
    _warn(solver, message)
    if solver.verbose:
        print(message)


def _scheme(solver, section, key):
    # 未対応のスキームでも、置き換える項目をログのために解釈する必要はない。
    try:
        return " ".join(map(str, solver.schemes._lookup(section, key)))
    except KeyError:
        return None


def log_balanced(solver, *, steady):
    key = "div(phi,Yi_h)"
    old = _scheme(solver, "divSchemes", key)
    if old != "Gauss balanced":
        restore = 'limiter_strategy="freeze"' if steady else "limiter_strategy=None"
        _log(solver, f"fvSchemes {key}", old, "balanced (van Albada)", restore)


def unbalanced_scheme(solver):
    _warn(solver, "BA is not active: using Gauss limitedLinear01 1 for div(phi,Yi_h) instead of Gauss balanced")
    return InterpolationSpec("limitedLinear01", coeff=1.0)


@contextmanager
def steady_scope(solver, strategy):
    mode = solver.mode
    try:
        with transport_scope(solver, strategy):
            yield
    finally:
        solver.mode = mode


@contextmanager
def transport_scope(solver, strategy):
    """整合拡散の自動設定だけを呼び出し中に切り替える。補間は入力の指定を保つ。"""
    previous = solver.consistent_diffusion
    try:
        if solver._auto_diffusion:
            solver.consistent_diffusion = defaults._ACTIVE.transport(strategy).consistent_diffusion
        yield
    finally:
        solver.consistent_diffusion = previous


@contextmanager
def simple_scope(solver, tolerance, linear_gradients, *, first):
    if first and linear_gradients:
        for key in ("grad(U)", "grad(p)"):
            old = _scheme(solver, "gradSchemes", key)
            if old is not None and old != "Gauss linear":
                _log(solver, f"fvSchemes {key}", old, "Gauss linear", "simple_linear_gradients=False")
    if tolerance is None:
        yield
        return

    # 正規表現キーで Final などと設定を共有していても p と U のみに適用する。
    solution = solver.settings.fv_solution
    solvers = solution["solvers"]
    local = copy(solvers)
    controls = {name: solvers.lookup(name) for name in ("p", "U")}
    caps = {name: float(control.get("tolerance", 1e-6)) for name, control in controls.items()}
    for name, old in caps.items():
        if tolerance < old:
            local[name] = copy(controls[name])
            local[name]["tolerance"] = tolerance
            if first:
                # None は自動なので、両方を元に戻せる上限を示す。
                _log(solver, f"fvSolution solvers.{name}.tolerance", old, tolerance,
                     f"simple_linear_tol={max(caps.values())}")
    solution["solvers"] = local
    try:
        yield
    finally:
        solution["solvers"] = solvers
