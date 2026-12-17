"""高速化した定常反復、非定常 BA、従来の数値履歴に対する収束記録。"""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from pycatalyticfoam import Convergence
from pycatalyticfoam.transient import StepLog
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.solvers import LduAddressing, solve_ldu_batched

from .test_diffusion_flux import channel
from .test_transient_balanced import pulse


def test_zero_species_before_failed_row_and_recovery():
    s = channel(8, batched=True)
    feed = {"B": 0.3, "I": 0.7}
    s.set_inlet(velocity=0., temperature=300., mass_fractions=feed)
    s.set_initial_conditions(temperature=300., mass_fractions=feed)
    s.initialize()
    s.Y[1].internal[2] += 0.1
    s.Y[2].internal[2] -= 0.1
    s._store_old_time()
    s._skip_zero_species = True
    s._species_source = (torch.zeros_like(s._Y_matrix()), torch.zeros_like(s._Y_matrix()))
    assert s._zero_steady_species() == {0}
    report = Convergence("steady")
    stage = report.start("chemistry")
    for cap in (1, 1000):
        s.settings.fv_solution["solvers"]["YiFinal"]["maxIter"] = cap
        log = StepLog(0., s.dt, 0.)
        s.solve_species(True, log)
        stage.observe(log)
    stage.stop("tolerance", True)
    assert report.converged_with_warnings
    assert stage.linear_failure.field == "B"
    assert list(stage.linear_misses) == ["B"]
    assert stage.linear_misses["B"].count == 1
    assert stage.linear_misses["B"].final_passed


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_polling_distinguishes_frozen_rows_cap_and_breakdown(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    addr = LduAddressing(torch.tensor([0], device=device), torch.tensor([1], device=device), 2)
    # ゼロ行、1回で解ける行、2回必要な行、内積がアンダーフローする行。
    b = torch.tensor([[0., 0.], [1., 1.], [1., 0.], [1e-170, 0.]], device=device, dtype=torch.float64)
    off = b.new_full((4, 1), -0.5)
    args = addr, torch.ones_like(b), off, off, b, torch.zeros_like(b)
    names = ["zero", "fast", "slow", "tiny"]
    for cap in (1, 9):
        controls = {"maxIter": cap, "tolerance": 1e-165, "batchedSystems": "active",
                    "_initial_systems": (5, [0, 1, 3, 4])}
        _, ref = solve_ldu_batched(*args, controls, names)
        _, polled = solve_ldu_batched(*args, {**controls, "_poll_eight": True}, names)
        assert polled == ref
        zero, fast, slow, tiny = polled
        assert zero.converged and zero.n_iterations == 0
        assert fast.converged and fast.n_iterations == 1 and fast.final_residual == 0.
        assert not tiny.converged and tiny.breakdown and tiny.n_iterations == 1
        assert slow.n_iterations == min(2, cap) and slow.converged == (cap > 1)
        assert (slow.final_residual == 0.) == slow.converged
        assert not slow.breakdown


@pytest.mark.parametrize("method", ["step", "run"])
@pytest.mark.parametrize("missing", [False, True])
def test_ba_earlier_outer_failure_survives_final_success(monkeypatch, method, missing):
    s = pulse(12, .1)
    s.settings.pimple.n_outer_correctors = 2
    solve = FvMatrix.solve
    calls = 0

    def first_failure(matrix, *args, **kwargs):
        nonlocal calls
        perfs = solve(matrix, *args, **kwargs)
        if matrix.psi is s.Y[0]:
            calls += 1
            if calls == 1:
                if missing:
                    return [SimpleNamespace(initial_residual=perfs[0].initial_residual)]
                return [replace(perfs[0], converged=False, final_residual=0.1)]
        return perfs

    monkeypatch.setattr(FvMatrix, "solve", first_failure)
    opts = {"limiter_strategy": "balanced", "limit_ba_correction": True, "couple_surface_mass": False}
    reason = "linear_status_missing" if missing else "linear_solver"
    if method == "run":
        opts.update(max_steps=1, write=False)
    with pytest.warns(UserWarning, match=reason):
        getattr(s, method)(**opts)
    log = s.history[-1]
    assert calls == 2 and not log.converged
    first, last = log.ba_outer
    assert not first.converged and first.status_missing == missing
    if not missing:
        assert first.failures[0].field == "A" and first.failures[0].final_residual == 0.1
    assert last.converged and last.residual == log.residuals["Yi"]
    assert s.result().convergence.reason == reason
    assert set(asdict(log)) == {"time", "delta_t", "courant", "timings", "residuals", "continuity", "monitors"}
