"""Recorded solver residuals, continuity and user/steady-state monitors."""

import numpy as np

from .mesh import finish, pyplot


def plot_history(result, fields=None, *, log_scale=True, save=None, show=True):
    """残差・モニターの履歴。定常モード（化学の定常解の反復がある）なら反復番号を横軸に、
    ``solver.steady_history`` の residual（化学種の定常残差）と surface_residual（max|dθ/dt|）などを描く。"""
    solver = result.solver
    steady_logs = getattr(solver, "steady_history", None) or []
    if getattr(solver, "mode", "transient") == "steady" and steady_logs:
        records, defaults = [], {"residual": None, "surface_residual": None}
        for e in steady_logs:
            record = {"residual": e.residual, "surface_residual": e.surface_residual, "pseudo_dt": e.pseudo_dt}
            record.update(e.monitors)
            records.append(record)
        return _plot_records(records, defaults, fields, [e.iteration for e in steady_logs], "Iteration",
                             log_scale, save, show)
    history = solver.history
    if not history:
        raise ValueError("solver.history is empty; run at least one step")
    records, defaults = [], {}
    for step in history:
        record = {
            "courant": step.courant,
            "delta_t": step.delta_t,
            "continuity_local": step.continuity[0],
            "continuity_global": step.continuity[1],
        }
        record.update(step.residuals)
        record.update(step.monitors)
        records.append(record)
        defaults.update(step.residuals)
        defaults.update(step.monitors)
    return _plot_records(records, defaults, fields, [s.time for s in history], "Time [s]", log_scale, save, show)


def _plot_records(records, defaults, fields, xs, xlabel, log_scale, save, show):
    fields = list(defaults) if fields is None else ([fields] if isinstance(fields, str) else fields)
    fig, ax = pyplot().subplots(layout="constrained")
    for name in fields:
        if not any(name in r for r in records):
            raise KeyError(f"unknown history field {name!r}")
        series = [np.atleast_1d(r.get(name, np.nan)) for r in records]
        count = max(map(len, series))
        for i in range(count):
            values = np.array([s[i] if i < len(s) else np.nan for s in series])
            if log_scale:
                values = np.where(values > 0, values, np.nan)
            ax.plot(xs, values, label=name if count == 1 else f"{name}[{i}]")
    ax.set(xlabel=xlabel, ylabel="Recorded value")
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    return finish(fig, show, save)
