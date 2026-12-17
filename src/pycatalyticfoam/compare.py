"""2 つの OpenFOAM 形式の結果（例：C++ 版 catalyticFoam と pycatalyticFoam）を同じ時刻で比べる。

メッシュは同一（セル順も同じ）であることを前提にする。比べる量：

- セル場（U, p, T, 化学種の質量分率）：最大絶対差、相対 L2 差（体積重み、基準側のノルムで割る）
- 触媒壁の被覆率：パッチ平均の差
- 出口の面積平均の質量分率、入口−出口の面積平均圧力差
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from pyopenfoam.fields import read_vol_field
from pyopenfoam.mesh import FvMesh, read_polymesh

__all__ = ["FieldDiff", "compare_cases", "format_report"]


@dataclass
class FieldDiff:
    name: str
    where: str  # "cells" またはパッチ名
    max_abs: float
    rel_l2: float
    ref_range: tuple[float, float]


def _time_dir(case: Path, time: str) -> Path:
    d = case / time
    if d.is_dir():
        return d
    t = float(time)
    for c in case.iterdir():
        try:
            if c.is_dir() and abs(float(c.name) - t) <= 1e-9 * max(1.0, abs(t)):
                return c
        except ValueError:
            continue
    raise FileNotFoundError(f"{case}: no time directory {time}")


def _field_names(d: Path) -> list[str]:
    skip = {"phi", "rho", "alphat", "nut", "k", "epsilon", "omega"}
    out = []
    for f in sorted(d.iterdir()):
        if f.is_file() and f.name not in skip and not f.name.startswith(".") and not f.suffix:
            head = f.read_bytes()[:2048]
            if b"volScalarField" in head or b"volVectorField" in head:
                out.append(f.name)
    return out


def compare_cases(ref_case: str | Path, test_case: str | Path, time: str, fields: list[str] | None = None,
                  mesh: FvMesh | None = None, catalytic_patches: list[str] | None = None) -> dict:
    """``ref_case`` を基準に ``test_case`` を時刻 ``time`` で比べる。"""
    ref_case, test_case = Path(ref_case), Path(test_case)
    if mesh is None:
        src = ref_case if (ref_case / "constant" / "polyMesh" / "owner").exists() else test_case
        mesh = read_polymesh(src)
    dref, dtest = _time_dir(ref_case, time), _time_dir(test_case, time)
    names = fields or sorted(set(_field_names(dref)) & set(_field_names(dtest)))
    V = mesh.V
    diffs: list[FieldDiff] = []
    patch_diffs: list[FieldDiff] = []
    cat = catalytic_patches or []
    for n in names:
        a = read_vol_field(dref / n, mesh, n)
        b = read_vol_field(dtest / n, mesh, n)
        ra, rb = a.internal, b.internal
        d = (rb - ra).reshape(ra.shape[0], -1)
        ra2 = ra.reshape(ra.shape[0], -1)
        num = torch.sqrt((V[:, None] * d**2).sum())
        den = torch.sqrt((V[:, None] * ra2**2).sum())
        diffs.append(FieldDiff(n, "cells", float(d.abs().max()), float(num / den) if den > 0 else float(num),
                               (float(ra.min()), float(ra.max()))))
        for pn in cat:
            pi = mesh.patch_index(pn)
            va, vb = a.boundary[pi].value, b.boundary[pi].value
            if va is None or vb is None or va.numel() == 0:
                continue
            w = mesh.magSf[mesh.patches[pi].slice]
            ma = float((va * w).sum() / w.sum()) if va.dim() == 1 else float("nan")
            mb = float((vb * w).sum() / w.sum()) if vb.dim() == 1 else float("nan")
            patch_diffs.append(FieldDiff(n, pn, abs(mb - ma), abs(mb - ma) / max(abs(ma), 1e-300),
                                         (float(va.min()), float(va.max()))))
    return {"time": time, "cells": diffs, "patches": patch_diffs}


def format_report(rep: dict, top: int | None = None, min_ref: float = 0.0) -> str:
    """比較結果を表にする。``min_ref`` より基準側の最大値が小さい場（痕跡量の種）は省く。"""
    lines = [f"time = {rep['time']}",
             f"{'field':<14}{'where':<14}{'max|Δ|':>12}{'rel L2':>12}   ref range"]
    rows = [d for d in rep["cells"] + rep["patches"] if max(abs(d.ref_range[0]), abs(d.ref_range[1])) >= min_ref]
    rows.sort(key=lambda d: -d.rel_l2)
    for d in rows[:top] if top else rows:
        lines.append(f"{d.name:<14}{d.where:<14}{d.max_abs:12.3e}{d.rel_l2:12.3e}   "
                     f"[{d.ref_range[0]:.4g}, {d.ref_range[1]:.4g}]")
    return "\n".join(lines)


def flow_summary(case: str | Path, time: str, mesh: FvMesh, inlet: str, outlet: str, species: list[str]) -> dict:
    """入口・出口の質量流量で重み付けした質量分率、転化率、面積平均圧力差を書き出し済みの場から求める。

    面の質量流束は ρ_b (U_b·S_f) で近似する（境界値を使う。φ を書かないケースとも比べられる）。
    """
    d = _time_dir(Path(case), time)
    U = read_vol_field(d / "U", mesh, "U")
    p = read_vol_field(d / "p", mesh, "p")
    rho = read_vol_field(d / "rho", mesh, "rho") if (d / "rho").exists() else None
    out = {"time": time}
    flows = {}
    for side, name in (("in", inlet), ("out", outlet)):
        pi = mesh.patch_index(name)
        sl = mesh.patches[pi].slice
        Sf = mesh.Sf[sl]
        Ub = U.boundary[pi].value if U.boundary[pi].value.numel() else U.internal[mesh.patches[pi].face_cells]
        rb = rho.boundary[pi].value if rho is not None and rho.boundary[pi].value.numel() else None
        if rb is None:
            rb = rho.internal[mesh.patches[pi].face_cells] if rho is not None else torch.ones(Sf.shape[0], dtype=Sf.dtype)
        mflux = rb * (Ub * Sf).sum(-1)
        flows[side] = mflux
        pb = p.boundary[pi].value if p.boundary[pi].value.numel() else p.internal[mesh.patches[pi].face_cells]
        w = mesh.magSf[sl]
        out[f"p_{side}"] = float((pb * w).sum() / w.sum())
        out[f"mdot_{side}"] = float(mflux.sum())
        for s in species:
            Y = read_vol_field(d / s, mesh, s)
            Yb = Y.boundary[pi].value if Y.boundary[pi].value.numel() else Y.internal[mesh.patches[pi].face_cells]
            out[f"Y_{s}_{side}"] = float((mflux * Yb).sum() / mflux.sum())
    out["dp"] = out["p_in"] - out["p_out"]
    for s in species:
        fin = out[f"Y_{s}_in"] * abs(out["mdot_in"])  # 入口の質量流束は負（流入）
        fout = out[f"Y_{s}_out"] * abs(out["mdot_out"])
        out[f"X_{s}"] = (fin - fout) / fin if fin != 0 else float("nan")
    return out
