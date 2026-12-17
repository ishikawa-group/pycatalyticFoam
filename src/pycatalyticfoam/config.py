"""``case.yaml`` からケースを組む（OpenFOAM のディレクトリを用意せずに Python だけで実行する入口）。

書式（単位は SI。省略した項目は既定値）::

    mechanism: mechanism.yaml        # Cantera 互換 YAML（UBI-QEP 拡張可）または OpenSMOKE の kinetics フォルダ
    inert_species: N2
    mesh:
      blockMeshDict: system/blockMeshDict   # または  polyMesh: <OpenFOAM ケースのディレクトリ>
    initial:
      temperature: 573.15
      pressure: 101325
      velocity: [0, 0, 0]
      mass_fractions: {N2: 1.0}           # または mole_fractions
    boundaries:
      inlet:        {type: inlet, velocity: [1, 0, 0], temperature: 573.15,
                     mass_fractions: {H2: 0.002985, O2: 0.011845, N2: 0.98517}}
      outlet:       {type: outlet, pressure: 101325}
      inertWall:    {type: wall}                       # temperature: 600 で等温壁
      reactingWall: {type: catalytic_wall, alfa_catalyst: 10, initial_coverages: {Rh(s): 1.0}}
      # 触媒ごとに別の機構：{type: catalytic_wall, mechanism: Pd111.yaml, alfa_catalyst: 5}
    physics:                                # PhysicalModel の項目（snake_case）
      heterogeneous_reactions: true
      homogeneous_reactions: false
      energy_equation: false
    time: {end_time: 0.5, delta_t: 1.0e-8, adjust_time_step: true, max_co: 0.05, write_interval: 0.01}
    ode: {rel_tolerance: 1.0e-7, abs_tolerance: 1.0e-12}
    solver: {pressure_corrector: of14, device: cuda, dtype: float64, chemistry_backend: auto}
    output: {directory: results, vtk: results/vtk}

相対パスは case.yaml のあるディレクトリを基準にする。
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

__all__ = ["load_case_yaml", "load_mechanism"]

_BOUNDARY_TYPES = {"inlet", "outlet", "wall", "catalytic_wall"}


def load_mechanism(path: str | Path):
    """反応機構を読む：``*.yaml``/``*.yml`` は Cantera 互換 YAML、フォルダは OpenSMOKE の前処理済み XML。"""
    from pyopensmoke import Mechanism

    path = Path(path)
    if path.is_dir():
        return Mechanism.from_opensmoke(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        return Mechanism.from_yaml(path)
    raise ValueError(f"unsupported mechanism source {path} (give a .yaml file or an OpenSMOKE kinetics folder)")


def load_case_yaml(path: str | Path, mechanism=None, **overrides):
    """case.yaml を読んで、境界条件・初期条件・時間設定を済ませた ``CatalyticFoam`` を返す。

    ``overrides`` は ``solver:`` 節の項目（device, dtype, pressure_corrector, chemistry_backend, verbose）を上書きする。
    """
    from .solver import CatalyticFoam

    path = Path(path)
    base = path.parent
    cfg = yaml.safe_load(path.read_text()) or {}
    unknown = set(cfg) - {"mechanism", "inert_species", "mesh", "initial", "boundaries", "physics", "time", "ode",
                          "solver", "output"}
    if unknown:
        raise KeyError(f"{path}: unknown top-level keys {sorted(unknown)}")

    sopt = dict(cfg.get("solver") or {})
    sopt.update({k: v for k, v in overrides.items() if v is not None})
    device = sopt.pop("device", "cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"float64": torch.float64, "float32": torch.float32}[str(sopt.pop("dtype", "float64"))]

    mesh = _load_mesh(cfg.get("mesh") or {}, base, device, dtype)
    if mechanism is None:
        if "mechanism" not in cfg:
            raise KeyError(f"{path}: 'mechanism' is required")
        mechanism = load_mechanism(_resolve(base, cfg["mechanism"]))
    if "inert_species" not in cfg:
        raise KeyError(f"{path}: 'inert_species' is required")
    out = cfg.get("output") or {}
    solver = CatalyticFoam.create(mesh, mechanism, inert_species=str(cfg["inert_species"]),
                                  case_dir=_resolve(base, out.get("directory", "results")), **sopt)

    # 物理モデルは境界より先に（触媒壁の登録で alfa_catalyst を見るため）
    physics = dict(cfg.get("physics") or {})
    solver.set_physics(**physics)

    init = cfg.get("initial") or {}
    unknown = set(init) - {"temperature", "pressure", "velocity", "mass_fractions", "mole_fractions"}
    if unknown:
        raise KeyError(f"{path}: unknown initial conditions {sorted(unknown)}")
    solver.set_initial_conditions(
        temperature=init.get("temperature"), pressure=init.get("pressure"), velocity=init.get("velocity"),
        mass_fractions=init.get("mass_fractions"), mole_fractions=init.get("mole_fractions"),
    )

    bnds = cfg.get("boundaries") or {}
    patch_names = {p.name for p in mesh.patches if not p.is_empty}
    missing = patch_names - set(bnds)
    if missing:
        raise KeyError(f"{path}: no boundary condition for patches {sorted(missing)}")
    for name, spec in bnds.items():
        spec = dict(spec)
        kind = spec.pop("type", None)
        if kind not in _BOUNDARY_TYPES:
            raise ValueError(f"{path}: boundary {name!r} has type {kind!r}; use one of {sorted(_BOUNDARY_TYPES)}")
        if kind == "catalytic_wall" and spec.get("mechanism") is not None:
            spec["mechanism"] = str(_resolve(base, spec["mechanism"]))  # この触媒の機構（case.yaml からの相対パス）
        getattr(solver, f"set_{kind}")(name, **spec)

    tc = cfg.get("time") or {}
    if tc and "end_time" not in tc:
        raise KeyError(f"{path}: time requires end_time")
    if "end_time" in tc:
        solver.set_time(**tc)
    ode = cfg.get("ode") or {}
    for o in (solver.settings.ode_heterogeneous, solver.settings.ode_homogeneous):
        for k, v in ode.items():
            if not hasattr(o, k):
                raise KeyError(f"{path}: unknown ode option {k!r}")
            setattr(o, k, v)
    solver.output_vtk = _resolve(base, out["vtk"]) if out.get("vtk") else None
    return solver


def _resolve(base: Path, p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else base / p


def _load_mesh(spec: dict, base: Path, device, dtype):
    from pyopenfoam.mesh import read_polymesh
    from pyopenfoam.meshgen import block_fv_mesh

    if set(spec) not in ({"blockMeshDict"}, {"polyMesh"}):
        raise KeyError("mesh requires exactly one of blockMeshDict or polyMesh")
    if "blockMeshDict" in spec:
        return block_fv_mesh(_resolve(base, spec["blockMeshDict"]), device=device, dtype=dtype)
    return read_polymesh(_resolve(base, spec["polyMesh"]), device=device, dtype=dtype)
