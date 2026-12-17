"""catalyticFoam 形式のケース（``system/``・``constant/solverOptions``・``0/``）の設定読込。

上流 ``readSolverOptions.H``・``readTimeControls.H``・``fvSolution`` の PIMPLE 設定に対応する。
数値の既定値は上流と同じ（``massFractionsTol = 1e-8``、``siteFractionsTol = 1e-6`` など）。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

from pyopenfoam.foamfile import FoamDict, read_foam_file

__all__ = [
    "CaseSettings",
    "IsatSettings",
    "OdeSettings",
    "PhysicalModel",
    "PimpleControls",
    "TimeControls",
    "as_bool",
    "read_case_settings",
]

STRANG_ALGORITHMS = (
    "TransportReactionMomentum",
    "ReactionTransport",
    "TransportReaction",
    "ReactionTransportReaction",
    "ReactionTransportHybrid",
)


def as_bool(v) -> bool:
    s = str(v).strip().lower()
    if s in ("on", "true", "yes", "y", "1"):
        return True
    if s in ("off", "false", "no", "n", "0", "none"):
        return False
    raise ValueError(f"not a switch value: {v!r}")


@dataclass
class PhysicalModel:
    strang_algorithm: str = "TransportReactionMomentum"
    # 輸送の前に化学を解く分割（ReactionTransport・ReactionTransportReaction・ReactionTransportHybrid）で、
    # 化学の後の組成を輸送の時間微分の「前の時刻の値」にする（既定）。上流（False）は OpenFOAM の oldTime がステップの
    # 最初に化学が Y を触った時点で保存されるため、輸送前の化学による気相の変化が輸送で捨てられ、Δt → 0 でも
    # 正しい解に収束しない（ReactionTransportReaction では表面だけ全 Δt、気相は後半の Δt/2 しか反応しない）。
    # 上流の C++ 版とまったく同じ結果が要るときだけ False。既定の TransportReactionMomentum には影響しない
    consistent_splitting: bool = True
    homogeneous_reactions: bool = False
    heterogeneous_reactions: bool = True
    alfa_catalyst: float = 1.0  # 触媒担持量 [m2_cat / m2_geom]
    catalytic_walls: list[str] = field(default_factory=list)
    energy_equation: bool = False
    reaction_heat_from_heterogeneous_reactions: bool = True
    const_pressure_batch_reactor: bool = True
    mass_diffusion_in_energy_equation: bool = True
    diffusivity_model: str = "multi-component"  # または "lewis-numbers"
    include_dpdt: bool = False
    soret_effect: bool = False
    lewis_numbers: dict[str, float] = field(default_factory=dict)
    mass_fractions_tol: float = 1.0e-8
    site_fractions_tol: float = 1.0e-6


@dataclass
class OdeSettings:
    solver: str = "OpenSMOKE"
    rel_tolerance: float = 1.0e-7
    abs_tolerance: float = 1.0e-12
    maximum_order: int = 5
    full_pivoting: bool = False
    method: str = "radau"  # バッチ積分の方法（"radau" か "bdf"）。上流の solver 名とは別に選ぶ

    def validate(self):
        if self.solver != "OpenSMOKE":
            raise NotImplementedError(f"unsupported odeSolver {self.solver!r}")
        if self.maximum_order != 5:
            raise NotImplementedError("only maximumOrder 5 is supported")
        if self.method not in ("radau", "bdf"):
            raise ValueError(f"unknown ODE method {self.method!r}")
        if self.full_pivoting:
            warnings.warn("ODE fullPivoting uses partial pivoting in torch.linalg", RuntimeWarning)


@dataclass
class IsatSettings:
    enabled: bool = False
    options: FoamDict = field(default_factory=FoamDict)


@dataclass
class TimeControls:
    start_time: float = 0.0
    end_time: float = 1.0
    delta_t: float = 1.0e-3
    write_control: str = "adjustableRunTime"
    write_interval: float = 0.1
    adjust_time_step: bool = False
    max_co: float = 1.0
    max_delta_t: float = 1.0e300
    write_precision: int = 18
    time_precision: int = 6
    purge_write: int = 0


@dataclass
class PimpleControls:
    momentum_predictor: bool = True
    n_outer_correctors: int = 1
    n_correctors: int = 1
    n_non_orthogonal_correctors: int = 0
    transonic: bool = False
    consistent: bool = False


@dataclass
class CaseSettings:
    case_dir: Path
    kinetics_folder: Path
    inert_species: str
    physical: PhysicalModel
    ode_homogeneous: OdeSettings
    ode_heterogeneous: OdeSettings
    isat_homogeneous: IsatSettings
    isat_heterogeneous: IsatSettings
    time: TimeControls
    pimple: PimpleControls
    fv_schemes: FoamDict
    fv_solution: FoamDict
    control_dict: FoamDict
    solver_options: FoamDict
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _ode(d: FoamDict | None) -> OdeSettings:
    if d is None:
        return OdeSettings()
    unknown = set(d) - {"odeSolver", "relTolerance", "absTolerance", "maximumOrder", "fullPivoting", "method"}
    if unknown:
        raise NotImplementedError(f"unsupported ODE settings {sorted(unknown)}")
    if "odeSolver" in d and str(d["odeSolver"]) == "OpenSMOKE":
        warnings.warn("odeSolver OpenSMOKE uses the pyopensmoke integrator (default Radau IIA)", RuntimeWarning)
    opts = OdeSettings(
        solver=str(d.get("odeSolver", "OpenSMOKE")),
        rel_tolerance=float(d.get("relTolerance", 1e-7)),
        abs_tolerance=float(d.get("absTolerance", 1e-12)),
        maximum_order=int(d.get("maximumOrder", 5)),
        full_pivoting=as_bool(d.get("fullPivoting", "false")),
        method=str(d.get("method", "radau")),
    )
    opts.validate()
    return opts


def _isat(d: FoamDict | None) -> IsatSettings:
    if d is None:
        return IsatSettings()
    return IsatSettings(enabled=as_bool(d.get("ISAT", "off")), options=d)


def time_directories(case_dir: str | Path) -> list:
    """数値の名前を持つ時刻ディレクトリ（小さい順）。"""
    out = []
    for d in Path(case_dir).iterdir():
        if d.is_dir():
            try:
                out.append((float(d.name), d))
            except ValueError:
                continue
    return [d for _, d in sorted(out, key=lambda x: x[0])]


def _start_time(case_dir: Path, cd) -> float:
    """controlDict の startFrom（startTime・latestTime・firstTime）から開始時刻を決める。"""
    start_from = str(cd.get("startFrom", "startTime"))
    if start_from == "startTime":
        return float(cd.get("startTime", 0.0))
    if start_from not in ("latestTime", "firstTime"):
        raise ValueError(f"unknown startFrom {start_from!r} (startTime, latestTime or firstTime)")
    times = time_directories(case_dir)
    if not times:
        raise FileNotFoundError(f"startFrom {start_from}: no time directory in {case_dir}")
    return float((times[-1] if start_from == "latestTime" else times[0]).name)


def read_case_settings(case_dir: str | Path) -> CaseSettings:
    case_dir = Path(case_dir)
    _, so = read_foam_file(case_dir / "constant" / "solverOptions")
    _, cd = read_foam_file(case_dir / "system" / "controlDict")
    _, fs = read_foam_file(case_dir / "system" / "fvSchemes")
    _, fsol = read_foam_file(case_dir / "system" / "fvSolution")

    if as_bool(so.get("Spark", {}).get("spark", "off")):
        raise NotImplementedError("Spark ignition is not supported")
    if cd.get("stopAt", "endTime") != "endTime":
        raise NotImplementedError("only stopAt endTime is supported")
    if cd.get("writeControl", "timeStep") not in ("adjustableRunTime", "runTime", "timeStep"):
        raise NotImplementedError(f"writeControl {cd['writeControl']!r} is not supported")
    if ("writePrecision" in cd or cd.get("writeFormat", "ascii") != "ascii"
            or cd.get("writeCompression", "off") not in ("off", "no", "false", "uncompressed")):
        warnings.warn("output uses uncompressed ASCII with round-trip precision, independent of "
                      "writeFormat/writeCompression/writePrecision", RuntimeWarning)
    if cd.get("timeFormat", "general") != "general":
        warnings.warn("timeFormat uses general notation", RuntimeWarning)
    if int(cd.get("purgeWrite", 0)) != 0:
        warnings.warn("purgeWrite is ignored; all time directories are kept", RuntimeWarning)
    kin = so["Kinetics"]
    pm = so["PhysicalModel"]
    walls = pm.get("catalyticWalls", [])
    if isinstance(walls, str):
        walls = [walls]
    physical = PhysicalModel(
        strang_algorithm=str(pm.get("strangAlgorithm", "TransportReactionMomentum")),
        homogeneous_reactions=as_bool(pm["homogeneousReactions"]),
        heterogeneous_reactions=as_bool(pm["heterogeneousReactions"]),
        alfa_catalyst=float(pm["alfaCatalyst"]),
        catalytic_walls=[str(w) for w in walls],
        energy_equation=as_bool(pm["energyEquation"]),
        reaction_heat_from_heterogeneous_reactions=as_bool(pm["reactionHeatFromHeterogeneousReactions"]),
        const_pressure_batch_reactor=as_bool(pm["constPressureBatchReactor"]),
        mass_diffusion_in_energy_equation=as_bool(pm.get("massDiffusionInEnergyEquation", "on")),
        diffusivity_model=str(pm.get("diffusivityModel", "multi-component")),
        include_dpdt=as_bool(pm.get("includeDpDt", "off")),
        soret_effect=as_bool(pm.get("soretEffect", "off")),
        lewis_numbers={str(k): float(v) for k, v in so.get("LewisNumbers", FoamDict()).items()},
        consistent_splitting=as_bool(pm.get("consistentSplitting", "on")),  # 本実装の拡張（上流には無い。off で上流どおり）
    )
    if physical.strang_algorithm not in STRANG_ALGORITHMS:
        raise ValueError(f"unknown strangAlgorithm {physical.strang_algorithm!r}")
    if physical.diffusivity_model not in ("multi-component", "lewis-numbers"):
        raise ValueError(f"unknown diffusivityModel {physical.diffusivity_model!r}")

    isat = so.get("ISAT", FoamDict())
    tc = TimeControls(
        start_time=_start_time(case_dir, cd),
        end_time=float(cd["endTime"]),
        delta_t=float(cd["deltaT"]),
        write_control=str(cd.get("writeControl", "timeStep")),
        write_interval=float(cd.get("writeInterval", 1)),
        adjust_time_step=as_bool(cd.get("adjustTimeStep", "no")),
        max_co=float(cd.get("maxCo", 1.0)),
        max_delta_t=float(cd.get("maxDeltaT", 1.0e300)),
        write_precision=int(cd.get("writePrecision", 6)),
        time_precision=int(cd.get("timePrecision", 6)),
        purge_write=int(cd.get("purgeWrite", 0)),
    )
    pd = fsol.get("PIMPLE", FoamDict())
    pimple = PimpleControls(
        momentum_predictor=as_bool(pd.get("momentumPredictor", "yes")),
        n_outer_correctors=int(pd.get("nOuterCorrectors", 1)),
        n_correctors=int(pd.get("nCorrectors", 1)),
        n_non_orthogonal_correctors=int(pd.get("nNonOrthogonalCorrectors", 0)),
        transonic=as_bool(pd.get("transonic", "no")),
        consistent=as_bool(pd.get("consistent", "no")),
    )
    if pimple.n_outer_correctors < 1 or pimple.n_correctors < 0 or pimple.n_non_orthogonal_correctors < 0:
        raise ValueError("invalid PIMPLE corrector count")
    if pd.get("residualControl"):
        raise NotImplementedError("PIMPLE residualControl is not supported")
    if pimple.transonic:
        raise NotImplementedError("PIMPLE transonic is not supported yet")
    if pimple.consistent:
        raise NotImplementedError("PIMPLE consistent (SIMPLEC) is not supported yet")

    g = (0.0, 0.0, 0.0)
    gfile = case_dir / "constant" / "g"
    if gfile.exists():
        _, gd = read_foam_file(gfile)
        val = gd.get("value", [0, 0, 0])
        g = tuple(float(x) for x in list(val))  # type: ignore[assignment]

    folder = Path(str(kin["folder"]))
    if not folder.is_absolute():
        folder = case_dir / folder
    return CaseSettings(
        case_dir=case_dir,
        kinetics_folder=folder,
        inert_species=str(kin["inertSpecies"]),
        physical=physical,
        ode_homogeneous=_ode(so.get("OdeHomogeneous")),
        ode_heterogeneous=_ode(so.get("OdeHeterogeneous")),
        isat_homogeneous=_isat(isat.get("Homogeneous")),
        isat_heterogeneous=_isat(isat.get("Heterogeneous")),
        time=tc,
        pimple=pimple,
        fv_schemes=fs,
        fv_solution=fsol,
        control_dict=cd,
        solver_options=so,
        gravity=g,  # type: ignore[arg-type]
    )
