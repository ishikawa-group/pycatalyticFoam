"""catalyticPimpleFoam 相当のソルバー（PyTorch）。

上流 catalyticFoam（``catalyticPimpleFOAM.C`` と ``policies/``・``YEqn.H``・``TEqn.H``・``UEqn.H``・``pEqn_9x.H``）の
計算手順を移植した。圧力補正は 2 通り：

- ``pressure_corrector="of14"``（既定）：OpenFOAM 14 ``isothermalFluid::correctPressure`` に合わせる
  （Rhie–Chow の時間補正 ``ddtCorr`` を含め、圧力解の後に連続の式で密度を更新し、時間ステップの終わりに ρ = ψp）。
- ``pressure_corrector="of9"``：上流 ``pEqn_9x.H``（OpenFOAM 9）と同じ。C++ 版との定量比較用。

物性（ψ, μ, D_i, λ, c_p）と反応は ``pyopensmoke`` の ``Mechanism`` を使う。
"""

from __future__ import annotations

import copy
import math
import os
import time as _time
import warnings
from pathlib import Path
from types import EllipsisType

import torch

from pyopenfoam.fields import (
    VolField,
    read_surface_scalar_field,
    read_vol_field,
    uniform_field,
    write_surface_scalar_field,
)
from pyopenfoam.foamfile import Dimensions, FoamDict, read_foam_file, write_foam_file
from pyopenfoam.mesh import FvMesh, read_polymesh
from pyopenfoam.schemes import Schemes

from . import _overrides, defaults, flow
from ._checks import gas_state, inspect_result
from .case import CaseSettings, read_case_settings
from .chemistry import CatalystTopology, _ChemistryMixin, build_catalyst_topology
from .convergence import (
    DEFAULT_TOLERANCES,
    CheckTolerances,
    Convergence,
    NonConvergenceError,
    Stage,
    validate_policy,
)
from .transient import StepLog, _TransientMixin
from .transport import R_GAS, CellFace, _TransportMixin

__all__ = ["R_GAS", "CatalyticFoam"]

_dev2_T = flow._dev2_T  # 従来の import パスを維持する

# 拘束型のパッチ（場の境界条件の型はメッシュのパッチの型と同じで、ユーザーは指定しない）
CONSTRAINT_PATCH_TYPES = ("empty", "wedge", "symmetryPlane", "symmetry")


class CatalyticFoam(_TransientMixin, flow._FlowMixin, _TransportMixin, _ChemistryMixin):
    """触媒反応流れソルバー。

    典型的な使い方::

        solver = CatalyticFoam.from_openfoam("tutorials/case", device="cuda")
        solver.run()

    consistent_diffusion=True で定常・非定常とも Laplacian と同じ法線勾配から
    拡散流量を作り、全種共通の div(Jc,Yi) 補間で補正する。温度式にも同じ流量を渡す。
    None は自動。run_steady、run、step の各呼び出し中に BA なら有効にする。
    """

    def __init__(
        self,
        mesh: FvMesh,
        mechanism,
        settings: CaseSettings,
        pressure_corrector: str = "of14",
        verbose: bool = True,
        chemistry_backend: str = "auto",
        batched_species: bool = True,
        isat_mapping: str = "consistent",
        compile_chemistry: bool | None = None,
        mode: str = "transient",
        *,
        consistent_diffusion: bool | None = None,
    ):
        if consistent_diffusion is not None and not isinstance(consistent_diffusion, bool):
            raise TypeError("consistent_diffusion must be a bool or None")
        self._auto_diffusion = consistent_diffusion is None
        self.consistent_diffusion = (defaults._ACTIVE.transport(None).consistent_diffusion
                                     if self._auto_diffusion else consistent_diffusion)
        if mode not in ("transient", "steady"):
            raise ValueError("mode must be 'transient' or 'steady'")
        self.mode = mode
        self._species_source = None  # 定常解法が化学種の式に足すソース（steady.py）
        self._energy_source = None  # 定常解法がエネルギー式に足すソース（steady.py）
        self._frozen_weights: dict | None = None  # 定常解法で固定した対流項の重み
        self._clamp_species = True  # 化学種の式の解を 0 以上に切る（上流 YEqn.H と同じ）
        self._steady_keys = ("rate_Y", "rate_U", "rate_theta")  # run(steady_tol=) の判定に使うモニター
        self.steady_history: list = []
        self.convergence = Convergence()
        if pressure_corrector not in ("of14", "of9"):
            raise ValueError("pressure_corrector must be 'of14' or 'of9'")
        self.mesh = mesh
        self.mech = mechanism
        self.gas = mechanism.gas
        self.surface = mechanism.surface
        self.settings = settings
        self.pm = settings.physical
        self.schemes = Schemes(settings.fv_schemes)
        self.pressure_corrector = pressure_corrector
        self.verbose = verbose
        if chemistry_backend not in ("auto", "direct", "isat"):
            raise ValueError("chemistry_backend must be 'auto', 'direct' or 'isat'")
        self.chemistry_backend = chemistry_backend
        if isat_mapping not in ("consistent", "upstream"):
            raise ValueError("isat_mapping must be 'consistent' or 'upstream'")
        self.isat_mapping = isat_mapping
        # 反応器の右辺・ヤコビアン・Radau 反復を torch.compile するか。None なら環境変数 PYCATALYTICFOAM_COMPILE
        # （0/1）、無ければ使う（ただし ISAT の相では使わない、_compile_for）。最初の数ステップでコンパイルに
        # 数十秒かかるが、化学の計算は CPU でも 4 割ほど速くなる。コンパイルに失敗した関数は警告を出して eager に戻る
        env = os.environ.get("PYCATALYTICFOAM_COMPILE")
        self._compile_explicit = compile_chemistry is not None or env is not None
        if compile_chemistry is None:
            from .case import as_bool

            compile_chemistry = env is None or as_bool(env)
        self.compile_chemistry = bool(compile_chemistry)
        self.batched_species = batched_species
        self.species = list(self.gas.species_names)
        self.n_species = len(self.species)
        self.inert_index = self.species.index(settings.inert_species)
        self.mw = self.gas.mw.to(device=mesh.device, dtype=mesh.dtype)
        self.site_species = list(self.surface.site_species_names) if self.surface is not None else []
        self.time = settings.time.start_time
        self.dt = settings.time.delta_t
        self.time_index = 0
        self.write_index = 0
        self.write_now = False
        self.cumulative_cont_err = 0.0
        self.history: list[StepLog] = []
        self.output_dir = settings.case_dir
        self._transport_warnings: set[str] = set()
        self._isat_het = None
        self._isat_hom = None
        # 複数触媒：パッチ → その触媒の機構（主機構の気相＋触媒の表面相、catalysts.compose_mechanism）と担持係数 α
        self.catalyst_mechanisms: dict = {}
        self.catalyst_alfa: dict[str, float] = {}
        self._catalyst_cache: dict = {}
        self._groups = None

    # ================================================================== 構築
    @classmethod
    def from_openfoam(
        cls,
        case_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        mechanism=None,
        start_time: str | float | None = None,
        mechanism_source: str = "auto",
        **kwargs,
    ) -> CatalyticFoam:
        """catalyticFoam 形式のケースを読む（``constant/polyMesh``・``0/``・``solverOptions``）。

        反応機構は ``mechanism_source`` で選ぶ（``load_case_mechanism``）：``"auto"`` は kinetics フォルダの
        隣に前処理器の入力 ``input.dic`` があれば CHEMKIN ファイルを直接読み（C++ 版の Allrun が毎回
        前処理し直すのと同じ）、なければ前処理器の出力フォルダを読む。
        """
        case_dir = Path(case_dir)
        settings = read_case_settings(case_dir)
        mesh = read_polymesh(case_dir, device=device, dtype=dtype)
        if mechanism is None:
            mechanism = load_case_mechanism(settings.kinetics_folder, mechanism_source,
                                            verbose=kwargs.get("verbose", True))
        mechanism = mechanism.to(device=device, dtype=dtype)
        solver = cls(mesh, mechanism, settings, **kwargs)
        tdir = _time_dir(case_dir, start_time if start_time is not None else settings.time.start_time)
        solver.read_fields(tdir)
        solver.initialize()
        return solver

    @classmethod
    def from_yaml(cls, path: str | Path, mechanism=None, **overrides) -> CatalyticFoam:
        """``case.yaml`` からケースを組む（書式は ``pycatalyticfoam.config`` を参照）。"""
        from .config import load_case_yaml

        return load_case_yaml(path, mechanism=mechanism, **overrides)

    @classmethod
    def create(
        cls,
        mesh: FvMesh,
        mechanism,
        inert_species: str,
        case_dir: str | Path = "pycatalyticfoam_case",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs,
    ) -> CatalyticFoam:
        """Python だけでケースを組む。境界は ``set_inlet`` などで与え、最後に ``run()`` する。

        数値設定（fvSchemes・fvSolution）は同梱の ``tutorials/case`` と共通（``defaults.py``）。
        """
        from .case import CaseSettings, IsatSettings, OdeSettings, PhysicalModel, PimpleControls, TimeControls

        if device is not None or dtype is not None:
            mesh = mesh.to(device=device, dtype=dtype)
        mechanism = mechanism.to(device=mesh.device, dtype=mesh.dtype)
        settings = CaseSettings(
            case_dir=Path(case_dir), kinetics_folder=Path("."), inert_species=inert_species,
            physical=PhysicalModel(), ode_homogeneous=OdeSettings(), ode_heterogeneous=OdeSettings(),
            isat_homogeneous=IsatSettings(), isat_heterogeneous=IsatSettings(),
            time=TimeControls(end_time=1.0, delta_t=1e-6, adjust_time_step=True, max_co=0.1, write_interval=0.01),
            pimple=PimpleControls(n_correctors=2), fv_schemes=copy.deepcopy(defaults.DEFAULT_FV_SCHEMES),
            fv_solution=copy.deepcopy(defaults.DEFAULT_FV_SOLUTION),  # 既定の辞書を解法の間で共有しない
            control_dict=FoamDict(), solver_options=FoamDict(),
        )
        solver = cls(mesh, mechanism, settings, **kwargs)
        solver._default_fields()
        return solver

    def _default_fields(self) -> None:
        """全境界を勾配 0（壁の U は滑りなし）とした一様場で初期化する。"""
        m = self.mesh

        def specs(spec_for):
            return {p.name: ({"type": p.type} if p.type in CONSTRAINT_PATCH_TYPES else spec_for(p)) for p in m.patches}

        zg = {"type": "zeroGradient"}
        self.U = _make_field("U", m, torch.zeros(3), specs(lambda p: {"type": "noSlip"} if p.is_wall else zg),
                             Dimensions([0, 1, -1, 0, 0, 0, 0]))
        self.p = _make_field("p", m, 101325.0, specs(lambda p: zg), Dimensions([1, -1, -2, 0, 0, 0, 0]))
        self.T = _make_field("T", m, 300.0, specs(lambda p: zg), Dimensions([0, 0, 0, 1, 0, 0, 0]))
        self.Y = [_make_field(n, m, 1.0 if n == self.settings.inert_species else 0.0, specs(lambda p: zg))
                  for n in self.species]
        self.theta = [self._new_theta_field(n) for n in self.site_species]
        self._initialized = False

    def _new_theta_field(self, name: str) -> VolField:
        """被覆率の場（内部 0、境界は固定値 0。拘束型パッチはその型）。"""
        m = self.mesh
        specs = {p.name: ({"type": p.type} if p.type in CONSTRAINT_PATCH_TYPES
                          else {"type": "fixedValue", "value": ["uniform", 0.0]}) for p in m.patches}
        return _make_field(name, m, 0.0, specs)

    def _add_site_species(self, names) -> None:
        """他の触媒の機構にしかない表面種の被覆率の場を足す（全パッチで 0）。"""
        for n in names:
            if n not in self.site_species:
                self.site_species.append(n)
                self.theta.append(self._new_theta_field(n))

    def _catalyst_mechanism(self, spec):
        """set_catalytic_wall の mechanism 指定を、主機構の気相を使う機構に（同じ指定は 1 回だけ組む）。"""
        if spec is None or spec is self.mech:
            return self.mech
        key = str(Path(spec).resolve()) if isinstance(spec, (str, Path)) else id(spec)
        if key not in self._catalyst_cache:
            from .catalysts import compose_mechanism, load_catalyst_mechanism

            mech = compose_mechanism(self.mech, load_catalyst_mechanism(spec))
            self._catalyst_cache[key] = (spec, mech.to(device=self.mesh.device, dtype=self.mesh.dtype))
        return self._catalyst_cache[key][1]

    def _composition(self, mass_fractions: dict | None, mole_fractions: dict | None) -> torch.Tensor:
        """組成の辞書（質量分率またはモル分率）を質量分率ベクトル (n,) に。和は 1 に規格化する。"""
        m = self.mesh
        if (mass_fractions is None) == (mole_fractions is None):
            raise ValueError("give exactly one of mass_fractions or mole_fractions")
        comp = mass_fractions if mass_fractions is not None else mole_fractions
        unknown = set(comp) - set(self.species)
        if unknown:
            raise KeyError(f"unknown species {sorted(unknown)}")
        v = torch.zeros(self.n_species, dtype=m.dtype, device=m.device)
        for k, x in comp.items():
            v[self.species.index(k)] = float(x)
        if mole_fractions is not None:
            v = v * self.mw
        return v / v.sum()

    def set_initial_conditions(self, temperature=None, pressure=None, velocity=None,
                               mass_fractions: dict | None = None, mole_fractions: dict | None = None) -> None:
        """内部の初期値（SI：K, Pa, m/s）。"""
        if temperature is not None:
            self.T.internal = torch.full_like(self.T.internal, float(temperature))
        if pressure is not None:
            self.p.internal = torch.full_like(self.p.internal, float(pressure))
        if velocity is not None:
            self.U.internal = torch.as_tensor(velocity, dtype=self.mesh.dtype, device=self.mesh.device).reshape(1, 3).repeat(self.mesh.n_cells, 1)
        if mass_fractions is not None or mole_fractions is not None:
            Y = self._composition(mass_fractions, mole_fractions)
            for i, y in enumerate(self.Y):
                y.internal = torch.full_like(y.internal, float(Y[i]))
        for f in [self.U, self.p, self.T] + self.Y:
            f.correct_boundary_conditions()

    def _set_bc(self, field: VolField, patch: str, spec: dict) -> None:
        from pyopenfoam.fields import make_patch_field

        p = self.mesh.patch(patch)
        if p.type in CONSTRAINT_PATCH_TYPES:
            raise ValueError(f"patch {patch!r} is a constraint patch ({p.type}); it cannot take a boundary condition")
        field.boundary[p.index] = make_patch_field(p, self.mesh, field.ncmpt, spec)
        field.boundary[p.index].evaluate(field.internal)

    def set_inlet(self, patch: str = "inlet", velocity=None, temperature: float | None = None,
                  mass_fractions: dict | None = None, mole_fractions: dict | None = None) -> None:
        """流入口：U・T・Y を固定、p は勾配 0。

        velocity はベクトル (3,) か、スカラー（パッチに垂直に流れ込む速さ [m/s]。曲がったパッチでは面ごとの法線）。
        """
        if velocity is None or temperature is None:
            raise ValueError("set_inlet needs velocity and temperature")
        Y = self._composition(mass_fractions, mole_fractions)
        self._set_bc(self.U, patch, {"type": "fixedValue", "value": self._inflow_velocity(patch, velocity)})
        self._set_bc(self.p, patch, {"type": "zeroGradient"})
        self._set_bc(self.T, patch, {"type": "fixedValue", "value": ["uniform", float(temperature)]})
        for i, y in enumerate(self.Y):
            self._set_bc(y, patch, {"type": "fixedValue", "value": ["uniform", float(Y[i])]})

    def _inflow_velocity(self, patch: str, velocity) -> list:
        """set_inlet の velocity を境界値の指定に。スカラーなら内向き法線 × 速さ。"""
        v = torch.as_tensor(velocity, dtype=torch.float64)
        if v.numel() == 3:
            return ["uniform", [float(x) for x in v.reshape(3)]]
        if v.numel() != 1:
            raise ValueError("velocity must be a 3-vector or a scalar speed")
        pt = self.mesh.patch(patch)
        Sf = self.mesh.Sf[pt.start:pt.start + pt.size].to(torch.float64).cpu()
        n_in = -Sf / Sf.norm(dim=1, keepdim=True)  # 面積ベクトルは外向き
        U = float(v) * n_in
        if bool(((n_in - n_in[0]).abs() < 1e-9).all()):
            return ["uniform", [float(x) for x in U[0]]]
        return ["nonuniform", U.numpy()]

    def set_outlet(self, patch: str = "outlet", pressure: float = 101325.0) -> None:
        """流出口：p を固定、U・T・Y は勾配 0。"""
        self._set_bc(self.p, patch, {"type": "fixedValue", "value": ["uniform", float(pressure)]})
        for f in [self.U, self.T] + self.Y:
            self._set_bc(f, patch, {"type": "zeroGradient"})

    def set_wall(self, patch: str, temperature: float | None = None) -> None:
        """反応しない壁：U は滑りなし、T は断熱（または固定温度）、Y・p は勾配 0。"""
        self._set_bc(self.U, patch, {"type": "noSlip"})
        self._set_bc(self.p, patch, {"type": "zeroGradient"})
        tspec = {"type": "zeroGradient"} if temperature is None else {"type": "fixedValue", "value": ["uniform", float(temperature)]}
        self._set_bc(self.T, patch, tspec)
        for y in self.Y:
            self._set_bc(y, patch, {"type": "zeroGradient"})

    def set_catalytic_wall(self, patch: str, alfa_catalyst: float | None = None,
                           initial_coverages: dict | None = None, mechanism=None) -> None:
        """触媒壁：Y・T は catalyticWall（勾配 0、表面反応は壁隣接セルで解く）、U は滑りなし。

        alfa_catalyst は触媒担持量 [m²_cat/m²_geom]。上流は全触媒壁で共通だが、ここではパッチごとに変えられる
        （省略したパッチは最初に与えた値、または solverOptions の alfaCatalyst）。
        mechanism：このパッチの触媒の反応機構（Mechanism か、Cantera 互換 YAML／OpenSMOKE 前処理済みフォルダの
        パス）。省略すると主機構。気相は主機構のものを使い、触媒の機構の気相種は主機構の気相種の部分集合であること。
        initial_coverages を省略すると、その機構の最初の表面種（空きサイト）を 1 とする（上流と同じ既定）。
        """
        mech = self._catalyst_mechanism(mechanism)
        if mech.surface is None:
            raise ValueError("the mechanism has no surface phase")
        if alfa_catalyst is not None:
            if not self.pm.catalytic_walls:
                self.pm.alfa_catalyst = float(alfa_catalyst)
            self.catalyst_alfa[patch] = float(alfa_catalyst)
        self._set_bc(self.U, patch, {"type": "noSlip"})
        self._set_bc(self.p, patch, {"type": "zeroGradient"})
        self._set_bc(self.T, patch, {"type": "catalyticWall"})
        for y in self.Y:
            self._set_bc(y, patch, {"type": "catalyticWall"})
        sites = list(mech.surface.site_species_names)
        self._add_site_species(sites)
        cov = initial_coverages or {sites[0]: 1.0}
        unknown = set(cov) - set(sites)
        if unknown:
            raise KeyError(f"unknown site species {sorted(unknown)} for this catalyst")
        for k, th in enumerate(self.theta):
            self._set_bc(th, patch, {"type": "fixedValue", "value": ["uniform", float(cov.get(self.site_species[k], 0.0))]})
        if mech is self.mech:
            self.catalyst_mechanisms.pop(patch, None)
        else:
            self.catalyst_mechanisms[patch] = mech
        if patch not in self.pm.catalytic_walls:
            self.pm.catalytic_walls.append(patch)
        self._groups = None

    def set_physics(self, **kwargs) -> None:
        """``PhysicalModel`` の項目（例：homogeneous_reactions=True, energy_equation=False）を変える。"""
        for k, v in kwargs.items():
            if not hasattr(self.pm, k):
                raise AttributeError(f"unknown physical model option {k!r}")
            setattr(self.pm, k, v)

    def set_time(self, end_time: float, delta_t: float, adjust_time_step: bool = True, max_co: float = 0.1,
                 write_interval: float | None = None, max_delta_t: float = 1.0e300) -> None:
        tc = self.settings.time
        tc.end_time, tc.delta_t, tc.adjust_time_step, tc.max_co, tc.max_delta_t = (
            float(end_time), float(delta_t), bool(adjust_time_step), float(max_co), float(max_delta_t))
        tc.write_interval = float(write_interval) if write_interval is not None else float(end_time)
        self.dt = tc.delta_t

    def read_fields(self, time_dir: str | Path) -> None:
        """初期場を読む。化学種の場が無ければ ``Ydefault``、被覆率が無ければ ``thetaDefault`` を使う（上流と同じ）。"""
        m = self.mesh
        time_dir = Path(time_dir)
        self.time = float(time_dir.name)
        # OpenFOAM の Time::setControls と同じく、再開では <時刻>/uniform/time の index を引き継ぎ、時間刻みを
        # 自動調整するときは deltaT も引き継ぐ（controlDict の deltaT から増やし直さない。初期の刻みの調整もしない）
        time_file = time_dir / "uniform" / "time"
        if time_file.exists():
            _, td = read_foam_file(time_file)
            if "index" in td:
                self.time_index = int(td["index"])
            if self.settings.time.adjust_time_step and "deltaT" in td:
                self.dt = float(td["deltaT"])
        self.U = read_vol_field(time_dir / "U", m)
        self.p = read_vol_field(time_dir / "p", m)
        self.T = read_vol_field(time_dir / "T", m)
        # 上流 createFluxes.H（compressibleCreatePhi）は phi を READ_IF_PRESENT で読む。再開時は書き出された
        # 質量流束（前のステップの圧力方程式の流束）を使い、U からの補間では作り直さない
        phi_file = time_dir / "phi"
        self._phi_read = read_surface_scalar_field(phi_file, m) if phi_file.exists() else None
        self.Y: list[VolField] = []
        for name in self.species:
            f = time_dir / name
            src = f if f.exists() else time_dir / "Ydefault"
            self.Y.append(read_vol_field(src, m, name=name))
        self.theta: list[VolField] = []
        cat_patches = {m.patch(w).index for w in self.pm.catalytic_walls}
        for k, name in enumerate(self.site_species):
            f = time_dir / name
            if f.exists():
                self.theta.append(read_vol_field(f, m, name=name))
            else:
                th = read_vol_field(time_dir / "thetaDefault", m, name=name)
                if k == 0:
                    # 上流 createCatalyticFields.H：最初の表面種（空きサイト）は触媒壁で 1、その他の壁で 0
                    for i, pf in enumerate(th.boundary):
                        if pf.patch.is_empty or pf.patch.size == 0:
                            continue
                        pf.value = torch.full_like(pf.value, 1.0 if i in cat_patches else 0.0)
                self.theta.append(th)
        missing = [w for w in self.pm.catalytic_walls if str(self.Y[0].patch_field(w).type_name) != "catalyticWall"]
        if missing:
            raise ValueError(f"catalytic walls {missing} must use the catalyticWall boundary condition for species")

    def initialize(self) -> None:
        """物性・密度・質量流束の初期化と、時間刻みの初期設定（``setInitialDeltaT``）。"""
        self.schemes.validate()
        if self.settings.fv_solution.get("relaxationFactors"):
            raise NotImplementedError("fvSolution relaxationFactors is not supported; use simple_relax for SIMPLE")
        for ode in (self.settings.ode_homogeneous, self.settings.ode_heterogeneous):
            ode.validate()
        if self.pm.diffusivity_model == "lewis-numbers":
            missing = set(self.species) - set(self.pm.lewis_numbers)
            if missing:
                raise ValueError(f"missing Lewis numbers for {sorted(missing)}")
            if any(not math.isfinite(v) or v <= 0 for v in self.pm.lewis_numbers.values()):
                raise ValueError("Lewis numbers must be positive and finite")
        if self.chemistry_backend == "isat" and not (
                self.settings.isat_homogeneous.enabled or self.settings.isat_heterogeneous.enabled):
            raise ValueError("chemistry_backend='isat' requires an enabled ISAT phase")
        if self.pm.heterogeneous_reactions:
            # CFD は各ステップで Γ を初期密度に戻すため、可変サイト数なら状態を引き継げない。
            for patch in self.pm.catalytic_walls:
                mech = self.catalyst_mechanisms.get(patch, self.mech)
                kin = getattr(mech.surface, "kinetics", None)
                if kin is not None and torch.any(kin.site_change != 0):
                    raise NotImplementedError("variable site density requires HeterogeneousBatchReactor, not CFD")
        m = self.mesh
        self.topology: CatalystTopology = build_catalyst_topology(m, self.pm.catalytic_walls)
        self.update_properties()
        self.rho = self.psi * self._cellface(self.p)
        phi_read = getattr(self, "_phi_read", None)
        self.phi = phi_read if phi_read is not None else (m.Sf * self._interp_vec(self.U, self.rho)).sum(-1)
        self._phi_read = None
        self._zero_empty(self.phi)
        self.rho_old = self.rho.cells.clone()
        self.rho_old_b = self.rho.bfaces.clone()
        self.phi_old = self.phi.clone()
        tc = self.settings.time
        co = self.courant_number()
        if tc.adjust_time_step and self.time_index == 0 and co > 1e-15:
            self.dt = min(tc.max_co * self.dt / co, min(self.dt, tc.max_delta_t))
        self._next_write = self._first_write_time()
        self._initialized = True
        if self.verbose:
            print(m.summary())
            print(f"species={self.n_species} site species={len(self.site_species)} "
                  f"catalytic reactors={self.topology.n_reactors} pressure corrector={self.pressure_corrector}")

    # ================================================================== 補助
    def _solver_controls(self, name: str, final: bool) -> dict:
        sol = self.settings.fv_solution["solvers"]
        key = name + "Final" if final else name
        try:
            return dict(sol.lookup(key))
        except KeyError:
            return dict(sol.lookup(name))

    # ================================================================== 実行
    def run(self, end_time: float | None = None, write: bool = True, max_steps: int | None = None,
            callback=None, log_every: int = 1, steady_tol: float | None = None, steady_window: float | None = None,
            *, limiter_strategy: str | None | EllipsisType = ...,
            limit_ba_correction: bool | EllipsisType = ...,
            couple_surface_mass: bool | None = None, conservative_enthalpy: bool | None = None,
            on_nonconvergence: str = "warn",
            check_tolerances: CheckTolerances = DEFAULT_TOLERANCES):
        """終了時刻まで時間ステップを進める。``write`` が真なら controlDict の書き出し間隔で書く。

        steady_tol [1/s] を与えると、化学種・速度・被覆率の変化の速さ（``StepLog.monitors`` の rate_*）が
        直近 steady_window [s]（既定は 200 ステップ分の時間）の間ずっと steady_tol 未満なら、定常とみなして止める。
        止めた時刻の場は（write が真なら）書き出す。

        非定常で limiter_strategy を省略すると風上陰解法と面ごとの BA 補正を使い、整合拡散を自動で
        有効にする。ISAT など BA 非対応のときは理由を警告して fvSchemes に戻す。
        limiter_strategy=None を明示すると fvSchemes に従う。Gauss balanced の場合は limitedLinear01 1 を使う。
        "balanced" は BA を必須とする。生成時に明示した consistent_diffusion はどちらでも優先する。
        BA は定常と同じ風上組成の制限を使う。
        さらに BA の対流補正の流出量は、時間ステップの初めの質量までに制限する。
        limit_ba_correction=False でこの流出制限だけを外せる。拡散や反応を含む場合は負値に注意。
        couple_surface_mass=None は表面反応の気相質量変化を連続式へ渡せるときだけ有効にする。
        表面反応がなければ無効。ISAT や複数触媒など非対応のときは理由ごとに一度警告して無効にする。
        True は非対応の設定を拒否し、False は常に無効にする。
        いずれもこの run だけに適用する。step にも同じキーワードを指定できる。

        mode="steady" の解法では ``run_steady`` を呼ぶ（steady_tol は流れの定常判定に使う）。
        conservative_enthalpy は定常専用で、None は温度式の形を自動で選ぶ。
        on_nonconvergence="raise" なら未収束時に結果を保持した NonConvergenceError を送出する。
        """
        validate_policy(on_nonconvergence, check_tolerances)
        if self.mode == "steady":
            if couple_surface_mass or (limit_ba_correction is not ... and limit_ba_correction):
                raise ValueError("couple_surface_mass and limit_ba_correction are transient only")
            options = {} if limiter_strategy is ... else {"limiter_strategy": limiter_strategy}
            if conservative_enthalpy is not None:
                options["conservative_enthalpy"] = conservative_enthalpy
            return self.run_steady(end_time=end_time, write=write, flow_tol=steady_tol or 0.1,
                                   flow_window=steady_window, callback=callback, log_every=log_every,
                                   max_steps=max_steps, on_nonconvergence=on_nonconvergence,
                                   check_tolerances=check_tolerances, **options)
        if conservative_enthalpy is not None:
            raise ValueError("conservative_enthalpy is steady only")
        if not getattr(self, "_initialized", True):
            self.initialize()
        with self._transient_scope(limiter_strategy, limit_ba_correction, couple_surface_mass) as options:
            self.convergence = Convergence("transient")
            stage = self.convergence.start("transient")
            previous = self._march(stage, end_time, write, max_steps, callback, log_every, steady_tol,
                                   steady_window, **options)
            return self._finish(on_nonconvergence, check_tolerances, previous)

    def _march(self, stage, end_time, write, max_steps, callback, log_every, steady_tol, steady_window,
               **step_options):
        end = self.settings.time.end_time if end_time is None else end_time
        previous = None
        if steady_tol is not None:
            stage.tolerances = dict.fromkeys(self._steady_keys, steady_tol)
        n = 0
        t_start = _time.perf_counter()
        while self.time < end - 1e-12 * max(1.0, abs(end)):
            previous = gas_state(self)
            log = self._advance(stage, **step_options)
            if log is None:
                return None
            n += 1
            if self.verbose and (n % log_every == 0):
                tim = " ".join(f"{k}={v:.3f}s" for k, v in log.timings.items())
                res = " ".join(
                    f"{k}={(max(v) if isinstance(v, list) else v):.2e}" for k, v in log.residuals.items()
                )
                print(f"Time = {self.time:.6g}  dt={self.dt:.3e}  Co={log.courant:.3f}  {res}  "
                      f"cont={log.continuity[1]:.2e}  {tim}  wall={_time.perf_counter() - t_start:.1f}s")
                # C++ 版（UEqn.H・catalyticPimpleFOAM.C）と同じ形の行（ログを読むスクリプトのため）
                print(self.velocity_range_line())
                print(f"ExecutionTime = {_time.process_time():.6g} s  "
                      f"ClockTime = {round(_time.perf_counter() - t_start)} s", flush=True)  # ログを監視するスクリプト用
            if write and self.write_now:
                self.write()
            if callback is not None:
                callback(self)
            if stage.interrupted:
                stage.stop("interrupted", False)
                break
            reached = steady_tol is not None and self.is_steady(
                steady_tol, steady_window or 200 * float(self.dt), self._steady_keys)
            if max_steps is not None and n >= max_steps:
                stage.stop("tolerance" if reached else "max_steps", reached or steady_tol is None)
                break
            if reached:
                stage.stop("tolerance", True)
                if self.verbose:
                    print(f"steady state reached at Time = {self.time:.6g} (rates < {steady_tol:g} 1/s)")
                if write and not self.write_now:
                    self.write()
                break
        else:
            stage.stop("end_time", steady_tol is None)
        return previous

    def _finish(self, policy, tolerances, previous=None):
        result = self.result()
        inspect_result(result, tolerances, previous)
        if not result.converged and policy == "raise":
            raise NonConvergenceError(result)
        if not result.converged or result.convergence.converged_with_warnings:
            warnings.warn(str(result), stacklevel=3)
        return result

    def velocity_range_line(self) -> str:
        """C++ 版の UEqn.H と同じ ``" Umin: (x y z) Umax: (x y z)"``（成分ごとの最小・最大、セルの値）。"""
        u = self.U.internal
        lo = " ".join(f"{float(v):.6g}" for v in u.min(dim=0).values)
        hi = " ".join(f"{float(v):.6g}" for v in u.max(dim=0).values)
        return f" Umin: ({lo}) Umax: ({hi})"

    def _coupling_pseudo_dt(self, fraction: float, maximum: float) -> float | None:
        """更新後の流れから、領域の気相質量を境界の総流出量で入れ替える時間の指定割合を求める。"""
        m = self.mesh
        outflow = self.phi[m.n_internal_faces:].clamp_min(0).sum()
        if float(outflow) == 0:
            return None
        residence = float((self.rho.cells * m.V).sum() / outflow)
        return min(fraction * residence, maximum)

    def run_steady(self, end_time: float | None = None, write: bool = True, flow_tol: float = 0.1,
                   flow_window: float | None = None, flow_max_co: float | None = 0.5, callback=None,
                   log_every: int = 1, max_steps: int | None = None, coupling_cycles: int = 3,
                   coupling_tol: float = 1e-2, coupling_flow_tol: float = 1e-2, coupling_flow_steps: int = 2000,
                   flow_solver: str | None = None, simple_tol: float | None = None, simple_iterations: int = 5000,
                   simple_consistent: bool = True, simple_relax: tuple = (None, None),
                   simple_linear_gradients: bool = True, reuse_gradients: bool = True, *,
                   simple_linear_tol: float | None = None, limiter_strategy: str | None = None,
                   diffusion_damping: float | None = None, squared_steady_ser: bool | None = None,
                   conservative_enthalpy: bool | None = None,
                   coupling_residence_fraction: float | None = None, on_nonconvergence: str = "warn",
                   check_tolerances: CheckTolerances = DEFAULT_TOLERANCES, **steady_options):
        """反応を止めて流れを求め、その流れを固定して化学種と被覆率の定常解を ``solve_steady`` で求める。
        既定では SIMPLEC を使う。flow_solver="transient" で流れを非定常計算で求める。

        各段と終了時点検の結果は Result.convergence を参照。未収束なら既定で警告を出し、
        on_nonconvergence="raise" なら書き出し後に NonConvergenceError を送出する。

        flow_solver、simple_tol、simple_linear_tol、limiter_strategy、diffusion_damping、
        squared_steady_ser の None は既定表から決める。simple_linear_tol は SIMPLE の各段だけ
        fvSolution の p と U の tolerance の上限を指定する。元の値が厳しければ維持する。
        終了時は呼び出し前の mode と自動設定に戻る。

        conservative_enthalpy=None（既定）はエネルギー式、拡散熱輸送、consistent_diffusion が有効で
        limiter_strategy が "balanced" のときだけ全エンタルピーの保存式を使う。True は条件を満たさなければ
        ValueError、False は従来の温度式。全定常化学段で同じ形を使い、各反復の monitors に記録する。
        flow_solver="transient" の初期流れは物理時間を進めるため、非定常の温度式を使う。

        flow_solver="simple"：流れの段階と連成の流れを、時間を進める代わりに SIMPLE（``simple_step``、
        simple_consistent=True で SIMPLEC、緩和係数は simple_relax = (U, p)）で解く。組成と温度は止めたまま
        （流れの段階では初期場の組成と温度のまま。反応しない組成を入口から流し込む段階は無く、化学の段階が
        輸送ごと解く）。U と p の初期残差が simple_tol 未満で、線形解も収束するまで最大 simple_iterations 回。
        SIMPLE と SIMPLEC では grad(U)・grad(p) に Gauss linear を使う。従来どおり fvSchemes の勾配指定を
        使うには simple_linear_gradients=False。対流項、化学の段階、非定常計算のスキームは変えない。
        既定で、同じ SIMPLE 反復内の Gauss linear 勾配・非直交補正を使い回し（reuse_gradients。結果はビット単位で
        同じ）、被覆率の積分中は気相で決まる速度定数を作り直さない（solve_steady の reuse_rates。丸め誤差の範囲で同じ）。
        CUDA では化学種をまとめて解く行列積に Triton を使う（fvSolution の Yi・YiFinal に batchedMatvec torch;
        で PyTorch。加算順が違うので反復数が変わり得る。solve_ldu_batched を参照）。
        被覆率は既定で、定常方程式を Newton 法で直接解く（solve_steady の coverage_method="newton"。各呼び出しの
        最初の反復と、Newton 法で解けないセル・1 回で newton_max_change より大きく動いたセルは Radau で積分する。
        coverage_method="radau" で全セル Radau）。化学の段階では、化学種をまとめて解く BiCGStab から初期残差が
        収束判定を満たす化学種を外す（fvSolution の Yi・YiFinal に batchedSystems all; で全化学種を反復する。
        非定常の時間ステップの既定は all のまま）。

        flow_tol [1/s]：流れの段階を止める速度の変化の速さ rate_U（``is_steady``。組成は次の段階で解くので見ない。
        PIMPLE の線形ソルバーの許容誤差の分だけ毎ステップ揺れるので、1e-2 程度より小さくはならないことがある）。
        end_time（既定はケースの endTime）までに定常にならなければ、そこで流れの段階を打ち切って化学の段階に
        進む（警告を出す。上流の case は endTime 0.5 s で、流れの段階は 0.5 s では定常にならず 0.69 s 程度かかる。
        その後の連成で流れは解き直すので答えはほぼ変わらないが、end_time を大きくすると警告は出ない）。
        flow_max_co：流れの段階の最大クーラン数（反応を解かないので大きくてよい。None ならケースの maxCo）。
        max_steps：流れの段階の最大ステップ数。反応が無い（表面反応の触媒壁も気相反応も無い）ときは流れの段階
        だけで終わる。流れの段階では表面反応も気相反応も止める（エネルギー式は解く）。

        coupling_residence_fraction（試験用）：正の有限値を指定すると、流れを解き直した後の化学段だけ、
        初期疑似時間刻みを指定割合 × ΣρV / Σ境界 max(φ,0) とする（上限 max_pseudo_dt）。
        初段、未指定時、流出ゼロの段では従来どおり pseudo_dt の指定または自動設定を使う。
        例：limiter_strategy="balanced", coupling_residence_fraction=0.05。以後の刻み制御は同じ。

        反応で組成（密度）が変わると流れも少し変わるので、化学の定常解の後に「組成を止めた流れの時間ステップ
        （``flow_step``、流れが定常になるまで）→ 化学の定常解」を、組成の変化（化学種ごとの体積重みの相対 L2。
        最大値は制限関数の切り替わる数セルで下がらない）が coupling_tol 未満になるまで最大 coupling_cycles 回
        繰り返す（0 なら流れを止めたまま）。変化は制限関数の切り替わりで 5e-3 程度より下がらないので、既定の
        1e-2 ではふつう 1 回で終わる（case で転化率は 5 回のときと 3e-4 の差）。エネルギー式が on のときは
        温度の変化（温度上昇に対する相対 L2）も見る。連成の流れは、速度の変化の速さの体積重み L2（rate_U_l2）が
        coupling_flow_tol [1/s] を窓の間下回るまで。1 回あたり coupling_flow_steps ステップまで（超えたら警告して、
        そのときの流れで化学の定常解に進む）。温度を止めた流れは、状態によって揺れが残って定常にならないことが
        ある（case のエネルギー式ありの 2 回目の連成：出口側の高温の壁の近くで rate_U_l2 が 0.1 1/s 程度で続く。
        非定常計算の流れの上で温度と組成を止めて流すと定常になる）。そのときも化学の答えは変わらない
        （`case` のエネルギー式あり：連成の後 X_H2 0.03622、非定常計算の流れの上で解いた化学の定常解 0.03624）。
        """
        validate_policy(on_nonconvergence, check_tolerances)
        if coupling_residence_fraction is not None and not 0 < coupling_residence_fraction < math.inf:
            raise ValueError("coupling_residence_fraction must be finite and positive")
        from .steady import _limiter_options, _resolve_enthalpy

        active = defaults._ACTIVE
        if flow_solver is None:
            flow_solver = active.flow_solver
        if simple_tol is None:
            simple_tol = active.simple_tol
        if simple_linear_tol is None:
            simple_linear_tol = active.simple_linear_tol
        if simple_linear_tol is not None and not 0 < simple_linear_tol < math.inf:
            raise ValueError("simple_linear_tol must be finite and positive")
        if flow_solver not in ("transient", "simple"):
            raise ValueError("flow_solver must be 'transient' or 'simple'")
        simple = flow_solver == "simple"
        limiter_strategy, diffusion_damping, squared_steady_ser = _limiter_options(
            limiter_strategy, diffusion_damping, squared_steady_ser)
        steady_options.update(limiter_strategy=limiter_strategy, diffusion_damping=diffusion_damping,
                              squared_steady_ser=squared_steady_ser)

        with _overrides.steady_scope(self, limiter_strategy):
            steady_options["conservative_enthalpy"] = _resolve_enthalpy(
                self, limiter_strategy, conservative_enthalpy)
            if not getattr(self, "_initialized", True):
                self.initialize()
            report = self.convergence = Convergence("steady")

            def simple_flow(label, cycle=0):
                stage = report.start("simple", cycle, U=simple_tol, p=simple_tol)
                with _overrides.simple_scope(self, simple_linear_tol, simple_linear_gradients, first=cycle == 0):
                    return self._simple_flow(simple_tol, simple_iterations, simple_consistent, simple_relax[0],
                                             simple_relax[1], label, linear_gradients=simple_linear_gradients,
                                             reuse_gradients=reuse_gradients, stage=stage)

            het = self.pm.heterogeneous_reactions
            hom = self.pm.homogeneous_reactions
            tc = self.settings.time
            max_co = tc.max_co
            self.mode = "transient"
            try:
                # 反応を止める（反応器は pm の値で作ってキャッシュするので、ここでは作らない：chemistry() を呼ばない）
                self.pm.heterogeneous_reactions = False
                self.pm.homogeneous_reactions = False
                if flow_max_co is not None:
                    tc.max_co = max(max_co, flow_max_co)
                self._steady_keys = ("rate_U",)
                n0 = len(self.history)
                if simple:
                    n = simple_flow("flow stage")
                    if self.verbose:
                        print(f"flow stage: {n} SIMPLE iterations")
                else:
                    stage = report.start("flow")
                    self._march(stage, end_time, False, max_steps, callback, log_every, flow_tol, flow_window)
                    if self.verbose:
                        print(f"flow stage: {len(self.history) - n0} steps to Time = {self.time:.6g}")
            finally:
                self.pm.heterogeneous_reactions = het
                self.pm.homogeneous_reactions = hom
                tc.max_co = max_co
                self._steady_keys = ("rate_Y", "rate_U", "rate_theta")
                self.mode = "steady"
            if ((het and self.pm.catalytic_walls) or hom) and not report.stages[-1].interrupted:
                logs = list(self.solve_steady(_stage=report.start("chemistry"), **steady_options))
                coupling = Stage("coupling", tolerances={"change": coupling_tol})
                window = flow_window or 200 * float(self.dt)
                max_co = tc.max_co
                try:
                    if flow_max_co is not None:
                        tc.max_co = max(max_co, flow_max_co)
                    for cycle in range(coupling_cycles):
                        if report.stages[-1].interrupted:
                            break
                        before = self._Y_matrix().clone()
                        T_before = self.T.internal.clone()
                        n0 = len(self.history)
                        if simple:
                            simple_flow(f"coupling cycle {cycle + 1}", cycle + 1)
                        else:
                            stage = report.start("coupling_flow", cycle + 1, rate_U_l2=coupling_flow_tol)
                            while not self.is_steady(coupling_flow_tol, window, ("rate_U_l2",), start=n0):
                                log = self.flow_step()
                                stage.observe(log)
                                n = len(self.history) - n0
                                if self.verbose and n % 500 == 0:
                                    print(f"  coupling flow step {n}: Time = {self.time:.6g} "
                                          f"rate_U = {log.monitors.get('rate_U', 0.0):.3e} "
                                          f"rate_U_l2 = {log.monitors.get('rate_U_l2', 0.0):.3e} 1/s")
                                if n >= coupling_flow_steps or stage.interrupted:
                                    break
                            ok = self.is_steady(coupling_flow_tol, window, ("rate_U_l2",), start=n0)
                            stage.stop("tolerance" if ok else "coupling_flow_steps", ok)
                        if report.stages[-1].interrupted:
                            break
                        options = steady_options
                        if coupling_residence_fraction is not None:
                            dtau = self._coupling_pseudo_dt(coupling_residence_fraction,
                                                           steady_options.get("max_pseudo_dt", 1e3))
                            if dtau is not None:
                                options = {**steady_options, "pseudo_dt": dtau}
                        logs += self.solve_steady(_stage=report.start("chemistry", cycle + 1), **options)
                        if report.stages[-1].interrupted:
                            break
                        after = self._Y_matrix()
                        V = self.mesh.V[:, None]
                        norm = torch.sqrt((V * after**2).sum(dim=0))
                        sig = after.abs().amax(dim=0) >= 1e-6
                        relative = torch.sqrt((V * (after - before) ** 2).sum(dim=0))[sig] / norm[sig]
                        change = float(relative.max()) if relative.numel() else math.nan
                        changes = {"Y": change}
                        if self.pm.energy_equation:  # 温度は上昇分（最低温度からの差）に対する相対 L2（1 K 未満は 1 K）
                            T = self.T.internal
                            rise = torch.sqrt((V[:, 0] * (T - T.min()) ** 2).sum()).clamp(
                                min=float(torch.sqrt(V.sum())))
                            changes["T"] = float(torch.sqrt((V[:, 0] * (T - T_before) ** 2).sum()) / rise)
                            change = max(change, changes["T"])
                        coupling.iterations = cycle + 1
                        coupling.residuals = {**changes, "change": change}
                        if not all(map(math.isfinite, changes.values())):
                            coupling.fail("nonfinite")
                            break
                        if self.verbose:
                            print(f"flow-chemistry coupling {cycle + 1}: {len(self.history) - n0} flow "
                                  f"{'iterations' if simple else 'steps'}, "
                                  f"composition change {change:.2e}")
                        if change < coupling_tol:
                            coupling.stop("tolerance", True)
                            break
                    else:
                        if coupling_cycles > 0:
                            coupling.stop("coupling_cycles", False)
                finally:
                    tc.max_co = max_co
                if coupling.iterations:
                    if not coupling.stop_reason:
                        coupling.stop("interrupted", False)
                    report.stages.append(coupling)
                self.steady_history = logs
            if write:
                self.write()
            return self._finish(on_nonconvergence, check_tolerances)

    def solve_steady(self, *, conservative_enthalpy: bool | None = None, _stage=None, on_nonconvergence="warn",
                     check_tolerances: CheckTolerances = DEFAULT_TOLERANCES, **options) -> list:
        """流れを止めて化学種・温度・被覆率の定常解を求める（``steady.solve_steady`` の引数を渡す）。

        conservative_enthalpy=None は現在の整合拡散、拡散熱輸送、エネルギー式が有効で
        "balanced" のときに保存形。True は保存形を必須とし、False は従来の温度式を使う。
        """
        from .steady import solve_steady

        options["conservative_enthalpy"] = conservative_enthalpy
        if _stage is not None:
            return solve_steady(self, _stage=_stage, **options)
        validate_policy(on_nonconvergence, check_tolerances)
        self.convergence = Convergence("steady")
        logs = solve_steady(self, _stage=self.convergence.start("chemistry"), **options)
        self._finish(on_nonconvergence, check_tolerances)
        return logs

    def result(self):
        """現在の状態を解析用の ``Result`` として返す。"""
        from .result import Result

        return Result(self)

    # ================================================================== 書き出し
    def time_name(self, t: float | None = None) -> str:
        t = self.time if t is None else t
        prec = self.settings.time.time_precision
        s = f"{t:.{prec}g}"
        return s

    def _write_cellface(self, tdir: Path, loc: str, name: str, values: CellFace, dims: Dimensions) -> None:
        field_ = uniform_field(name, self.mesh, 0.0)
        field_.internal = values.cells.clone()
        for pf in field_.boundary:
            if pf.patch.size and not pf.patch.is_empty:
                s = pf.patch.start - self.mesh.n_internal_faces
                pf.value = values.bfaces[s : s + pf.patch.size].clone()
        field_.dimensions = dims
        field_.write(tdir, loc)

    def _mixture_cellfaces(self) -> tuple:
        """今の T・p・Y からセルと境界面の平均分子量 [kg/kmol] と全濃度 [kmol/m³]。"""
        nc = self.mesh.n_cells
        T = torch.cat([self.T.internal, self._fill_empty(self.T.boundary_face_values(), self.T.internal)])
        p = torch.cat([self.p.internal, self._fill_empty(self.p.boundary_face_values(), self.p.internal)])
        Y = torch.cat([self._Y_matrix(), self._Y_bfaces()], dim=0)
        _, mw_mix = self.gas.mole_fractions_from_mass(Y)
        c_tot = p / (R_GAS * T)
        return CellFace(mw_mix[:nc], mw_mix[nc:]), CellFace(c_tot[:nc], c_tot[nc:])

    def write(self, directory: str | Path | None = None) -> Path:
        """OpenFOAM 形式で現在時刻のディレクトリに書く（ParaView の OpenFOAM リーダーで開ける）。"""
        base = Path(directory) if directory is not None else self.output_dir
        tdir = base / self.time_name()
        tdir.mkdir(parents=True, exist_ok=True)
        loc = tdir.name
        self.U.write(tdir, loc)
        self.p.write(tdir, loc)
        self.T.write(tdir, loc)
        for y in self.Y:
            y.write(tdir, loc)
        for th in self.theta:
            th.write(tdir, loc)
        self._write_cellface(tdir, loc, "rho", self.rho, Dimensions([1, -3, 0, 0, 0, 0, 0]))
        # C++ 版と同じく平均分子量 [kg/kmol] と全濃度 p/(RT) [kmol/m³] も書く（後処理のスクリプトが読む）
        mw_mix, c_tot = self._mixture_cellfaces()
        self._write_cellface(tdir, loc, "gas::MW", mw_mix, Dimensions([1, 0, 0, 0, -1, 0, 0]))
        self._write_cellface(tdir, loc, "gas::cTot", c_tot, Dimensions([0, -3, 0, 0, 1, 0, 0]))
        write_surface_scalar_field(tdir / "phi", self.mesh, self.phi, Dimensions([1, 0, -1, 0, 0, 0, 0]), location=loc)
        u = FoamDict()
        u["value"] = self.time
        u["name"] = f'"{self.time_name()}"'
        u["index"] = self.time_index
        u["deltaT"] = self.dt
        write_foam_file(tdir / "uniform" / "time", "dictionary", "time", u, location=f"{loc}/uniform")
        if self.verbose:
            print(f"  wrote {tdir}")
        return tdir


def _make_field(name: str, mesh: FvMesh, value, specs: dict, dimensions: Dimensions | None = None) -> VolField:
    """一様値の場を、パッチごとの境界条件の指定 specs（{パッチ名: dict}）で作る。"""
    from pyopenfoam.fields import make_patch_field

    v = torch.as_tensor(value, dtype=mesh.dtype, device=mesh.device)
    internal = v.reshape(1, -1).repeat(mesh.n_cells, 1) if v.dim() else torch.full((mesh.n_cells,), float(v), dtype=mesh.dtype, device=mesh.device)
    ncmpt = 1 if internal.dim() == 1 else internal.shape[1]
    boundary = [make_patch_field(p, mesh, ncmpt, specs[p.name]) for p in mesh.patches]
    f = VolField(name, mesh, internal, boundary, dimensions)
    f.correct_boundary_conditions()
    return f


def chemkin_input_for(kinetics_folder: str | Path) -> Path | None:
    """kinetics フォルダを出力先とする前処理器の入力（隣の ``input.dic``）。なければ None。"""
    folder = Path(kinetics_folder)
    dic = folder.parent / "input.dic"
    if not dic.is_file():
        return None
    from pyopensmoke.chemkin import read_input_dic

    files = read_input_dic(dic)
    if files.output is not None and files.output.resolve() != folder.resolve():
        return None
    return dic


def load_case_mechanism(kinetics_folder: str | Path, source: str = "auto", verbose: bool = True):
    """ケースの反応機構を読む。

    source：``"chemkin"`` は隣の input.dic が指す CHEMKIN ファイル、``"opensmoke"`` は前処理器の出力フォルダ
    （kinetics.xml）、``"auto"`` は input.dic があれば CHEMKIN、なければ出力フォルダ。
    CHEMKIN の読み込みに失敗した場合、古い可能性のある XML は使わない。
    """
    from pyopensmoke import Mechanism

    if source not in ("auto", "chemkin", "opensmoke"):
        raise ValueError(f"mechanism source {source!r}: auto, chemkin or opensmoke")
    folder = Path(kinetics_folder)
    dic = chemkin_input_for(folder) if source != "opensmoke" else None
    if source == "chemkin" and dic is None:
        raise FileNotFoundError(f"no input.dic next to {folder} (with @Output pointing to it)")
    if dic is not None:
        mech = Mechanism.from_input_dic(dic)
        if verbose:
            print(f"mechanism: CHEMKIN files of {dic}")
        return mech
    if verbose:
        print(f"mechanism: preprocessed folder {folder}")
    return Mechanism.from_opensmoke(folder)


def _time_dir(case_dir: Path, t) -> Path:
    if isinstance(t, str):
        return case_dir / t
    # 数値なら一致するディレクトリを探す
    for d in case_dir.iterdir():
        if d.is_dir():
            try:
                if abs(float(d.name) - float(t)) < 1e-12:
                    return d
            except ValueError:
                continue
    raise FileNotFoundError(f"time directory {t} not found in {case_dir}")
