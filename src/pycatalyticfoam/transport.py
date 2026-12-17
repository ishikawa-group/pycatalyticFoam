"""セルと境界面の物性、化学種とエネルギーの輸送。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import VolField
from pyopenfoam.matrix import FvMatrix
from pyopenfoam.mesh import FvMesh
from pyopenfoam.schemes import limited_linear_limiter, upwind_weights
from pyopenfoam.solvers import ldu_matvec

from . import _overrides, _speed
from ._deferred import correction_coefficient, defer_correction, steady_residual
from ._diffusion import FaceDiffusion, TransientDiffusion
from ._species_limiter import species_weights, transient_correction
from .transient import StepLog

R_GAS = 8314.4621  # J/(kmol K)（OpenSMOKE++ PhysicalConstants::R_J_kmol）


@dataclass
class CellFace:
    """セル値 (C[,k]) と全境界面の値 (Fb[,k]) の組（OpenFOAM の calculated 場に相当）。"""

    cells: torch.Tensor
    bfaces: torch.Tensor

    def face(self, mesh: FvMesh, w: torch.Tensor | None = None) -> torch.Tensor:
        return fvc.interpolate_cells(mesh, self.cells, self.bfaces, w)

    def __mul__(self, other: CellFace) -> CellFace:
        return CellFace(self.cells * other.cells, self.bfaces * other.bfaces)


class _TransportMixin:
    # ================================================================== 補助
    def _cellface(self, vf: VolField) -> CellFace:
        b = vf.boundary_face_values()
        return CellFace(vf.internal, self._fill_empty(b, vf.internal))

    def _fill_empty(self, b: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
        """empty 面の値をセル値で埋める（物性計算で 0 による NaN を避けるため。値自体は使わない）。"""
        m = self.mesh
        ni = m.n_internal_faces
        out = b.clone()
        for p in m.patches:
            if p.is_empty and p.size:
                out[p.start - ni : p.start - ni + p.size] = cells[p.face_cells]
        return out

    def _zero_empty(self, f: torch.Tensor) -> None:
        m = self.mesh
        for p in m.patches:
            if p.is_empty and p.size:
                f[p.slice] = 0.0

    def _interp_vec(self, U: VolField, rho: CellFace) -> torch.Tensor:
        """linearInterpolate(ρU)（面の ρU）。"""
        m = self.mesh
        rhoU_c = rho.cells[:, None] * U.internal
        rhoU_b = rho.bfaces[:, None] * U.boundary_face_values()
        return fvc.interpolate_cells(m, rhoU_c, rhoU_b)

    def _Y_matrix(self) -> torch.Tensor:
        return torch.stack([y.internal for y in self.Y], dim=1)

    def _Y_bfaces(self) -> torch.Tensor:
        return torch.stack([self._fill_empty(y.boundary_face_values(), y.internal) for y in self.Y], dim=1)

    # ================================================================== 物性
    def update_properties(self) -> None:
        """``properties.H``：セルと境界面で ψ, μ, D_i（, λ, c_p, h_i）を計算する。"""
        m = self.mesh
        nb = m.n_faces - m.n_internal_faces
        T = torch.cat([self.T.internal, self._fill_empty(self.T.boundary_face_values(), self.T.internal)])
        p = torch.cat([self.p.internal, self._fill_empty(self.p.boundary_face_values(), self.p.internal)])
        Y = torch.cat([self._Y_matrix(), self._Y_bfaces()], dim=0)
        X, mw_mix = self.gas.mole_fractions_from_mass(Y)
        psi = mw_mix / (R_GAS * T)
        iso = getattr(self, "_isothermal_cache", None)
        nc = m.n_cells

        def split(x):
            return CellFace(x[:nc], x[nc:])

        self.psi = split(psi)
        if iso is None:
            self.mu = split(self.gas.viscosity(T, X))
        else:
            # 流れの固定中は使わない。最後に呼んだときの組成を使い、μ の更新時点を保つ。
            iso["last"] = T, X
        self.mw_mix = split(mw_mix)
        need_thermal = self.pm.energy_equation or self.pm.diffusivity_model == "lewis-numbers"
        if need_thermal:
            lam = self.gas.conductivity(T, X)
            cp = self.gas.cp_mass(T, X)
            self.lam = split(lam)
            self.cp = split(cp)
            if self.pm.energy_equation and self.pm.mass_diffusion_in_energy_equation:
                self.h_species = split(self.gas.h_species_mass(T))
        if self.pm.diffusivity_model == "multi-component":
            if iso is None:
                D = self.gas.mixture_diffusion(T, p, X)
            else:
                fits = self.gas._require_transport()
                if (iso.get("fits") is not fits or not torch.equal(T, iso["T"])
                        or not torch.equal(p, iso["p"])):
                    iso.update(fits=fits, T=T, p=p, inverse=fits._inverse_binary_diffusion(T, p))
                D = fits._mixture_from_inverse(X, iso["inverse"])
        elif self.pm.diffusivity_model == "lewis-numbers":
            le = torch.tensor([self.pm.lewis_numbers.get(s, 1.0) for s in self.species], dtype=m.dtype, device=m.device)
            coeff = lam / (p * psi) / cp  # λ/(ρ c_p)
            D = coeff[:, None] / le[None, :]
        else:
            raise ValueError(f"unknown diffusivity_model {self.pm.diffusivity_model!r}")
        self.Dmix = split(D)
        if self.pm.soret_effect:
            raise NotImplementedError("soretEffect on is not supported yet")
        assert self.Dmix.bfaces.shape[0] == nb

    def _finish_isothermal(self):
        cache = self._isothermal_cache
        self._isothermal_cache = None
        if cache and "last" in cache:
            T, X = cache["last"]
            cache.clear()
            mu = self.gas.viscosity(T, X)
            nc = self.mesh.n_cells
            self.mu = CellFace(mu[:nc], mu[nc:])

    # ================================================================== 化学種
    def _grad_weights(self, key: str) -> torch.Tensor | None:
        spec = self.schemes.grad(key)
        if spec.name == "linear":
            return None
        if spec.name == "upwind":
            return upwind_weights(self.mesh, self.phi)
        raise NotImplementedError(f"gradient interpolation {spec.name} not supported")

    def _limited_weights(self, spec, flux: torch.Tensor, fields: list[VolField], grads: list[torch.Tensor]) -> torch.Tensor:
        """limitedLinear(01) の重み。fields が複数なら多変数（limiter の最小値）。"""
        m = self.mesh
        ni = m.n_internal_faces
        lim = None
        for f, g in zip(fields, grads):
            l = limited_linear_limiter(m, flux, f.internal, g, spec.coeff, spec.name == "limitedLinear01")
            lim = l if lim is None else torch.minimum(lim, l)
        w_up = upwind_weights(m, flux)
        w = torch.ones(m.n_faces, dtype=m.dtype, device=m.device)
        w[:ni] = lim * m.weights[:ni] + (1.0 - lim) * w_up[:ni]
        return w

    def _conv_weights(self, key: str, flux: torch.Tensor, fields: list[VolField], grads: list[torch.Tensor]):
        if self._frozen_weights is not None:  # 定常解法：制限関数の重みを固定する（steady.py）
            k = (key, tuple(f.name for f in fields))
            if k not in self._frozen_weights:
                self._frozen_weights[k] = self._conv_weights_now(key, flux, fields, grads)
            return self._frozen_weights[k]
        return self._conv_weights_now(key, flux, fields, grads)

    def _conv_weights_now(self, key: str, flux: torch.Tensor, fields: list[VolField], grads: list[torch.Tensor]):
        spec = self.schemes.div(key)
        if spec.name == "balanced":
            # BA は solve_species の species_weights で組む。ここは BA を使わない解法だけ。
            spec = _overrides.unbalanced_scheme(self)
        if spec.name == "linear":
            return self.mesh.weights
        if spec.name == "upwind":
            return upwind_weights(self.mesh, flux)
        if spec.name in ("limitedLinear", "limitedLinear01"):
            if len(grads) != len(fields) or any(f.internal.ndim != 1 for f in fields):
                raise NotImplementedError(f"{key}: {spec.name} requires scalar fields and their gradients")
            return self._limited_weights(spec, flux, fields, grads)
        raise NotImplementedError(spec.name)

    def _zero_steady_species(self) -> set[int]:
        """現在値＝旧値＝0 で右辺も厳密に 0 の種。勾配・流入の指定も毎回確認する。"""
        source, slope = self._species_source
        nonzero = (self._Y_matrix() != 0).any(0) | (self._Y_bfaces() != 0).any(0)
        nonzero |= (source != 0).any(0) | ~torch.isfinite(slope).all(0)
        for i, y in enumerate(self.Y):
            if y.old is None:
                nonzero[i] = True
                continue
            nonzero[i] |= (y.old.internal != 0).any()
            for pf in y.boundary:
                if pf.type_name in ("fixedGradient", "zeroGradient", "catalyticWall"):
                    nonzero[i] |= (pf.gradient != 0).any()
                elif pf.type_name == "inletOutlet":
                    nonzero[i] |= (pf.inlet_value != 0).any()
                elif pf.type_name not in ("empty", "fixedValue", "calculated"):
                    nonzero[i] = True
        return {i for i, nz in enumerate(nonzero.tolist()) if not nz}

    def solve_species(self, final: bool, log: StepLog, *, deferred: bool = False,
                      species_limiter: str | None = None, diffusion_damping: float = 0.0,
                      limit_ba_correction: bool = False, steady_ba_limit: bool = False,
                      conservative_enthalpy: bool = False) -> torch.Tensor | None:
        """``fluxes.H`` + ``YEqn.H``。"""
        m = self.mesh
        rhoD = CellFace(self.rho.cells[:, None] * self.Dmix.cells, self.rho.bfaces[:, None] * self.Dmix.bfaces)
        # 固定した主対流の共通行列だけを共有する。BA の種別の重み・増分には使わない。
        cache = (getattr(self, "_transport_cache", None)
                 if self._frozen_weights is not None and not deferred and species_limiter is None else None)
        gamma = []  # ρD は毎反復変わる。この呼び出しをまたいで持ち越さない。
        w_grad = self._grad_weights("grad(Yi)")
        grads = []
        J = []
        for i, y in enumerate(self.Y):
            g = fvc.grad(y, w_grad)
            grads.append(g)
            if self.consistent_diffusion:
                continue
            gf = fvc.interpolate(g)  # (F,3)
            rhoD_f = fvc.interpolate_cells(m, -rhoD.cells[:, i], -rhoD.bfaces[:, i])
            if cache is not None:
                gamma.append(-rhoD_f)
            J.append(rhoD_f * (gf * m.Sf).sum(-1))
        grad_int = [g.internal for g in grads]
        faces = transient = None
        if self.consistent_diffusion:
            faces = FaceDiffusion(self, rhoD, grad_int)
            Jc, self.J = faces.Jc, faces.flux
            if self._species_source is None and not deferred:
                transient = TransientDiffusion(faces, self.Y)
        else:
            Jc = -sum(J)
            self._zero_empty(Jc)
            self.J = [Ji + Jc * fvc.interpolate(y) for Ji, y in zip(J, self.Y)]
        self.Jc = Jc
        correction = None
        if species_limiter is None:
            w_mv = self._conv_weights("div(phi,Yi_h)", self.phi, self.Y, grad_int)
        else:
            w_mv = species_weights(m, self.phi, self.Y, grad_int, species_limiter,
                                   steady=deferred or steady_ba_limit)
            if not deferred:
                # 定常の deferred は疑似時間・定常残差・拡散の組み方も変える。ここでは主対流だけ。
                w_mv, correction = transient_correction(
                    m, self.phi, self.Y, w_mv, self.rho_old, self.dt, limit=limit_ba_correction
                )
        # Y を解き直す前の、残差評価と同一の反復点で計算する。
        convection = self._enthalpy_convection(w_mv) if conservative_enthalpy else None
        if cache is not None and (cache.get("weights") is not w_mv or cache.get("phi") is not self.phi):
            cache.update(weights=w_mv, phi=self.phi, internal=None)
        controls = self._solver_controls("Yi", final)
        if self._species_source is not None:  # 定常解法（steady.py）：指定が無ければ収束済みの化学種を反復から外す
            controls.setdefault("batchedSystems", "active")
            if _speed.enabled(self, "poll_eight"):
                controls["_poll_eight"] = True
            if _speed.enabled(self, "fuse_update"):
                controls["_fuse_update"] = True
        Yt = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
        zero = set()
        if (self._species_source is not None and getattr(self, "_skip_zero_species", False)
                and self.batched_species and controls.get("batchedSystems") == "active"
                and float(controls.get("tolerance", 1e-6)) > 0
                and str(controls.get("solver")) not in ("direct", "diagonal")):
            zero = self._zero_steady_species()
            if zero:
                order = [i for i in range(self.n_species) if i != self.inert_index]
                positions = [row for row, i in enumerate(order) if i not in zero]
                controls["_initial_systems"] = len(order), positions
        mats: list[tuple[int, FvMatrix]] = []
        if deferred:
            ni = m.n_internal_faces
            if species_limiter is None:
                main = correction_coefficient(self.phi[:ni], w_mv[:ni])
            residuals = []
        for i, y in enumerate(self.Y):
            if i == self.inert_index:
                continue
            # 従来の凍結時は、今回は解かない種も同じ時点の重みを記録する。
            w_jc = (faces.weights if faces is not None else
                    self._conv_weights("div(Jc,Yi)", Jc, [y], [grad_int[i]]))
            if i in zero:  # 多変数の制限値・Jc は必ず全種から作る。
                continue
            w = w_mv[i] if deferred and species_limiter is not None else w_mv
            if cache is None:
                M = fvm.div(self.phi, y, w)
            else:
                M = fvm._div(self.phi, y, w, cache["internal"])
                cache["internal"] = M.diag, M.lower, M.upper
            if not deferred:
                M = fvm.ddt(y, self.dt, self.rho.cells, self.rho_old) + M
            if correction is not None:
                M.source.index_add_(0, m.own_int, -correction[i]).index_add_(0, m.neighbour, correction[i])
            if transient is not None:
                mats.append((i, transient.add_to(M, i, y)))
                continue
            if faces is None:
                gamma_f = (gamma[i] if cache is not None else
                           fvc.interpolate_cells(m, rhoD.cells[:, i], rhoD.bfaces[:, i]))
                diffusion = fvm.laplacian(gamma_f, y, self._lap_sn("laplacian((rho*Dmix),Yi)"))
            else:
                diffusion = faces.laplacian(i, y)
            M = (M - diffusion == -fvm.div(Jc, y, w_jc))
            if self._species_source is not None:  # 定常解法（steady.py）：S + D (Y − Y_k)、D ≤ 0 を陰に
                S, D = self._species_source
                M = M - fvm.Su(S[:, i] - D[:, i] * y.internal, y) - fvm.Sp(D[:, i], y)
            if deferred:
                residuals.append(steady_residual(M))
                M = M + fvm.ddt(y, self.dt, self.rho.cells, self.rho_old)
                if species_limiter is not None:
                    main = correction_coefficient(self.phi[:ni], w[:ni])
                coeff = main + correction_coefficient(Jc[:ni], w_jc[:ni])
                if diffusion_damping:
                    # 内部面の正の二点係数を増分の減衰に含める。BA では風下側の係数をさらに制限する。
                    coeff = coeff + diffusion_damping * diffusion.upper
                defer_correction(M, coeff, balanced_flux=self.phi[:ni] if species_limiter is not None else None)
            del diffusion
            mats.append((i, M))
        if deferred:
            log.monitors["steady_Yi"] = float(torch.stack(residuals).max()) if residuals else 0.0
        if self._species_source is not None:  # 定常解法の反応の段階が使う、輸送の行列の対角（セルごと）
            self._species_diag = {i: M._add_to_internal(M.diag, M.internal_coeffs, None) for i, M in mats}
        if self.batched_species and str(controls.get("solver", "")) not in ("direct", "diagonal"):
            res = self._solve_batched(mats, controls)
        else:
            res = [M.solve(controls)[0] for _, M in mats]
        for i, _ in mats:
            y = self.Y[i]
            if self._clamp_species and not self.consistent_diffusion and correction is None:
                y.internal = torch.clamp(y.internal, min=0.0)
                for pf in y.boundary:
                    if pf.value.numel():
                        pf.value = torch.clamp(pf.value, min=0.0)
            Yt = Yt + y.internal
        yin = self.Y[self.inert_index]
        yin.internal = (1.0 - Yt if self.consistent_diffusion or correction is not None
                        else torch.clamp(1.0 - Yt, min=0.0))
        yin.correct_boundary_conditions()
        if correction is not None:
            # 反応器に渡す直前の極値。後段の正規化・反応で消える負値も記録する。
            lo, hi = torch.aminmax(self._Y_matrix())
            log.monitors["transport_Y_min"] = min(log.monitors.get("transport_Y_min", 1.), float(lo))
            log.monitors["transport_Y_max"] = max(log.monitors.get("transport_Y_max", 0.), float(hi))
        if transient is not None:
            transient.update_flux(self)
        log.residuals["Yi"] = max((r.initial_residual for r in res), default=0.0)
        if mats or res:  # 全種ゼロで行列が空のときも、復元した種順の記録を渡す。
            log.check_linear(res, controls, ba_residual=log.residuals["Yi"] if correction is not None else None)
        return convection

    def _solve_batched(self, mats: list, controls: dict) -> list:
        """化学種の式（同じ疎構造で係数が異なる）を 1 回の BiCGStab でまとめて解く。"""
        perfs = self._solve_assembled(mats, controls) if mats else []
        if "_initial_systems" not in controls:
            return perfs

        # 省略条件を満たす行では x0 = b = 0 なので初期残差も 0 で反復不要。
        # 行列を作らなくても線形解の記録は全化学種を元の順序で返す。
        from pyopenfoam.solvers import SolverPerformance

        solved = {i: p for (i, _), p in zip(mats, perfs, strict=True)}
        return [
            solved[i] if i in solved else SolverPerformance("PBiCGStab(batched)", y.name, 0.0, 0.0, 0, True)
            for i, y in enumerate(self.Y) if i != self.inert_index
        ]

    def _solve_assembled(self, mats: list, controls: dict) -> list:
        from pyopenfoam.solvers import solve_ldu_batched

        diag = torch.stack([M._add_to_internal(M.diag, M.internal_coeffs, None) for _, M in mats])
        b = torch.stack([M._add_to_internal(M.source, M.boundary_coeffs, None) for _, M in mats])
        lo = torch.stack([M.lower for _, M in mats])
        up = torch.stack([M.upper for _, M in mats])
        x0 = torch.stack([M.psi.internal for _, M in mats])
        # 固定格子の面の対応を持ち続け、Triton の行列積の ELLPACK の添字を一度だけ作る。係数は各方程式で異なる。
        addr = self.__dict__.setdefault("_species_addressing", mats[0][1].addressing)
        x, perfs = solve_ldu_batched(addr, diag, lo, up, b, x0, controls,
                                     [M.psi.name for _, M in mats])
        for k, (_, M) in enumerate(mats):
            M.psi.internal = x[k]
            M.psi.correct_boundary_conditions()
        return perfs

    def _lap_sn(self, key: str) -> str:
        return self.schemes.laplacian(key)[1]

    # ================================================================== エネルギー
    def _enthalpy_convection(self, weights: torch.Tensor) -> torch.Tensor:
        """全エンタルピー式から各種の式を h_i 倍して引いた対流項 [W/m³]。

        F_i は不活性種も含む BA の質量流量。生成エンタルピーを含む h_i と種の式の
        反応源の積は温度式の発熱源になる。拡散には同じ差の形を既に使っている。
        """
        m, h = self.mesh, self.h_species
        up = upwind_weights(m, self.phi)
        adv = torch.zeros_like(self.T.internal)
        for i, y in enumerate(self.Y):
            flux = fvm.div(self.phi, y, weights[i]).flux()
            hi = h.cells[:, i]
            hf = fvc.interpolate_cells(m, hi, h.bfaces[:, i], up)
            adv = adv + (fvc.surface_sum_div(m, flux * hf) - hi * fvc.surface_sum_div(m, flux))
        return adv / m.V

    def solve_energy(self, final: bool, log: StepLog, *, deferred: bool = False,
                     enthalpy_convection: torch.Tensor | None = None) -> None:
        """``TEqn.H``（energyEquation が on のときのみ）。温度で書いた式：

        c_p (∂(ρT)/∂t + ∇·(φT)) = ∇·(λ∇T) − Σ_i [∇·(J_i h_i) − h_i ∇·J_i]
        """
        if not self.pm.energy_equation:
            return
        if self.pm.include_dpdt:
            raise NotImplementedError("includeDpDt on is not supported yet")
        m = self.mesh
        src = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
        if self.pm.mass_diffusion_in_energy_equation:
            for i, Ji in enumerate(self.J):
                hi = self.h_species
                w = upwind_weights(m, Ji)
                hf = fvc.interpolate_cells(m, hi.cells[:, i], hi.bfaces[:, i], w)
                src = src - (fvc.surface_integrate(m, Ji * hf) - hi.cells[:, i] * fvc.div_flux(m, Ji))
        lam_f = self.lam.face(m)
        w_T = self._conv_weights("div(phi,T)", self.phi, [self.T], [fvc.grad(self.T, None).internal])
        cp = self.cp.cells
        M = cp * fvm.div(self.phi, self.T, w_T)
        if enthalpy_convection is not None:
            # 現在の残差を保存式で置換し、陰の係数は温度増分だけに作用させる。
            M = M + (enthalpy_convection - M.residual_field())
        if not deferred:
            M = cp * fvm.ddt(self.T, self.dt, self.rho.cells, self.rho_old) + M
        M = M - fvm.laplacian(lam_f, self.T, self._lap_sn("laplacian(lambda,T)"))
        M = M - src  # 右辺の陽的ソース
        if self._energy_source is not None:  # 定常解法（steady.py）：S + D (T − T_k)、D ≤ 0 を陰に
            S_T, D_T = self._energy_source
            M = M - fvm.Su(S_T - D_T * self.T.internal, self.T) - fvm.Sp(D_T, self.T)
            if self.pm.mass_diffusion_in_energy_equation:
                M = M + self._diffusion_enthalpy_operator()
        if deferred:
            log.monitors["steady_T"] = float(steady_residual(M))
            M = M + cp * fvm.ddt(self.T, self.dt, self.rho.cells, self.rho_old)
        if self._energy_source is not None:
            self._energy_diag = M._add_to_internal(M.diag, M.internal_coeffs, None)
        controls = self._solver_controls("T", final)
        perf = M.solve(controls)
        log.check_linear(perf, controls)
        log.residuals["T"] = perf[0].initial_residual

    def _diffusion_enthalpy_operator(self) -> FvMatrix:
        """定常解法用：拡散の運ぶエンタルピー Σ_i [∇·(J_i h_i) − h_i ∇·J_i]（h は風上、陽的）の温度についての微分 A を
        陰に入れ、同じ量を今の温度 T_k で陽に引く行列 A (T − T_k)。収束した解（T = T_k）は変わらない。

        この項は J_i を流束とする風上の対流と同じ形で、陽的に扱うと Δτ Σ|J| / (ρV) < 1 程度が安定の条件になる。
        充填層の四面体格子では、触媒面に 2 面が接する薄い壁のセル（A/V 3e5 1/m）でこれが数百になり、温度が
        1 反復ごとに符号を変えて約 4 倍ずつ振れて発散した（Δτ 1e-4 s で 700 K → 1,800 K）。
        A は内部面だけ（流れ込む面 f で、行 P の対角に c_p,i(P) |J_i,f|、隣の列に −c_p,i(N) |J_i,f|）。境界では、
        面の温度が（触媒壁・zeroGradient で）セルの値に従うので、風上の微分が打ち消し合う。
        """
        m = self.mesh
        ni = m.n_internal_faces
        own, nei = m.own_int, m.neighbour
        T = self.T.internal
        cpi = self.gas.cp_molar_species(T) / self.mw  # (C, NS) J/(kg K)
        diag = torch.zeros(m.n_cells, dtype=m.dtype, device=m.device)
        lower = torch.zeros(ni, dtype=m.dtype, device=m.device)
        upper = torch.zeros_like(lower)
        for i, Ji in enumerate(self.J):
            J = Ji[:ni]  # 持ち主から隣へ正
            into_nei = J.clamp(min=0.0)
            into_own = (-J).clamp(min=0.0)
            lower = lower - cpi[own, i] * into_nei  # 隣の行・持ち主の列
            upper = upper - cpi[nei, i] * into_own  # 持ち主の行・隣の列
            diag = diag.index_add(0, own, cpi[own, i] * into_own).index_add(0, nei, cpi[nei, i] * into_nei)
        A = FvMatrix(self.T, diag=diag, lower=lower, upper=upper)
        A.source = ldu_matvec(A.addressing, diag, lower, upper, T)
        return A
