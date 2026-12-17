"""電子・イオンの電位の方程式（openFuelCell2 ``regions/electric``）。

各電気の領域（部分メッシュ）で次を解く：

    −∇·(σ ∇φ) + j' φ = j_source

σ は材料ゾーンごとの導電率 [S/m]、j'・j_source は電極反応の Newton 線形化（``electrochemistry``）。
面の導電率は調和平均 1/σ_f = (d_P/σ_P + d_N/σ_N)/(d_P + d_N)（上流の fvSchemes ``laplacian(sigma,phi) Gauss harmonic
corrected``）。材料の境目で直列抵抗が正しくなる。``sigma_interpolation="linear"`` で算術平均にもできる。
電流 [A/m2] は行列の面の流束から作る（セルの勾配 × σ ではなく。導電率の跳びで電流が保存されるように）。

定電流の制御（上流と同じ）：方程式は集電体の境界の電位 φ_B について線形なので、φ_B = 0 と 1 の 2 回解き、
線形化した湧き出しの積分 Σ (j_source − j' φ) V が目標の電流 i_bar × 面積になる φ_B を求める。
変化は ``max_step`` [V] で抑える。2 回の解は同じ行列なので、直接法では 1 回の分解を使い回す。

線形方程式の解き方（``solver``）：
- ``"pcg"``：``pyopenfoam.linesolve.SymmetricLduSolver``（倍精度の PCG）。平板のように流路の向きに同じ断面を
  積んだ格子では、断面の一般化固有値分解と流路の向きの離散余弦変換による変数分離の前処理を使う（CPU・CUDA）。
  電位の行列は導電率の差が大きく（15〜20000 S/m）、層が薄い（数 µm のセル）ので、Jacobi 前処理では遅い。
- ``"direct"``：疎行列の直接法（CPU は SciPy の SuperLU、CUDA は ``torch.sparse.spsolve``。後者は cuDSS 付きの
  PyTorch が要る）。
- ``"auto"``（既定）：変数分離の前処理が使える格子なら ``"pcg"``、そうでなければ ``"direct"``（CUDA でも cuDSS が
  無ければ CPU の SuperLU で解いて戻す）。
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from pyopenfoam import fvm
from pyopenfoam.fields import make_field
from pyopenfoam.linesolve import RefactorPolicy, solve_reusing
from pyopenfoam.matrix import FvMatrix

from .regions import Region, laplacian_scheme

__all__ = ["ElectricRegion"]


def _linear_face_values(mesh, cell_values: torch.Tensor) -> torch.Tensor:
    """セルの値の線形補間（境界面は隣接セルの値）。(F,)"""
    w = mesh.weights
    ni = mesh.n_internal_faces
    out = cell_values[mesh.owner].clone()
    out[:ni] = w[:ni] * cell_values[mesh.own_int] + (1.0 - w[:ni]) * cell_values[mesh.neighbour]
    return out


def _harmonic_face_values(mesh, cell_values: torch.Tensor) -> torch.Tensor:
    """OpenFOAM ``harmonic``：1/σ_f = reverseLinear(1/σ) = (1 − w)/σ_P + w/σ_N（w は owner 側の線形の重み）。"""
    w = mesh.weights
    ni = mesh.n_internal_faces
    inv = 1.0 / cell_values
    out = cell_values[mesh.owner].clone()
    out[:ni] = 1.0 / ((1.0 - w[:ni]) * inv[mesh.own_int] + w[:ni] * inv[mesh.neighbour])
    return out


class _DirectSolver:
    """同じ疎行列の形で値だけ変わる線形方程式を、分解 1 回・複数の右辺で解く。"""

    def __init__(self, mesh):
        o = mesh.own_int.cpu().numpy()
        nb = mesh.neighbour.cpu().numpy()
        n = mesh.n_cells
        self.n = n
        self.device = mesh.device
        self.rows = np.concatenate([np.arange(n), o, nb])
        self.cols = np.concatenate([np.arange(n), nb, o])
        self.lu = None
        self.A_gpu = None
        self.gpu_ok: bool | None = None  # CUDA の疎行列の直接法が使えるか（未確認は None）

    def factorize(self, diag, lower, upper):
        vals = torch.cat([diag, upper, lower])
        if self.device.type == "cuda" and self.gpu_ok is not False:
            idx = torch.as_tensor(np.stack([self.rows, self.cols]), device=self.device)
            self.A_gpu = torch.sparse_coo_tensor(idx, vals, (self.n, self.n)).coalesce().to_sparse_csr()
            if self.gpu_ok:
                return
            try:  # cuDSS 無しの PyTorch では使えないので、初回に試して CPU の SuperLU に切り替える
                torch.sparse.spsolve(self.A_gpu, torch.ones(self.n, dtype=vals.dtype, device=self.device))
                self.gpu_ok: bool | None = None  # CUDA の疎行列の直接法が使えるか（未確認は None）
                return
            except RuntimeError:
                self.gpu_ok = False
                self.A_gpu = None
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        A = sp.csc_matrix((vals.cpu().numpy(), (self.rows, self.cols)), shape=(self.n, self.n))
        # 行列は対称なので A + Aᵀ の最小次数の並べ替え（既定の COLAMD より fill-in が約半分）
        self.lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})

    def solve(self, b: torch.Tensor) -> torch.Tensor:
        if self.A_gpu is not None:
            return torch.sparse.spsolve(self.A_gpu, b)
        x = self.lu.solve(b.cpu().numpy())
        return torch.as_tensor(x, dtype=b.dtype, device=b.device)


class ElectricRegion:
    """1 つの電気の領域の電位 φ [V] と、その方程式の線形化した湧き出し。"""

    variable_sigma = False  # 含水率で導電率が変わる膜は非対角係数も毎回更新する
    lazy_flux = True  # 面の電流を使うときにだけ作る（偽なら解くたびに作る。結果は同じ）

    def __init__(self, region: Region, sigma_cells: torch.Tensor, phi0: float, collector: str | None = None,
                 collector_value: float | None = None, solver: str = "direct", sigma_interpolation: str = "harmonic",
                 nonorth_correction: str = "auto"):
        self.region = region
        mesh = region.mesh
        self.mesh = mesh
        self._sn = laplacian_scheme(mesh, nonorth_correction)
        self.sigma = sigma_cells
        if sigma_interpolation == "harmonic":
            self.sigma_f = _harmonic_face_values(mesh, sigma_cells)
        elif sigma_interpolation == "linear":
            self.sigma_f = _linear_face_values(mesh, sigma_cells)
        else:
            raise ValueError("sigma_interpolation must be 'harmonic' or 'linear'")
        self.collector = collector
        self.reference_cells = torch.tensor([0], device=mesh.device)
        bcs = {}
        if collector is not None:
            bcs[collector] = {"type": "fixedValue", "value": float(phi0 if collector_value is None else collector_value)}
        self.phi = make_field("phi", mesh, phi0, bcs)
        zero = torch.zeros(mesh.n_cells, dtype=mesh.dtype, device=mesh.device)
        self.jprime = zero.clone()
        self.jsource = zero.clone()
        self.S = zero.clone()  # 実際の電流の湧き出し ∇·i [A/m3]（線形化していない値）
        if solver not in ("auto", "pcg", "direct"):
            raise ValueError("solver must be 'auto', 'pcg' or 'direct'")
        self._direct = None
        self._pcg = None
        if solver in ("auto", "pcg"):
            from pyopenfoam.linesolve import SymmetricLduSolver
            from pyopenfoam.solvers import LduAddressing

            pcg = SymmetricLduSolver(LduAddressing(mesh.own_int, mesh.neighbour, mesh.n_cells), mesh.C)
            # 変数分離が使えない格子では Jacobi・線の前処理の PCG は遅い（細かい断面で数千回）ので直接法にする
            if solver == "pcg" or pcg.preconditioner == "separable":
                self._pcg, solver = pcg, "pcg"
            else:
                solver = "direct"
        if solver == "direct":
            self._direct = _DirectSolver(mesh)
        self.solver = solver
        # ||b − A x||₂ ≤ tol ||b||₂。電位は ||A φ|| ≫ ||b|| になりやすく（集電体の値が右辺に入る）、丸めの下限は
        # 1e-13〜1e-12 程度。下限で止まった（PCG の破綻の判定）ときは、残差が tol の 100 倍以下なら受け入れる
        self.pcg_tolerance = 1e-12
        self.last_iterations = 0
        self._policy = RefactorPolicy()
        self._guess: dict[str, torch.Tensor] = {}
        self._flux: torch.Tensor | None = None
        self._flux_fn = None

    @property
    def last_flux(self) -> torch.Tensor | None:
        """面を通る電流 [A]（面の向き = owner → neighbour）。最後に解いた φ から、使うときに作る（連成の反復の途中では
        使わないので、毎回は作らない）。"""
        if self._flux is None and self._flux_fn is not None:
            self._flux = self._flux_fn()
            self._flux_fn = None
        return self._flux

    @last_flux.setter
    def last_flux(self, value: torch.Tensor | None) -> None:
        self._flux, self._flux_fn = value, None

    def _set_flux_later(self, fn) -> None:
        if self.lazy_flux:
            self._flux, self._flux_fn = None, fn
        else:
            self._flux, self._flux_fn = fn(), None

    # ------------------------------------------------------------------ 組み立て
    def update_conductivity(self, sigma: torch.Tensor) -> None:
        """膜の含水量・温度の変化をセルと面に反映し、PCG の非対角係数も次回更新する。"""
        self.sigma = sigma
        self.sigma_f = _harmonic_face_values(self.mesh, sigma)
        self.variable_sigma = True

    def reset_sources(self):
        self.jprime.zero_()
        self.jsource.zero_()
        self.S.zero_()

    def add_sources(self, cells: torch.Tensor, S, jprime, jsource):
        """電極反応の寄与をセル番号 ``cells`` に足す（同じセルに複数の反応があってもよい）。"""
        self.S.index_add_(0, cells, S)
        self.jprime.index_add_(0, cells, jprime)
        self.jsource.index_add_(0, cells, jsource)

    def _matrix(self) -> FvMatrix:
        lap = -fvm.laplacian(self.sigma_f, self.phi, self._sn)
        return lap + fvm.Sp(self.jprime, self.phi) == self.jsource

    def _needs_reference(self) -> bool:
        return not any(pf.fixes_value for pf in self.phi.boundary if not pf.patch.is_empty)

    def _system(self, eq: FvMatrix):
        d = eq._add_to_internal(eq.diag, eq.internal_coeffs, None)
        b = eq._add_to_internal(eq.source, eq.boundary_coeffs, None)
        if self._needs_reference():
            # setReference は各ランクのローカルなセル 0 を直前の値へ引き戻す。
            ids = self.reference_cells
            b = b.clone()
            d = d.clone()
            b[ids] += d[ids] * self.phi.internal[ids]
            d[ids] *= 2
        return d, eq.lower, eq.upper, b

    def _solve_system(self, eq: FvMatrix, rhs_list, guesses=None):
        d, lower, upper, _ = self._system(eq)
        if self._direct is not None:
            self._direct.factorize(d, lower, upper)
            return [self._direct.solve(b) for b in rhs_list]
        # 面の係数（σ_f |S| δ）が一定なら初回だけ渡す。前処理（断面の固有値分解）は j' の変化が小さいあいだ
        # 使い回し、反復が増えたら作り直す（``RefactorPolicy``）
        first = self._pcg._lower is None
        b = torch.stack(rhs_list)
        x0 = torch.stack(guesses) if guesses is not None else self.phi.internal.expand_as(b).contiguous()
        coeffs = (d, lower if first or self.variable_sigma else None)
        x, info, ok = solve_reusing(self._pcg, self._policy, coeffs, b, x0,
                                    tol=self.pcg_tolerance, max_iter=5000)
        self.last_iterations = max(i.n_iterations for i in info)
        if not ok:
            warnings.warn(f"{self.region.name}: PCG did not converge ({info[0]}); using the direct solver",
                          stacklevel=2)
            direct = _DirectSolver(self.region.mesh)
            direct.factorize(d, lower, upper)
            return [direct.solve(rhs) for rhs in rhs_list]
        return list(x)

    # ------------------------------------------------------------------ 解く
    def solve(self) -> None:
        """集電体の値を固定したまま解く（定電位、または集電体の無い領域）。"""
        eq = self._matrix()
        _, _, _, b = self._system(eq)
        (x,) = self._solve_system(eq, [b])
        self.phi.internal = x
        self.phi.correct_boundary_conditions()
        self._set_flux_later(eq.flux)

    def set_collector(self, value: float) -> None:
        pf = self.phi.patch_field(self.collector)
        pf.value = torch.full_like(pf.value, float(value))

    @property
    def collector_value(self) -> float:
        return float(self.phi.patch_field(self.collector).value.mean())

    @property
    def collector_area(self) -> float:
        p = self.mesh.patch(self.collector)
        return float(self.mesh.magSf[p.slice].sum())

    def linearized_current(self, phi: torch.Tensor | None = None) -> torch.Tensor:
        """線形化した湧き出しの積分 Σ (j_source − j' φ) V [A]（上流 ``integratedCurrent``）。"""
        phi = self.phi.internal if phi is None else phi
        return ((self.jsource - self.jprime * phi) * self.mesh.V).sum()

    def solve_galvanostatic(self, target_current: float, max_step: float) -> dict:
        """集電体の電流が ``target_current`` [A] になるよう集電体の電位を決めて解く。"""
        old = self.collector_value
        self.set_collector(0.0)
        eq0 = self._matrix()
        _, _, _, b0 = self._system(eq0)
        self.set_collector(1.0)
        eq1 = self._matrix()
        _, _, _, b1 = self._system(eq1)
        guesses = [self._guess["unit0"], self._guess["unit1"]] if "unit0" in self._guess else None
        # 行列は同じ（境界の係数の対角は値によらない）
        phi0, phi1 = self._solve_system(eq0, [b0, b1], guesses)
        self._guess["unit0"], self._guess["unit1"] = phi0, phi1
        I0 = float(self.linearized_current(phi0))
        I1 = float(self.linearized_current(phi1))
        conductance = I1 - I0
        target = old
        if abs(conductance) > 1e-300:
            target = (target_current - I0) / conductance
        step = max(-max_step, min(max_step, target - old))
        phi_b = old + step
        self.phi.internal = phi0 + phi_b * (phi1 - phi0)
        self.set_collector(phi_b)
        self.phi.correct_boundary_conditions()
        self._set_flux_later(lambda: self._matrix().flux())
        return {"collector": phi_b, "unlimited": target, "I0": I0, "I1": I1}

    # ------------------------------------------------------------------ 結果
    def collector_current(self) -> float:
        """集電体を通って領域の外へ出る電流 [A]（面の流束の和。正なら外向き）。"""
        if self.last_flux is None:
            raise RuntimeError("solve first")
        p = self.mesh.patch(self.collector)
        # 行列の流束は −σ∇φ·S の符号を反転したもの（fvm.laplacian の流束 = σ ∇φ·S）。−∇·(σ∇φ) を解いたので
        # flux() は −σ∇φ·S、すなわち外向きの電流 [A]
        return float(self.last_flux[p.slice].sum())
