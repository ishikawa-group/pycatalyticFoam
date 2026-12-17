"""混合平均拡散の面流量 [kg/s]。正方向は owner から外向き。"""

from __future__ import annotations

import torch

from pyopenfoam import fvc, fvm


def face_fractions(solver, weights):
    """差し引き種を含む面組成。empty の表示値は隣接セル値（流量は常に 0）。"""
    m = solver.mesh
    values = []
    for y in solver.Y:
        b = solver._fill_empty(y.boundary_face_values(), y.internal)
        values.append(fvc.interpolate_cells(m, y.internal, b, weights))
    # 不整合な入口や再開場を上書きしない。加算の丸め幅を超えた場では計算を続けない。
    if not bool(((sum(values) - 1).abs() <= 2 * len(values) * torch.finfo(m.dtype).eps).all()):
        raise ValueError("consistent_diffusion requires face mass fractions to sum to one")
    return values


class FaceDiffusion:
    """反復開始時の物理流量。定常の陰的な増分と残差で係数・非直交補正を共用する。"""

    def __init__(self, solver, rhoD, grads):
        m = solver.mesh
        key = "laplacian((rho*Dmix),Yi)"
        if solver.schemes.laplacian(key)[0].name != "linear":
            raise NotImplementedError(f"consistent_diffusion requires Gauss linear for {key}")
        self.sn = solver._lap_sn(key)
        self.gamma = []
        self.correction = []
        raw = []
        for i, y in enumerate(solver.Y):
            gamma = fvc.interpolate_cells(m, rhoD.cells[:, i], rhoD.bfaces[:, i])
            corr = fvc.nonorth_correction(y) if self.sn == "corrected" else None
            self.gamma.append(gamma)
            self.correction.append(corr)
            raw.append(-gamma * m.magSf * fvc.sn_grad(y, self.sn, correction=corr))
        self.Jc = -sum(raw)
        # limitedLinear(01) のときも全種の制限関数の最小値を毎回計算する。
        self.weights = solver._conv_weights_now("div(Jc,Yi)", self.Jc, solver.Y, grads)
        yf = face_fractions(solver, self.weights)
        self.flux = [j + self.Jc * yi for j, yi in zip(raw, yf)]

    def laplacian(self, i, y):
        return fvm.laplacian(self.gamma[i], y, self.sn, correction=self.correction[i])


class TransientDiffusion:
    """全種に同じ二点係数を陰に入れる一次の時間分割。

    F_i = F_i^k - K |S| snGrad_2(Y_i - Y_i^k)。K は面ごとの max_i(ρD_i)。
    ΣδY_i = 0 なので増分だけでも総和が消える。非直交項と差動拡散は F^k に含む。
    """

    def __init__(self, faces, fields):
        self.faces = faces
        self.old = [y.internal for y in fields]
        self.sn = "orthogonal" if faces.sn == "orthogonal" else "uncorrected"
        self.K = faces.gamma[0]
        for gamma in faces.gamma[1:]:
            self.K = torch.maximum(self.K, gamma)
        # ある種だけ固定値で他が勾配指定だと、境界で Σ snGrad_2(δY) = 0 にならない。
        for patches in zip(*(y.boundary for y in fields)):
            p = patches[0].patch
            if p.is_empty or not p.size:
                continue
            if patches[0].type_name == "inletOutlet" or any(
                type(pf) is not type(patches[0]) for pf in patches
            ):
                coeff = patches[0].gradient_internal_coeffs()
                if any(not torch.equal(pf.gradient_internal_coeffs(), coeff) for pf in patches[1:]):
                    raise ValueError(f"species gradient coefficients must match on {p.name}")

    def add_to(self, matrix, i, y):
        lap = fvm.laplacian(self.K, y, self.sn)
        matrix = matrix - lap
        matrix.source -= fvc.surface_sum_div(y.mesh, self.faces.flux[i] + lap.flux())
        return matrix

    def update_flux(self, solver):
        # 線形解の増分を使う。組み立て後に変わった物性や補正勾配で再評価しない。
        m = solver.mesh
        ni = m.n_internal_faces
        dc = m.delta_coeffs if self.sn == "orthogonal" else m.nonorth_delta_coeffs
        area = self.K * m.magSf
        # 独立な未知数から差し引き種の増分を求める。1 に近い二つの値の差を避ける。
        deltas = [y.internal - old for y, old in zip(solver.Y, self.old)]
        inert = solver.inert_index
        deltas[inert] = -sum(dy for i, dy in enumerate(deltas) if i != inert)
        for i, y in enumerate(solver.Y):
            dy = deltas[i]
            j = self.faces.flux[i]
            j[:ni] -= area[:ni] * dc[:ni] * (dy[m.neighbour] - dy[m.own_int])
            for pf in y.boundary:
                p = pf.patch
                if p.size and not p.is_empty:
                    j[p.slice] -= area[p.slice] * pf.gradient_internal_coeffs() * dy[p.face_cells]
