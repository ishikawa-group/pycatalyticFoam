"""openFuelCell2 run/SOEC（v2606、simple 分割）の比較用の初期化。

読み込むのは分割前の constant の polyMesh だけ。初期値が一様な Y と T では
limitedLinear が Gauss 勾配の丸め誤差の符号で切り替わる。最初の対流項に限り、
上流の頂点順、面の向き、プロセッサ境界を使ってこの判定を再現する。
"""

from __future__ import annotations

import numpy as np
import torch

from pyopenfoam import fvm
from pyopenfoam.mesh import _cell_centres_volumes, read_polymesh


def _match(src, dst):
    """座標を 1 nm で照合し、上流の番号から PyTorch の番号へ写す。"""
    def keys(x):
        return map(tuple, np.rint(x.cpu().numpy() * 1e9).astype(np.int64))

    lookup = {k: i for i, k in enumerate(keys(dst))}
    idx = np.array([lookup.get(k, -1) for k in keys(src)])
    if len(idx) != len(dst) or (idx < 0).any() or len(np.unique(idx)) != len(idx):
        raise ValueError("SOEC reference mesh does not match the planar mesh")
    return idx


def _partition(case, mesh, region):
    ref = read_polymesh(case, region=region)
    idx = _match(ref.C, mesh.C)
    # run/SOEC/system/decomposeParDict: simple (4 1 1)
    x = ref.C[:, 0].numpy()
    xmin, xmax = np.min(ref.points_np[:, 0]), np.max(ref.points_np[:, 0])
    ranks = np.floor(4 * (x - xmin) / (xmax - xmin)).astype(int)
    if not np.array_equal(np.unique(ranks), np.arange(4)):
        raise ValueError("SOEC reference needs four nonempty x partitions")
    return ref, idx, ranks


def reference_cells(case, mesh):
    """electric.C の setReference(0, phi[0], true) は各ランクで実行される。"""
    _, idx, ranks = _partition(case, mesh, "phiI")
    first = np.unique(ranks, return_index=True)[1]
    return torch.as_tensor(idx[first], device=mesh.device)


def _geometry(ref, ranks):
    """分割面を両側の境界面に展開。各ランク内の和の順序を保ち、全セルをまとめて処理する。"""
    o, n = ref.owner_np, ref.neighbour_np
    inside = ranks[o[:len(n)]] == ranks[n]
    cut = np.flatnonzero(~inside)
    if not len(cut) or any(len(face) != 4 for face in ref.faces_np):
        raise ValueError("SOEC reference requires a connected hexahedral mesh")
    # 切断面は隣接ランクの番号順。neighbour 側では先頭の頂点を保って裏返す。
    faces = np.r_[np.flatnonzero(inside), np.arange(len(n), len(o)), cut, cut]
    owner = np.r_[o[:len(n)][inside], o[len(n):], o[cut], n[cut]]
    nei = n[inside]
    p = ref.points_np[np.asarray(ref.faces_np)[faces]]
    p[-len(cut):] = p[-len(cut):, [0, 3, 2, 1]]
    border = np.argsort(np.r_[ranks[n[cut]], ranks[o[cut]]], kind="stable")
    order = np.r_[np.arange(len(o) - len(cut)), len(o) - len(cut) + border]

    # v2606 primitiveMeshTools::makeFaceCentresAndAreas。1/3 を掛けてから面積で割る。
    centre = p.mean(1)[:, None, :]
    nxt = np.roll(p, -1, axis=1)
    normals = np.cross(nxt - p, centre - p)
    area = np.linalg.norm(normals, axis=2)
    sf = 0.5 * normals.sum(1)
    cf = (1.0 / 3.0) * ((p + nxt + centre) * area[:, :, None]).sum(1) / area.sum(1)[:, None]
    cc, vol = _cell_centres_volumes(ref.n_cells, owner[order], nei, cf[order], sf[order])
    return owner, nei, sf, cf, cc, vol, cut


class InitialConvection:
    """一様なセル値に対する NVDTVD::r の判定を準備する。流束の向きは圧力補正後に決まる。"""

    def __init__(self, case, field, region=None):
        mesh = field.mesh
        ref, idx, ranks = _partition(case, mesh, region)
        o, n = ref.owner_np[:ref.n_internal_faces], ref.neighbour_np
        owner, nei, sf, cf, cc, vol, cut = _geometry(ref, ranks)
        k = len(cut)
        left, right = slice(-2 * k, -k), slice(-k, None)
        value = float(field.internal[0])
        y = np.full(len(owner), value)
        b = _match(ref.Cf[len(n):], mesh.Cf[mesh.n_internal_faces:])
        y[len(nei):-2 * k] = field.boundary_face_values().cpu().numpy()[b]

        # processorFvPatch::makeWeights と delta。反対側の面中心は丸めでわずかに異なる。
        dl, dr = cf[left] - cc[o[cut]], cf[right] - cc[n[cut]]
        # 平板例題では分割面が x 軸に垂直なので法線は (±1, 0, 0)。
        al = (np.sign(sf[left]) * dl).sum(1)
        ar = (np.sign(sf[right]) * dr).sum(1)
        for sl, w in ((left, ar / (al + ar)), (right, al / (al + ar))):
            y[sl] = w * value + (1 - w) * value

        grad = np.zeros_like(cc)
        np.add.at(grad, owner, sf * y[:, None])
        np.add.at(grad, nei, -sf[:len(nei)] * y[:len(nei), None])
        grad /= vol[:, None]
        d = cc[n] - cc[o]
        d[cut] = dl - dr
        face = _match(ref.Cf[:len(n)], mesh.Cf[:mesh.n_internal_faces])
        flip = mesh.owner_np[face] != idx[o]
        # 分割面は両ランクで外向きの d を使う。それ以外は上流の owner → neighbour。
        d[cut[flip[cut]]] *= -1

        def project(g):
            return (d * g).sum(1)

        order = np.argsort(face)
        self.owner = torch.as_tensor(project(grad[np.where(flip, n, o)])[order], device=mesh.device)
        self.neighbour = torch.as_tensor(project(grad[np.where(flip, o, n)])[order], device=mesh.device)
        self.cut = torch.as_tensor(face[cut], device=mesh.device)

    def div(self, flux, field):
        # gradf = 0, sign(0) = +1。上流セルの投影が負なら風上、それ以外は線形。
        m = field.mesh
        f = flux[:m.n_internal_faces]
        slope = torch.where(f > 0, self.owner, self.neighbour)
        w = m.weights.clone()
        upwind = (f >= 0).to(w.dtype)
        w[:len(f)] = torch.where(slope < 0, upwind, w[:len(f)])
        eq = fvm.div(flux, field, w)
        # 反対側は d が逆向き。上流の片側ずつの補間はこの場合に限り保存的でない。
        ids = self.cut
        wn = torch.where(slope[ids] > 0, upwind[ids], m.weights[ids])
        change = (wn - w[ids]) * f[ids]
        eq.lower[ids] -= change
        eq.diag.index_add_(0, m.neighbour[ids], change)
        return eq
