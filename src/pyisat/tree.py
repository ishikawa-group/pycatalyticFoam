"""ISAT の葉（`chemComp`）・節（`binaryNode`）・二分木（`binaryTree`）の移植。

EOA と切断面には元の組成座標での計量を使う。
数値は numpy float64（CPU）。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np

from .qr import _qr_factor


class Leaf:
    """`chemComp`：表の 1 点（φ, R(φ), A=∂R/∂φ）と、その精度楕円体（EOA）。

    EOA = { φ : |L^T (φ - φ0)| <= 1 }。``LT`` はピボット付き分解では一般に上三角でない。
    ``rmin``/``rmax`` は EOA の最短・最長半径（L^T の特異値の逆数）で、``in_eoa`` の早期判定に使う。
    """

    __slots__ = (
        "A",
        "LT",
        "alive",
        "index",
        "last_time_use",
        "n_grown",
        "n_used",
        "node",
        "phi",
        "rmax",
        "rmin",
        "rphi",
        "slot",
    )

    def __init__(self, index: int, phi: np.ndarray, rphi: np.ndarray, A: np.ndarray, scale_errors: np.ndarray,
                 eps_tol: float, qr_type: int, clock: Callable[[], float], node: Node | None = None):
        self.index = index
        self.phi = np.array(phi, dtype=np.float64)
        self.rphi = np.array(rphi, dtype=np.float64)
        self.A = np.array(A, dtype=np.float64)
        self.node = node
        self.n_used = 0
        self.n_grown = 0
        self.last_time_use = clock()
        self.alive = True
        self.slot = -1
        self.LT, self.rmin, self.rmax = initialize_eoa(self.A, scale_errors, eps_tol, qr_type)

    def __repr__(self) -> str:  # pragma: no cover - 表示用
        return f"Leaf(index={self.index}, used={self.n_used}, grown={self.n_grown})"


# --- chemComp の EOA 処理 -------------------------------------------------------

def _radii(LT: np.ndarray) -> tuple[float, float]:
    sv = np.linalg.svd(LT, compute_uv=False)  # 降順（Eigen JacobiSVD と同じ）
    with np.errstate(divide="ignore"):
        return float(1.0 / sv[0]), float(1.0 / sv[-1])


def initialize_eoa(A: np.ndarray, scale_errors: np.ndarray, eps_tol: float, qr_type: int):
    """`chemComp::inizializeEOA`。

    A = U S V^T の特異値を max(s, svmin)/ε（svmin = ε/(0.1 √ε)）に置き換え、Ã = B U S' V^T、
    Pope (1997) 式 (36) の計量 Ã^T Ã を QR で分解する。B = diag(scalingErrors)。
    """
    U, s, Vt = np.linalg.svd(A)
    svmin = eps_tol / (0.1 * math.sqrt(eps_tol))
    radius = eps_tol / np.maximum(s, svmin)
    sv = 1.0 / radius
    Atilde = scale_errors[:, None] * ((U * sv) @ Vt)
    LT = _qr_factor(Atilde, qr_type)
    rmin, rmax = _radii(LT)
    return LT, rmin, rmax


def in_eoa(leaf: Leaf, phiQ: np.ndarray) -> bool:
    """`chemComp::inEOA`：|φQ-φ0| > rmax なら外、< rmin なら内、その間は |L^T dφ| <= 1 で判定。"""
    d = phiQ - leaf.phi
    dist = math.sqrt(float(d @ d))
    # QR 後の境界では行列ベクトル積と内積に O(n ε_machine) の丸めがある。
    boundary = 1.0 + 4 * len(d) * np.finfo(np.float64).eps
    if dist > leaf.rmax * boundary:
        return False
    if dist < leaf.rmin:
        return True
    c = leaf.LT @ d
    return math.sqrt(float(c @ c)) <= boundary


def can_grow_eoa(leaf: Leaf, phiQ: np.ndarray, rphiQ: np.ndarray, scale_errors: np.ndarray, eps_tol: float) -> bool:
    """`chemComp::canGrowEOA`：ε = |B (R(φQ) - (R(φ0) + A (φQ-φ0)))| < tol なら成長可。"""
    e = scale_errors * (rphiQ - (leaf.rphi + leaf.A @ (phiQ - leaf.phi)))
    return math.sqrt(float(e @ e)) < eps_tol


def grow_eoa(leaf: Leaf, phiQ: np.ndarray, qr_type: int) -> None:
    """`chemComp::growEOA`：φQ を含む最小の楕円体へ rank-1 更新する（Pope 2003）。"""
    LT = leaf.LT
    p = LT @ (phiQ - leaf.phi)
    G = LT.T
    module = math.sqrt(float(p @ p))
    if module <= 1.0:
        return  # 既に含まれる点で縮小しない。中心での 0 除算も防ぐ。
    gamma = (1.0 / module - 1.0) / (module * module)
    LG = G + np.outer(gamma * (G @ p), p)
    leaf.LT = _qr_factor(LG.T, qr_type)
    leaf.rmin, leaf.rmax = _radii(leaf.LT)
    leaf.n_grown += 1


# --- binaryNode ---------------------------------------------------------------

class Node:
    """`binaryNode`：左右の子は節（left/right）か葉（el_left/el_right）のどちらか。

    左の葉の距離 |LT dφ| で両中心から等距離の面。法線は LT^T LT (φR - φL) に平行。
    """

    __slots__ = ("a", "el_left", "el_right", "left", "parent", "right", "v")

    def __init__(self, comp_inz: Leaf | None = None, comp_new: Leaf | None = None, parent: Node | None = None):
        self.left: Node | None = None
        self.right: Node | None = None
        self.parent = parent
        self.el_left = comp_inz
        self.el_right = comp_new
        self.v: np.ndarray | None = None
        self.a = 0.0
        if comp_inz is not None and comp_new is not None:
            phih = 0.5 * (comp_inz.phi + comp_new.phi)
            L1 = comp_inz.LT
            v = L1.T @ (L1 @ (comp_new.phi - comp_inz.phi))
            with np.errstate(invalid="ignore", divide="ignore"):
                v = v / np.linalg.norm(v)
            self.v = v
            self.a = float(v @ phih)


# --- binaryTree -----------------------------------------------------------------

class BinaryTree:
    """`binaryTree`：挿入・探索・削除・平衡化。

    葉の φ は ``phi_store``（行=slot）にも置き、最近傍の全探索（上流 `flagSearchCL_`）をベクトル化する。
    """

    def __init__(self, n: int, scale_errors: np.ndarray, eps_tol: float, qr_type: int,
                 clock: Callable[[], float], rng: np.random.Generator):
        self.n = n
        self.scale_errors = scale_errors
        self.eps_tol = eps_tol
        self.qr_type = qr_type
        self.clock = clock
        self.rng = rng
        self.root = Node()
        self.size = 0
        self.prog_index = 0
        self._reset_store()

    # --- φ の格納（最近傍探索用） ---
    def _reset_store(self, capacity: int = 64) -> None:
        self.phi_store = np.full((capacity, self.n), np.inf)
        self._slot_leaf: list[Leaf | None] = [None] * capacity
        self._free: list[int] = list(range(capacity - 1, -1, -1))

    def _store(self, leaf: Leaf) -> None:
        if not self._free:
            old = self.phi_store.shape[0]
            self.phi_store = np.vstack([self.phi_store, np.full((old, self.n), np.inf)])
            self._slot_leaf.extend([None] * old)
            self._free = list(range(2 * old - 1, old - 1, -1))
        slot = self._free.pop()
        self.phi_store[slot] = leaf.phi
        self._slot_leaf[slot] = leaf
        leaf.slot = slot

    def _kill(self, leaf: Leaf) -> None:
        leaf.alive = False
        if leaf.slot >= 0:
            self.phi_store[leaf.slot] = np.inf
            self._slot_leaf[leaf.slot] = None
            self._free.append(leaf.slot)
            leaf.slot = -1
        leaf.node = None

    def closest_leaf(self, phiQ: np.ndarray) -> Leaf | None:
        """全葉のうちユークリッド距離が最小の葉（上流 CL 探索の全走査に相当）。"""
        if self.size == 0:
            return None
        d = self.phi_store - phiQ
        dist2 = np.einsum("ij,ij->i", d, d)
        return self._slot_leaf[int(np.argmin(dist2))]

    def _new_leaf(self, phi, rphi, A, node=None) -> Leaf:
        leaf = Leaf(self.prog_index, phi, rphi, A, self.scale_errors, self.eps_tol, self.qr_type, self.clock, node)
        self._store(leaf)
        return leaf

    # --- 挿入・探索 ---
    def insert_new_leaf(self, phi, rphi, A, phi0: Leaf | None) -> tuple[Leaf, Leaf]:
        """`insertNewLeaf`。戻り値は (更新後の phi0, 新しい葉)。phi0=None なら木を探索して決める。"""
        if self.size == 0:
            data = self._new_leaf(phi, rphi, A, self.root)
            self.root.el_left = data
            phi0 = data
        else:
            if phi0 is None:
                phi0 = self.search(phi)
            parent = phi0.node
            data = self._new_leaf(phi, rphi, A)
            if self.size > 1:
                new_node = Node(phi0, data, parent)
                self._insert_node(new_node, phi0)
            else:
                new_node = Node(phi0, data, None)
                self.root = new_node
            phi0.node = new_node
            data.node = new_node
        self.size += 1
        self.prog_index += 1
        return phi0, data

    @staticmethod
    def _insert_node(new_node: Node, comp_inz: Leaf) -> None:
        node = comp_inz.node
        if comp_inz is node.el_right:
            node.right = new_node
            node.el_right = None
        else:
            node.left = new_node
            node.el_left = None

    def search(self, query: np.ndarray) -> Leaf | None:
        """`searchTreeLeaf`（再帰を反復に直しただけ）。v·q > a なら右へ。"""
        if self.size > 1:
            node = self.root
            while True:
                if float(query @ node.v) > node.a:
                    if node.right is not None:
                        node = node.right
                    else:
                        return node.el_right
                else:
                    if node.left is not None:
                        node = node.left
                    else:
                        return node.el_left
        if self.size == 1:
            return self.root.el_left
        return None

    # --- 削除 ---
    def delete_leaf(self, leaf: Leaf) -> None:
        """`deleteLeaf`。最後の 1 枚を消したとき上流は root_=NULL（以後の挿入で落ちる）→ 空の節に戻す。"""
        if not leaf.alive or self.size == 0:
            return
        if self.size == 1:
            self._kill(leaf)
            self.root = Node()
        else:
            z = leaf.node
            sibling = self._leaf_sibling(leaf)
            if sibling is not None:
                if z.parent is None:
                    self.root = Node()
                    self.root.el_left = sibling
                    sibling.node = self.root
                elif z is z.parent.left:
                    z.parent.el_left = sibling
                    z.parent.left = None
                    sibling.node = z.parent
                else:
                    z.parent.el_right = sibling
                    z.parent.right = None
                    sibling.node = z.parent
            else:
                self._transplant(z, self._node_sibling(leaf))
            self._kill(leaf)
        self.size -= 1

    def _transplant(self, u: Node, v: Node | None) -> None:
        if u.parent is None:
            self.root = v
        elif u is u.parent.left:
            u.parent.left = v
        else:
            u.parent.right = v
        if v is not None:
            v.parent = u.parent

    def _leaf_sibling(self, x: Leaf) -> Leaf | None:
        if self.size > 1:
            y = x.node
            return y.el_right if x is y.el_left else y.el_left
        return None

    def _node_sibling(self, x: Leaf) -> Node | None:
        if self.size > 1:
            y = x.node
            return y.right if x is y.el_left else y.left
        return None

    def clear(self) -> None:
        for leaf in list(self.leaves()):
            leaf.alive = False
            leaf.node = None
            leaf.slot = -1
        self.root = Node()
        self.size = 0
        self.prog_index = 0
        self._reset_store()

    # --- 走査 ---
    @staticmethod
    def tree_min(sub: Node | None) -> Leaf | None:
        if sub is None:
            return None
        while sub.left is not None:
            sub = sub.left
        return sub.el_left

    def tree_next_leaf(self, leaf: Leaf) -> Leaf | None:
        if self.size <= 1:
            return None
        pn = leaf.node
        if leaf is pn.el_left:
            return pn.el_right if pn.right is None else self.tree_min(pn.right)
        while pn.parent is not None:
            if pn is pn.parent.left:
                par = pn.parent
                return par.el_right if par.right is None else self.tree_min(par.right)
            pn = pn.parent
        return None

    def leaves(self) -> Iterator[Leaf]:
        """木の中順（treeMin → treeNextLeaf）で葉を返す。"""
        if self.size == 0:
            return
        x = self.tree_min(self.root)
        while x is not None:
            yield x
            x = self.tree_next_leaf(x)

    def size_crossing_tree(self) -> int:
        """`getSizeCrossingTree`：走査で数えた葉の数（``size`` と一致するはず）。"""
        return sum(1 for _ in self.leaves())

    @staticmethod
    def depth(sub: Node | None) -> int:
        """節の数で数えた深さ（反復版）。"""
        if sub is None:
            return 0
        best = 0
        stack = [(sub, 1)]
        while stack:
            node, d = stack.pop()
            best = max(best, d)
            if node.left is not None:
                stack.append((node.left, d + 1))
            if node.right is not None:
                stack.append((node.right, d + 1))
        return best

    def height(self) -> int:
        """`getHeight`：|depth(root.left) - depth(root.right)|。"""
        return abs(self.depth(self.root.left) - self.depth(self.root.right))

    # --- 平衡化 ---
    def balance(self) -> None:
        """`binaryTree::balance`（F. Contino）。

        上流は分散を ``std::sort`` で並べ替えてから使うため、方向の候補は「最後の成分から順に」になる
        （分散の大きい方向ではない）。それもそのまま写した。乱択は ``self.rng``（上流は srand(time)）。
        """
        if self.size <= 1:
            return
        leaf_list = list(self.leaves())
        n = self.n
        phis = np.stack([leaf.phi for leaf in leaf_list])
        mean = phis.sum(axis=0) / self.size
        rows = n  # variance.rows()
        max_dir = -1
        hm_tested = 1
        lf_left = 0.0
        best_balance = float(self.size)
        while ((lf_left < 0.35 * self.size) or (lf_left > 0.65 * self.size)) and (hm_tested < rows - 1):
            cur_dir = rows - hm_tested
            lf_left = float(np.count_nonzero(phis[:, cur_dir] < mean[cur_dir]))
            if abs(lf_left - self.size * 0.5) < best_balance:
                max_dir = cur_dir
                best_balance = abs(lf_left - self.size * 0.5)
            hm_tested += 1
        if max_dir < 0:  # n <= 2 で上流は maxDir=-1 のまま（未定義）→ 最後の成分
            max_dir = n - 1

        order = self.rng.permutation(len(leaf_list))
        leaf_list = [leaf_list[i] for i in order]
        lo = hi = None
        max_phi, min_phi = 0.0, 1.0e32
        for leaf in leaf_list:
            val = leaf.phi[max_dir]
            if val > max_phi:
                hi, max_phi = leaf, val
            if val < min_phi:
                lo, min_phi = leaf, val
        # 上流は全成分 <= 0 で max=NULL、全て等しいと min==max（どちらも破綻）→ 別の葉を当てる
        if lo is None:
            lo = leaf_list[0]
        if hi is None or hi is lo:
            hi = next(leaf for leaf in leaf_list if leaf is not lo)

        root = Node(lo, hi, None)
        self.root = root
        lo.node = root
        hi.node = root
        for leaf in leaf_list:
            if leaf is lo or leaf is hi:
                continue
            nearest = self.search(leaf.phi)
            nd = Node(nearest, leaf, nearest.node)
            self._insert_node(nd, nearest)
            nearest.node = nd
            leaf.node = nd
