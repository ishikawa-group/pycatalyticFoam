"""`ISAT` クラスの移植（上流 `libraries/isat/ISAT.{h,C}`）。

検索順は上流と同じ：二分木探索（BTS）→ 近傍の節を遡る探索（BTSR, 5 段）→ MRU → MFU →
最近傍葉（CL）→ 総当たり（BF、既定 off）。
成長（grow）・追加（add）・満杯時の処理・掃除と平衡化（cleanAndBalance）も上流の分岐どおり。

状態はすべて numpy float64（CPU）。φ はスケール済みの組成ベクトル（`pyisat.catalytic` 参照）。
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .qr import QR_TYPES
from .tree import BinaryTree, Leaf, can_grow_eoa, grow_eoa, in_eoa


@dataclass
class IsatCounters:
    """上流 `ISAT` の統計（n*）と所要時間（cpu*、秒）。"""

    nAdd: int = 0
    nGrow: int = 0
    nUse: int = 0
    nBTS: int = 0
    nBTSR: int = 0
    nMRU: int = 0
    nMFU: int = 0
    nCL: int = 0
    nFailBTinEOA: int = 0
    nBalance: int = 0
    nRemovedLeaves: int = 0
    cpuRet: float = 0.0
    cpuInt: float = 0.0
    cpuGrw: float = 0.0
    cpuAdd: float = 0.0
    extra: dict = field(default_factory=dict)


class ISAT:
    """In situ adaptive tabulation（Pope 1997、Bracconi et al. 2017 の ISATLib）。

    Parameters
    ----------
    scale_factor:
        上流コンストラクタの ``scaleFactor``。catalyticFoam は ``scalingErrors`` を渡す（誤差の重み B）。
    eps_tol:
        ``tolerance``。
    n:
        組成ベクトルの長さ（NEQ）。
    clock:
        葉の「最後に使った時刻」と cleanAndBalance の古さ判定に使う時計。既定は CPU 時間
        （上流 ``std::clock()``）。試験では決定的な時計を渡せる。
    seed:
        平衡化の乱択の種（上流は ``srand(time(NULL))``）。
    """

    def __init__(self, scale_factor, eps_tol: float, n: int, *, clock: Callable[[], float] | None = None,
                 seed: int | None = 0):
        self.scale_factor = np.asarray(scale_factor, dtype=np.float64).copy()
        if self.scale_factor.shape != (n,):
            raise ValueError(f"scale_factor の長さ {self.scale_factor.shape} != n={n}")
        self.eps_tol = float(eps_tol)
        self.n = int(n)
        self.clock = clock if clock is not None else time.process_time
        self.rng = np.random.default_rng(seed)
        # 上流コンストラクタの既定値（catalyticFoam は readOptions_ISAT_* で上書きする）
        self.maxSizeMRU = 10
        self.maxSizeMFU = 30
        self.maxSearchMRU = 10
        self.maxSearchMFU = 30
        self.maxSizeBT = 50000
        self.maxLevelBTSR = 5
        self.flagSearchBTSR = True
        self.flagSearchMRU = True
        self.flagSearchMFU = True
        self.flagSearchBruteForce = False
        self.flagSearchCL = True
        self.flagClearingIfFull = False
        self.flagCleanAndBalance = True
        self.balanceFactorAdd = 0.01
        self.balanceFactorRet = 2.0  # 上流でも読み込むだけで未使用
        self.maxHeightCoeff = 5.0
        self.maxGrowCoeff = 1.0
        self.minUsedCoeff = 0.005
        self.maxTimeOldCoeff = 0.7
        self.qrType = 0
        self.stats = IsatCounters()
        self.nAddFromLastBalance = 0
        self.nUseFromLastBalance = 0
        self.timeStart = self.clock()
        self.mru: list[Leaf] = []
        self.mfu: list[Leaf] = []
        self.to_remove: list[Leaf] = []
        self.tree = BinaryTree(self.n, self.scale_factor, self.eps_tol, self.qrType, self.clock, self.rng)

    # --- 設定 ---
    def set_qr_type(self, qr: int | str) -> None:
        self.qrType = QR_TYPES[qr] if isinstance(qr, str) else int(qr)
        self.tree.qr_type = self.qrType

    def configure(self, opts) -> ISAT:
        """表の設定を適用する。上流に判定式のない balanceFactorRetrieve は通知する。"""
        self.flagSearchBruteForce = bool(opts.searchBruteForce)
        if opts.luFactorization == "Full":
            warnings.warn("ISAT luFactorization Full uses partial pivoting (torch.linalg.solve)", RuntimeWarning)
        if opts.cleanAndBalance:
            warnings.warn("ISAT balanceFactorRetrieve is unused; only balanceFactorAddition triggers cleaning",
                          RuntimeWarning)
        self.maxSizeBT = int(opts.maxSizeBT)
        self.maxSizeMRU = int(opts.maxSizeMRU)
        self.maxSizeMFU = int(opts.maxSizeMFU)
        self.maxSearchMRU = int(opts.maxSearchMRU)
        self.maxSearchMFU = int(opts.maxSearchMFU)
        self.flagSearchMRU = bool(opts.searchMRU)
        self.flagSearchMFU = bool(opts.searchMFU)
        self.flagClearingIfFull = bool(opts.clearingIfFull)
        self.maxGrowCoeff = float(opts.maxGrowCoeff)
        self.maxHeightCoeff = float(opts.maxHeightCoeff)
        self.maxTimeOldCoeff = float(opts.maxTimeOldCoeff)
        self.minUsedCoeff = float(opts.minUsedCoeff)
        self.balanceFactorRet = float(opts.balanceFactorRetrieve)
        self.balanceFactorAdd = float(opts.balanceFactorAddition)
        self.flagCleanAndBalance = bool(opts.cleanAndBalance)
        self.set_qr_type(opts.qrFactorization)
        return self

    # --- 参照 ---
    @property
    def size(self) -> int:
        return self.tree.size

    def __len__(self) -> int:
        return self.tree.size

    def _use(self, leaf: Leaf, mru_first: bool = True) -> None:
        leaf.n_used += 1
        leaf.last_time_use = self.clock()
        if mru_first:
            self._add_to_mru(leaf)
            self._add_to_mfu(leaf)
        else:
            self._add_to_mfu(leaf)
            self._add_to_mru(leaf)

    # --- retrieve ---
    def retrieve(self, phiQ: np.ndarray, peek: bool = False) -> tuple[bool, Leaf | None]:
        """`ISAT::retrieve`。戻り値は (見つかったか, closest)。

        見つからなかったときの closest は二分木探索の葉（上流と同じく grow/add の起点に使う）。
        ``peek=True`` は副作用なし（統計・MRU/MFU・使用回数・時刻を変えない）の判定だけを行う。
        """
        t0 = time.perf_counter()
        found, closest = self._retrieve(phiQ, peek)
        if not peek:
            self.stats.cpuRet += time.perf_counter() - t0
        return found, closest

    def _retrieve(self, phiQ: np.ndarray, peek: bool) -> tuple[bool, Leaf | None]:
        st = self.stats
        tree = self.tree
        phi0 = tree.search(phiQ)
        if phi0 is None:
            return False, None
        if in_eoa(phi0, phiQ):
            if not peek:
                st.nBTS += 1
                self._use(phi0)
            return True, phi0

        if self.flagSearchBTSR:
            current = phi0.node
            previous = None
            level = 0
            while current is not None and level <= self.maxLevelBTSR:
                hit = None
                count = True
                if level == 0:
                    test = current.el_left if current.el_right is phi0 else current.el_right
                    if test is not None and in_eoa(test, phiQ):
                        hit = test
                else:
                    if current.right is previous:
                        first, second, count_second = current.el_left, current.el_right, False
                    else:
                        first, second, count_second = current.el_right, current.el_left, True
                    if first is not None and in_eoa(first, phiQ):
                        hit = first
                    elif second is not None and in_eoa(second, phiQ):
                        hit = second
                        count = count_second  # 上流はこの枝だけ nBTSR を数えない
                if hit is not None:
                    if not peek:
                        if count:
                            st.nBTSR += 1
                        self._use(hit)
                    return True, hit
                previous = current
                current = current.parent
                level += 1

        temp_mfu = list(self.mfu)
        if self.flagSearchMRU:
            for cont, leaf in enumerate(list(self.mru)):
                if cont >= self.maxSearchMRU:
                    break
                if leaf.index != phi0.index and in_eoa(leaf, phiQ):
                    if not peek:
                        self._use(leaf, mru_first=False)
                        st.nMRU += 1
                    return True, leaf
                _remove(temp_mfu, leaf)
        if self.flagSearchMFU:
            for cont, leaf in enumerate(temp_mfu):
                if cont >= self.maxSearchMFU:
                    break
                if leaf.index != phi0.index and in_eoa(leaf, phiQ):
                    if not peek:
                        self._use(leaf, mru_first=False)
                        st.nMFU += 1
                    return True, leaf
        if self.flagSearchCL:
            nearest = tree.closest_leaf(phiQ)
            if nearest is not None and nearest is not phi0 and in_eoa(nearest, phiQ):
                if not peek:
                    st.nCL += 1
                    self._use(nearest)
                return True, nearest
        if self.flagSearchBruteForce:
            for leaf in tree.leaves():
                if in_eoa(leaf, phiQ):
                    if not peek:
                        st.nFailBTinEOA += 1
                        self._use(leaf)
                    return True, leaf
        return False, phi0

    # --- interpol / grow / add ---
    def interpol(self, phiQ: np.ndarray, phi0: Leaf) -> np.ndarray:
        """`ISAT::interpol`：R(φQ) ≈ R(φ0) + A (φQ - φ0)。"""
        t0 = time.perf_counter()
        rphi = phi0.rphi + phi0.A @ (phiQ - phi0.phi)
        self.stats.nUse += 1
        self.stats.cpuInt += time.perf_counter() - t0
        return rphi

    def grow(self, phi: np.ndarray, rphi: np.ndarray, phi0: Leaf | None) -> bool:
        """`ISAT::grow`。成長しすぎた葉（nGrown >= maxSizeBT·maxGrowCoeff）は削除予定に回す。"""
        t0 = time.perf_counter()
        try:
            if phi0 is None or not phi0.alive:
                return False
            if can_grow_eoa(phi0, phi, rphi, self.scale_factor, self.eps_tol):
                if phi0.n_grown >= self.maxSizeBT * self.maxGrowCoeff and self.flagCleanAndBalance:
                    self._add_to_remove_list(phi0)
                    return False
                grow_eoa(phi0, phi, self.qrType)
                self.stats.nGrow += 1
                return True
            return False
        finally:
            self.stats.cpuGrw += time.perf_counter() - t0

    def add(self, phi: np.ndarray, rphi: np.ndarray, A: np.ndarray, phi0: Leaf | None) -> Leaf:
        """`ISAT::add`。新しい葉を返す（上流は bool。常に true なので葉を返すことにした）。"""
        t0 = time.perf_counter()
        tree = self.tree
        if phi0 is not None and not phi0.alive:
            phi0 = None
        if tree.size >= self.maxSizeBT:
            if self.mru:
                if self.flagClearingIfFull:
                    new = self._add_clearing(phi, rphi, A)
                    self.stats.nAdd += 1  # 上流はこの経路で cpuAdd を足さない
                    return new
                to_del = self.mfu[-1] if self.mfu else self.mru[-1]
                same_leaf = phi0 is not None and to_del.index == phi0.index
                if same_leaf:
                    _remove(self.to_remove, phi0)
                self._clean_leaf(to_del)
                nphi = tree.search(phi) if same_leaf else phi0
                phi0, new = tree.insert_new_leaf(phi, rphi, A, nphi)
            else:
                self._clear_tree()
                phi0, new = tree.insert_new_leaf(phi, rphi, A, None)
                first = tree.tree_min(tree.root)
                self._add_to_mru(first)
                self._add_to_mfu(first)
                self.stats.nAdd += 1
                self.stats.cpuAdd += time.perf_counter() - t0
                return new
        else:
            phi0, new = tree.insert_new_leaf(phi, rphi, A, phi0)
        right = phi0.node.el_right
        if right is not None:  # 木が空だった最初の葉は MRU/MFU に入らない（上流どおり）
            self._add_to_mru(right)
            self._add_to_mfu(right)
        self.stats.nAdd += 1
        self.stats.cpuAdd += time.perf_counter() - t0
        return new

    def _add_clearing(self, phi, rphi, A) -> Leaf:
        """満杯かつ ``clearingIfFull on``：木を空にし、新しい点と MRU/MFU の葉だけを入れ直す。

        入れ直した葉は (φ, R, A) から作り直すので EOA の成長と使用回数は失われる（上流どおり）。
        """
        tree = self.tree
        temp_leaves: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # 上流は chemComp の複製
        temp_mfu = list(self.mfu)
        in_lists: list[tuple[bool, bool]] = []
        for leaf in self.mru:
            temp_leaves.insert(0, (leaf.phi, leaf.rphi, leaf.A))
            before = len(temp_mfu)
            temp_mfu = [x for x in temp_mfu if x is not leaf]
            in_lists.append((True, before - len(temp_mfu) != 0))
        for leaf in temp_mfu:
            temp_leaves.insert(0, (leaf.phi, leaf.rphi, leaf.A))
            in_lists.append((False, True))
        self._clear_tree()
        self.nAddFromLastBalance = 0
        _, new = tree.insert_new_leaf(phi, rphi, A, None)
        phi_temp = tree.tree_min(tree.root)
        it = len(in_lists) - 1
        for c_phi, c_rphi, c_A in temp_leaves:
            near, _ = tree.insert_new_leaf(c_phi, c_rphi, c_A, None)
            right = near.node.el_right
            if right is not None:
                if in_lists[it][0]:
                    self.mru.insert(0, right)
                if in_lists[it][1]:
                    self.mfu.insert(0, right)
            it -= 1
        if len(self.mru) < self.maxSizeMRU:
            self.mru.insert(0, phi_temp)
        if len(self.mfu) < self.maxSizeMFU:
            self.mfu.append(phi_temp)
        return new

    def _clear_tree(self) -> None:
        self.tree.clear()
        self.mru.clear()
        self.mfu.clear()
        self.to_remove.clear()

    # --- clean and balance ---
    def clean_and_balance(self) -> bool:
        """`ISAT::cleanAndBalance`。

        1) 成長しすぎて削除予定の葉を消す。
        2) 前回から (nAdd+nUse+nGrow) が maxSizeBT·balanceFactorAddition を超えたら、
           使用回数が MRU 末尾の minUsedCoeff 倍未満の葉と、経過時間の maxTimeOldCoeff 以上使われていない葉を消し、
        3) 高さ >= maxHeightCoeff·log2(size) なら平衡化する。
        """
        for leaf in self.to_remove:
            self._clean_leaf(leaf)
        self.to_remove.clear()
        st = self.stats
        number_of_events = st.nAdd + st.nUse + st.nGrow
        if self.flagCleanAndBalance:
            if float(number_of_events - self.nAddFromLastBalance) > float(self.maxSizeBT) * self.balanceFactorAdd:
                self.nUseFromLastBalance = st.nUse
                self.nAddFromLastBalance = st.nAdd
                st.nRemovedLeaves = 0
                time_now = self.clock()
                diff = time_now - self.timeStart
                used_ref = self.mru[-1].n_used if self.mru else 0  # 上流は空の MRU で未定義
                rem = [x for x in self.tree.leaves()
                       if (x.n_used < used_ref * self.minUsedCoeff)
                       or ((time_now - x.last_time_use) > self.maxTimeOldCoeff * diff)]
                st.nRemovedLeaves = len(rem)
                for leaf in rem:
                    self._clean_leaf(leaf)
                size = self.tree.size
                if size > 1 and self.tree.height() >= self.maxHeightCoeff * math.log(size) / math.log(2):
                    self.tree.balance()
                self.nAddFromLastBalance = number_of_events
                st.nBalance += 1
                return True
        return False

    def _clean_leaf(self, leaf: Leaf) -> None:
        """`cleanLeaf`：MFU/MRU と木から外す（削除予定リストからも外す。上流は外さず宙吊りになる）。"""
        _remove(self.mfu, leaf)
        _remove(self.mru, leaf)
        if self.to_remove:
            _remove(self.to_remove, leaf)
        self.tree.delete_leaf(leaf)

    # --- MRU / MFU ---
    def _add_to_mru(self, phi: Leaf) -> None:
        mru = self.mru
        for i, x in enumerate(mru):
            if x is phi:
                del mru[i]
                mru.insert(0, phi)
                return
        if len(mru) >= self.maxSizeMRU:
            if not mru:
                return
            mru.pop()
        mru.insert(0, phi)

    def _add_to_mfu(self, phi: Leaf) -> None:
        mfu = self.mfu
        for i, x in enumerate(mfu):
            if x is phi:
                del mfu[i]
                if len(mfu) > 1:
                    _mfu_insert(mfu, phi)
                else:
                    mfu.insert(0, phi)
                return
        if len(mfu) < self.maxSizeMFU:
            if mfu:
                _mfu_insert(mfu, phi)
            else:
                mfu.insert(0, phi)
        elif mfu and mfu[-1].n_used < phi.n_used:
            mfu.pop()
            mfu.append(phi)

    def _add_to_remove_list(self, phi: Leaf) -> None:
        if not any(x is phi for x in self.to_remove):
            self.to_remove.append(phi)

    # --- 表示 ---
    def summary(self) -> dict:
        st = self.stats
        return {
            "size": self.tree.size, "depth": BinaryTree.depth(self.tree.root), "height": self.tree.height(),
            "nAdd": st.nAdd, "nGrow": st.nGrow, "nUse": st.nUse, "nBTS": st.nBTS, "nBTSR": st.nBTSR,
            "nMRU": st.nMRU, "nMFU": st.nMFU, "nCL": st.nCL, "nBalance": st.nBalance,
            "cpuRetrievePerQuery": st.cpuRet / max(st.nUse, 1), "cpuAddPerAdd": st.cpuAdd / max(st.nAdd, 1),
        }


def _remove(lst: list, item) -> None:
    for i, x in enumerate(lst):
        if x is item:
            del lst[i]
            return


def _mfu_insert(mfu: list[Leaf], phi: Leaf) -> None:
    """上流 addToMFU の挿入：末尾から遡り、最初に used <= phi.used の要素の前へ入れる（無ければ先頭）。"""
    i = len(mfu)
    while i != 0:
        i -= 1
        if mfu[i].n_used <= phi.n_used:
            break
    mfu.insert(i, phi)
