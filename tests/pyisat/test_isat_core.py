"""ISAT 本体：(a) 解析的な写像での検索誤差と統計、(c) 平衡化・削除で葉が失われないこと、EOA の性質。"""
import itertools

import numpy as np
import pytest

from pyisat import ISAT, qr_r
from pyisat.tree import BinaryTree, in_eoa

N = 6


def _event_clock():
    """決定的な時計（呼ばれるたびに 1 進む）。上流の std::clock() の代わり。"""
    counter = itertools.count()
    return lambda: float(next(counter))


def _manifold(rng, n=N):
    """組成空間らしい低次元の曲面上の点（6 次元に埋め込んだ 2 次元）。"""
    V = np.linalg.qr(rng.normal(size=(n, 3)))[0].T

    def sample():
        s, t = rng.uniform(0, 1, size=2)
        return 0.1 + 0.3 * (s * V[0] + t * V[1]) + 0.09 * np.sin(3 * s) * V[2]
    return sample


def _drive(isat, mapf, jac, sample, nq):
    errors = []
    for _ in range(nq):
        q = sample()
        found, leaf = isat.retrieve(q)
        if found:
            errors.append(np.linalg.norm(isat.interpol(q, leaf) - mapf(q)))
        else:
            r = mapf(q)
            if not isat.grow(q, r, leaf):
                isat.add(q, r, jac(q), leaf)
        isat.clean_and_balance()
    return np.array(errors)


def _check_tree(tree: BinaryTree):
    """親子・葉の逆参照・走査数の整合を確かめ、葉の集合を返す。"""
    leaves = list(tree.leaves())
    assert len(leaves) == tree.size == tree.size_crossing_tree()
    for leaf in leaves:
        assert leaf.alive
        assert leaf.node is not None
        assert leaf is leaf.node.el_left or leaf is leaf.node.el_right
        np.testing.assert_array_equal(tree.phi_store[leaf.slot], leaf.phi)
    stack = [tree.root] if tree.size > 1 else []
    nodes = 0
    while stack:
        node = stack.pop()
        nodes += 1
        assert (node.left is None) != (node.el_left is None)
        assert (node.right is None) != (node.el_right is None)
        for child in (node.left, node.right):
            if child is not None:
                assert child.parent is node
                stack.append(child)
    if tree.size > 1:
        assert nodes == tree.size - 1  # 全二分木：節 = 葉 - 1
    alive_slots = np.isfinite(tree.phi_store[:, 0]).sum()
    assert alive_slots == tree.size
    return {leaf.index for leaf in leaves}


@pytest.mark.parametrize("qr_type", [0, 1, 2])
def test_linear_map_is_exact(qr_type):
    """線形写像なら補間は厳密：最初の 1 回だけ add、あとは grow か retrieve で誤差は丸め程度。"""
    rng = np.random.default_rng(0)
    M = np.eye(N) + 0.2 * rng.normal(size=(N, N))
    c = rng.normal(size=N)
    isat = ISAT(np.ones(N), 1e-3, N, clock=_event_clock())
    isat.set_qr_type(qr_type)
    nq = 2000
    err = _drive(isat, lambda x: M @ x + c, lambda x: M, _manifold(rng), nq)
    st = isat.stats
    assert st.nAdd == 1
    assert st.nGrow >= 1
    assert st.nUse + st.nGrow + st.nAdd == nq
    assert st.nUse == err.size
    assert err.max() < 1e-12
    assert st.nBTS + st.nBTSR + st.nMRU + st.nMFU + st.nCL <= st.nUse
    assert isat.size == 1


@pytest.mark.parametrize("qr_type", [0, 1, 2])
def test_quadratic_map_error_near_tolerance(qr_type):
    """2 次の写像：検索誤差はほぼ tol 以下（ISAT は厳密な上界ではない。上流と同じく EOA の外挿で少し超える）。

    """
    rng = np.random.default_rng(1)
    alpha, tol = 2.0, 1e-3
    isat = ISAT(np.ones(N), tol, N, clock=_event_clock())
    isat.set_qr_type(qr_type)
    nq = 3000
    err = _drive(isat, lambda x: x + alpha * x ** 2, lambda x: np.eye(N) + 2 * alpha * np.diag(x),
                 _manifold(rng), nq)
    st = isat.stats
    assert st.nUse + st.nGrow + st.nAdd == nq
    assert st.nUse > 0.2 * nq
    assert st.nAdd > 10
    assert np.quantile(err, 0.99) < 1.5 * tol
    assert err.max() < 2.5 * tol
    _check_tree(isat.tree)


@pytest.mark.parametrize("qr_type", [0, 1, 2])
def test_eoa_grow_contains_query_and_old_ellipsoid(qr_type):
    rng = np.random.default_rng(2)
    tol = 1e-2
    A = np.eye(N) + 0.3 * rng.normal(size=(N, N))
    isat = ISAT(np.ones(N), tol, N, clock=_event_clock())
    isat.set_qr_type(qr_type)
    phi0 = rng.uniform(size=N)
    leaf = isat.add(phi0, A @ phi0, A, None)
    old_LT = leaf.LT.copy()
    # 古い EOA の内部の点
    inside = []
    for _ in range(200):
        y = rng.normal(size=N)
        y *= rng.uniform(0, 1) ** (1 / N) / np.linalg.norm(y)
        inside.append(phi0 + np.linalg.solve(old_LT, y))
    q = phi0 + 5 * np.linalg.solve(old_LT, rng.normal(size=N) / np.sqrt(N))
    assert not in_eoa(leaf, q)
    assert isat.grow(q, A @ q, leaf)  # 線形写像なので誤差 0 → 成長できる
    assert abs(np.linalg.norm(leaf.LT @ (q - phi0)) - 1.0) < 1e-10
    assert in_eoa(leaf, q)
    assert all(np.linalg.norm(leaf.LT @ (p - phi0)) <= 1.0 + 1e-10 for p in inside)
    # 全方向で内包することを作用素ノルムでも確かめる
    assert np.linalg.norm(np.linalg.solve(old_LT.T, leaf.LT.T), 2) <= 1 + 1e-10
    assert leaf.n_grown == 1


@pytest.mark.parametrize("qr_type", [0, 1, 2])
def test_initial_eoa_and_bisector_in_input_coordinates(qr_type):
    """非対称の写像と不均一な出力重みで、Pope の入力空間の距離と切断面を確認。"""
    rng = np.random.default_rng(3)
    tol = 1e-3
    A = rng.normal(size=(N, N))
    B = rng.uniform(0.5, 2.0, size=N)
    isat = ISAT(B, tol, N, clock=_event_clock())
    isat.set_qr_type(qr_type)
    leaf = isat.add(np.zeros(N), np.zeros(N), A, None)
    U, s, Vt = np.linalg.svd(A)
    s2 = np.maximum(s, tol / (0.1 * np.sqrt(tol))) / tol
    At = B[:, None] * ((U * s2) @ Vt)
    metric = At.T @ At
    np.testing.assert_allclose(leaf.LT.T @ leaf.LT, metric, rtol=1e-10, atol=1e-10 * np.abs(metric).max())
    from pyisat.tree import Node

    q = rng.normal(size=N)
    other = isat.add(q, A @ q, A, leaf)
    normal = metric @ q
    np.testing.assert_allclose(Node(leaf, other).v, normal / np.linalg.norm(normal), atol=1e-12)
    sv = np.linalg.svd(At, compute_uv=False)
    assert leaf.rmin == pytest.approx(1 / sv[0]) and leaf.rmax == pytest.approx(1 / sv[-1])


def test_qr_matches_lapack():
    rng = np.random.default_rng(4)
    M = rng.normal(size=(9, 9))
    np.testing.assert_allclose(qr_r(M, "NoPivoting"), np.linalg.qr(M)[1], atol=1e-13)
    # Eigen の手順を写した純 numpy 版とも一致する
    from pyisat.qr import _householder_unpivoted
    m = M.copy()
    _householder_unpivoted(m)
    np.testing.assert_allclose(np.triu(m), qr_r(M, "NoPivoting"), atol=1e-13)
    scipy_linalg = pytest.importorskip("scipy.linalg")
    np.testing.assert_allclose(qr_r(M, "Partial"), scipy_linalg.qr(M, pivoting=True)[1], atol=1e-13)
    R = qr_r(M, "Full")
    np.testing.assert_allclose(np.linalg.svd(R, compute_uv=False), np.linalg.svd(M, compute_uv=False), rtol=1e-12)


def _filled_isat(n_leaves, seed=5, **kw):
    rng = np.random.default_rng(seed)
    isat = ISAT(np.ones(N), 1e-9, N, clock=_event_clock(), seed=seed)  # 小さな tol → ほぼ毎回 add
    isat.set_qr_type(2)
    for k, v in kw.items():
        setattr(isat, k, v)
    # 偏った順序（1 方向に単調）で入れて木を歪ませる
    xs = np.sort(rng.uniform(size=n_leaves))
    for x in xs:
        q = 0.1 + x * np.linspace(1, 2, N) + 1e-3 * rng.normal(size=N)
        found, leaf = isat.retrieve(q)
        if not found:
            isat.add(q, q, np.eye(N), leaf)
    return isat


def test_balance_keeps_every_leaf():
    isat = _filled_isat(400, flagCleanAndBalance=False)
    tree = isat.tree
    before = _check_tree(tree)
    depth_before = tree.depth(tree.root)
    assert len(before) == 400
    tree.balance()
    after = _check_tree(tree)
    assert after == before
    assert tree.depth(tree.root) < depth_before
    # 平衡化の後も各葉は自分の φ で見つかる（探索が自分か EOA で当たる葉に着く）
    for leaf in tree.leaves():
        found, _ = isat.retrieve(leaf.phi, peek=True)
        assert found


def test_delete_and_reinsert_consistency():
    isat = _filled_isat(120, seed=6, flagCleanAndBalance=False)
    tree = isat.tree
    ids = _check_tree(tree)
    rng = np.random.default_rng(7)
    leaves = list(tree.leaves())
    for leaf in rng.permutation(leaves)[:80]:
        isat._clean_leaf(leaf)
        ids.discard(leaf.index)
        assert _check_tree(tree) == ids
    for leaf in list(tree.leaves()):
        isat._clean_leaf(leaf)
    assert tree.size == 0 and tree.search(np.zeros(N)) is None
    # 上流では最後の葉を消すと root_=NULL で次の挿入が落ちる。ここでは空の木に戻って続けられる
    isat.add(np.zeros(N), np.zeros(N), np.eye(N), None)
    assert tree.size == 1 and _check_tree(tree)


def test_clean_and_balance_removes_old_leaves_and_rebalances():
    isat = _filled_isat(300, seed=8, flagCleanAndBalance=False)
    isat.flagCleanAndBalance = True
    isat.maxSizeBT = 1000
    isat.balanceFactorAdd = 0.01  # 10 イベントごと
    isat.maxHeightCoeff = 0.1     # 高さがあれば必ず平衡化
    isat.minUsedCoeff = 0.0
    isat.maxTimeOldCoeff = 1e9    # 古さでは消さない
    before = _check_tree(isat.tree)
    assert isat.clean_and_balance()
    assert isat.stats.nBalance == 1 and isat.stats.nRemovedLeaves == 0
    assert _check_tree(isat.tree) == before
    # 古さで消す：直近に使った 1 枚以外は「経過時間の 0.7 以上使われていない」
    isat.maxTimeOldCoeff = 0.7
    last = list(isat.tree.leaves())[17]
    for _ in range(5000):
        isat.clock()  # 時計を進める
    isat.retrieve(last.phi)
    isat.nAddFromLastBalance = -10**9
    assert isat.clean_and_balance()
    remaining = _check_tree(isat.tree)
    assert last.index in remaining
    assert isat.stats.nRemovedLeaves == len(before) - len(remaining) > 0


def test_full_table_replaces_least_frequently_used():
    isat = _filled_isat(30, seed=9, flagCleanAndBalance=False, maxSizeBT=30)
    assert isat.size == 30
    q = np.full(N, 5.0)
    found, leaf = isat.retrieve(q)
    assert not found
    victim = isat.mfu[-1]
    isat.add(q, q, np.eye(N), leaf)
    assert isat.size == 30 and not victim.alive
    _check_tree(isat.tree)
    # clearingIfFull：木を空にして新しい点と MRU/MFU だけを入れ直す
    isat.flagClearingIfFull = True
    keep = len({id(x) for x in isat.mru} | {id(x) for x in isat.mfu})
    q2 = np.full(N, 7.0)
    found, leaf = isat.retrieve(q2)
    isat.add(q2, q2, np.eye(N), leaf)
    assert isat.size == keep + 1
    _check_tree(isat.tree)


def test_mru_mfu_limits_and_brute_force(monkeypatch):
    from pyisat import IsatPhaseOptions

    isat = _filled_isat(5)
    opts = IsatPhaseOptions(ISAT=True, maxSearchMRU=1, maxSearchMFU=2)
    isat.configure(opts)
    isat.flagSearchBTSR = isat.flagSearchCL = False
    leaves = list(isat.tree.leaves())
    q = leaves[0].phi
    isat.mru, isat.mfu = leaves[1:], leaves[2:]
    visited = []

    def hit(leaf, _):
        visited.append(leaf.index)
        return leaf is leaves[4]

    monkeypatch.setattr("pyisat.isat.in_eoa", hit)
    assert not isat.retrieve(q, peek=True)[0]
    assert visited == [leaf.index for leaf in leaves[:4]]
    opts.searchBruteForce = True
    isat.configure(opts)
    assert isat.retrieve(q, peek=True) == (True, leaves[4])
