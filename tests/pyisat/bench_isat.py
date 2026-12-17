"""ISAT 本体の所要時間（pytest は集めない。``python tests/pyisat/bench_isat.py`` で実行）。

NEQ=32（H2/O2-Rh の不均一組成ベクトル相当）、2 次の写像、低次元の多様体上の点で表を作り、
add・grow・retrieve（当たり／外れ）の 1 回あたりを測る。
"""
import argparse
import itertools
import time

import numpy as np

from pyisat import ISAT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--fill", type=int, default=5000, help="表を作る問い合わせ数")
    ap.add_argument("--queries", type=int, default=20000)
    ap.add_argument("--qr", default="NoPivoting")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    n = args.n
    rng = np.random.default_rng(0)
    V = np.linalg.qr(rng.normal(size=(n, 4)))[0].T
    counter = itertools.count()

    def sample(scale=1.0):
        s = rng.uniform(0, 1, size=3) * scale
        return 0.1 + 0.3 * (s[0] * V[0] + s[1] * V[1] + s[2] * V[2]) + 0.05 * np.sin(4 * s[0]) * V[3]

    mapf = lambda x: x + 2.0 * x ** 2
    jac = lambda x: np.eye(n) + 4.0 * np.diag(x)

    isat = ISAT(np.ones(n), args.tol, n, clock=lambda: float(next(counter)))
    isat.set_qr_type(args.qr)
    isat.maxSizeBT = 10 ** 6
    isat.maxSizeMRU = isat.maxSizeMFU = 250
    isat.maxSearchMRU = isat.maxSearchMFU = 100
    isat.flagCleanAndBalance = False
    t_add = t_grow = 0.0
    n_add = n_grow = 0
    for _ in range(args.fill):
        q = sample()
        found, leaf = isat.retrieve(q)
        if found:
            isat.interpol(q, leaf)
            continue
        r = mapf(q)
        t0 = time.perf_counter()
        if isat.grow(q, r, leaf):
            t_grow += time.perf_counter() - t0
            n_grow += 1
            continue
        A = jac(q)
        t0 = time.perf_counter()
        isat.add(q, r, A, leaf)
        t_add += time.perf_counter() - t0
        n_add += 1
    print(f"n={n} tol={args.tol} leaves={isat.size} depth={isat.tree.depth(isat.tree.root)} qr={args.qr}")
    print(f"add  : {t_add / max(n_add, 1) * 1e6:8.1f} us/add  ({n_add})")
    print(f"grow : {t_grow / max(n_grow, 1) * 1e6:8.1f} us/grow ({n_grow})")
    t_hit = t_miss = 0.0
    hits = misses = 0
    for _ in range(args.queries):
        q = sample()
        t0 = time.perf_counter()
        found, leaf = isat.retrieve(q)
        dt = time.perf_counter() - t0
        if found:
            t_hit += dt
            hits += 1
            isat.interpol(q, leaf)
        else:
            t_miss += dt
            misses += 1
    st = isat.stats
    print(f"retrieve hit : {t_hit / max(hits, 1) * 1e6:8.1f} us/query ({hits})")
    print(f"retrieve miss: {t_miss / max(misses, 1) * 1e6:8.1f} us/query ({misses})")
    print(f"BTS={st.nBTS} BTSR={st.nBTSR} MRU={st.nMRU} MFU={st.nMFU} CL={st.nCL}")
    t0 = time.perf_counter()
    isat.tree.balance()
    print(f"balance: {time.perf_counter() - t0:.3f} s  depth -> {isat.tree.depth(isat.tree.root)}")


if __name__ == "__main__":
    main()
