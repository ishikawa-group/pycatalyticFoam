"""積層体の電位など、対称正定値の LDU 行列に対する倍精度 PCG。

有限体積の電位式では行列要素がコンダクタンス [S]、右辺が電流 [A]、
解が電位 [V]。境界・反応の寄与を含めた行列を渡す。体積による行ごとの
除算は対称性を壊すため行わない。基準電位が未定の特異系は対象外。
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .solvers import LduAddressing, SolverPerformance, ldu_matvec_batched

__all__ = ["LduBiCGStab", "RefactorPolicy", "SymmetricLduSolver", "max_cross_section", "solve_reusing"]

# 変数分離の前処理の断面のセル数の上限（断面の密な固有値分解の大きさ）。H100 の倍精度で固有値分解は
# 2048 で 0.07 s、4096 で 0.25 s、8192 で 1.3 s、12000 で 3.4 s（作業領域を含め 7 GB）。分解は RefactorPolicy で
# 使い回すので、断面 10400 セル・41.6 万セルの非等温の平板でも 1 ステップ 1.4 s。CPU（Apple M 系）は 2048 で 0.6 s。
_MAX_CROSS_SECTION = {"cpu": 2048, "cuda": 12000}


def max_cross_section(device) -> int:
    """``device`` で変数分離の前処理を作る断面のセル数の既定の上限。"""
    return _MAX_CROSS_SECTION.get(torch.device(device).type, _MAX_CROSS_SECTION["cpu"])


def _keep(old: torch.Tensor | None, new: torch.Tensor) -> torch.Tensor:
    """``new`` の値を ``old`` の記憶領域に写して返す（形・型・デバイスが同じとき）。

    CUDA グラフは記録したときのテンソルの番地を読むので、係数や前処理を作り直しても番地を変えない。
    """
    if old is not None and old.shape == new.shape and old.dtype == new.dtype and old.device == new.device:
        return old.copy_(new)
    return new.clone()


_CHUNK = 4  # CUDA で収束を確かめる反復の間隔（＝グラフ 1 回の反復数）


def _capture(device, bodies: dict):
    """``bodies``（名前 → 反復をまとめた関数）を CUDA グラフに記録する。記録できなければ None。

    準備運動（cuBLAS などの初期化）を側のストリームで 1 回ずつ済ませてから記録する。準備運動は状態を書き換えるので、
    呼び出し側は再生の前に状態を詰め直す。記録の失敗（記録中に使えない演算など）は None を返して記録しない解き方に戻す。
    """
    current = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)
    side.wait_stream(current)
    try:
        with torch.cuda.stream(side):
            for body in bodies.values():
                body()
        current.wait_stream(side)
        pool = torch.cuda.graph_pool_handle()
        graphs = {}
        for name, body in bodies.items():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=side):
                body()
            graphs[name] = g
    except RuntimeError:
        torch.cuda.synchronize(device)
        return None
    return graphs


def _graph_allowed(flag: bool, failed: bool, b: torch.Tensor, max_iter: int) -> bool:
    return flag and not failed and b.is_cuda and max_iter >= _CHUNK and not torch.cuda.is_current_stream_capturing()


def _coordinates(centres):
    """セル中心 [m] の丸め誤差を無視して、各軸の座標に順番を振る。"""
    xyz = centres.detach().cpu().numpy()
    # 許容差は格子全体の大きさに対して取る（2 次元の格子の厚さ方向のように、ある軸の幅が丸め誤差だけのとき、
    # その軸の幅に対して取ると丸め誤差の違いを別の座標と見なしてしまう）
    tol = max(float(np.ptp(xyz, axis=0).max()), 1e-300) * 1e-10
    labels = []
    for x in xyz.T:
        order = np.argsort(x)
        rank = np.empty(len(x), dtype=np.int64)
        rank[order] = np.r_[0, np.cumsum(np.diff(x[order]) > tol)]
        labels.append(rank)
    return labels


class _Separable:
    """x 方向に同じ断面を積んだ格子。断面内の穴や不均一な層厚を許す。"""

    @classmethod
    def build(cls, xyz, owner, neighbour, device, max_cross=_MAX_CROSS_SECTION["cpu"]):
        x, y, z = xyz
        k = int(x.max()) + 1
        m, rem = divmod(len(x), k)
        # 断面の固有値問題と余弦変換を密行列で扱える範囲に限る（``max_cross_section`` を参照）。
        if rem or not 2 <= k <= 512 or not 1 <= m <= max_cross:
            return None
        order = np.lexsort((x, z, y))
        pos = np.argsort(order)
        if not np.array_equal(pos % k, x):
            return None
        yz = y * (z.max() + 1) + z
        if not np.all(yz[order].reshape(m, k) == yz[order[::k], None]):
            return None
        # 断面間の面は同一の (y,z) を結ぶ隣接面だけ。全ての列が連続すること。
        i, j = pos[owner], pos[neighbour]
        axial = x[owner] != x[neighbour]
        if np.any((i[axial] // k != j[axial] // k) | (np.abs(i[axial] - j[axial]) != 1)):
            return None
        if np.unique(np.minimum(i[axial], j[axial])).size != m * (k - 1):
            return None

        self = cls()
        self.m, self.k = m, k
        self.order = torch.as_tensor(order, device=device)
        self.pos = torch.as_tensor(pos, device=device)
        self.faces = torch.as_tensor((i // k) * m + j // k, device=device)
        self.axial = torch.as_tensor(np.flatnonzero(axial), device=device)
        self.rows = torch.as_tensor(i[axial] // k, device=device)
        # 自由端の一次元差分 L の正規直交固有ベクトル（離散余弦変換）。
        t = torch.arange(k, dtype=torch.float64, device=device)
        self.cos = torch.cos((t[:, None] + 0.5) * (math.pi / k) * t) * math.sqrt(2 / k)
        self.cos[:, 0] = 1 / math.sqrt(k)
        self.freq = 4 * torch.sin(t * (math.pi / (2 * k))).square()
        return self

    def factor(self, diag, lower):
        """M = B ⊗ I + D ⊗ L を変数分離する。実際の A の係数は変更しない。

        B は x 方向に一定な部分空間への直交射影 PᵀAP（P は定数の延長を正規化）。
        D は列ごとの軸方向コンダクタンスの平均。B の正定値性は A から従い、
        D で対角スケーリングすると全周波数で同じ断面の固有基底を使える。
        """
        m, k = self.m, self.k
        a = diag.new_zeros(m * m).index_add_(0, self.faces, lower).view(m, m)
        b = a + a.T
        b.diagonal().add_(diag[self.order].view(m, k).sum(1))
        b.div_(k)
        d = diag.new_zeros(m).index_add_(0, self.rows, lower[self.axial].abs()) / (k - 1)
        if not bool((d > 0).all()):
            return False
        s = d.rsqrt()
        values, vectors = torch.linalg.eigh(b * (s[:, None] * s))
        if not bool((values > 0).all()):
            return False
        self.basis = _keep(getattr(self, "basis", None), s[:, None] * vectors)
        self.inv = _keep(getattr(self, "inv", None), (values[:, None] + self.freq).reciprocal())
        return True

    def tensors(self):
        """``__call__`` が読むテンソル（CUDA グラフの番地の確認用）。"""
        return self.order, self.pos, self.basis, self.inv, self.cos

    def __call__(self, r):
        block = r.index_select(1, self.order).view(-1, self.m, self.k)
        modes = self.basis.T @ block @ self.cos
        z = self.basis @ (modes * self.inv) @ self.cos.T
        return z.flatten(1).index_select(1, self.pos)


class _Lines:
    """同じ (x,y) の列ごとのブロック Jacobi。z 方向に強く結合した薄層向け。"""

    @classmethod
    def build(cls, xyz, owner, neighbour, device, max_cross=None):
        x, y, z = xyz
        order = np.lexsort((z, y, x))
        xy = x * (y.max() + 1) + y
        start = np.flatnonzero(np.r_[True, np.diff(xy[order]) != 0])
        sizes = np.diff(np.r_[start, len(x)])
        width = int(sizes.max())
        count = len(start)
        # 短い列は逆行列を一度だけ作る。長い列や過大な詰め物は避ける。
        if width > 64 or count * width**2 > min(64 * len(x), 8_000_000):
            return None
        faces = np.flatnonzero(xy[owner] == xy[neighbour])
        if not len(faces):
            return None
        line = np.repeat(np.arange(count), sizes)
        pos = np.empty_like(order)
        pos[order] = line * width + np.arange(len(order)) - start[line]
        i, j = pos[owner[faces]], pos[neighbour[faces]]
        self = cls()
        self.count, self.width = count, width
        self.pos = torch.as_tensor(pos, device=device)
        self.faces = torch.as_tensor(faces, device=device)
        self.entries = torch.as_tensor(i * width + j % width, device=device)
        return self

    def factor(self, diag, lower):
        # 主部分行列をそのまま取る。途中で切れた列は非対角がゼロになり独立。
        # 短い三重対角系では毎反復の前進・後退代入による CUDA 起動を省く。
        n, w = self.count, self.width
        a = diag.new_zeros(n * w * w).index_add_(0, self.entries, lower[self.faces]).view(n, w, w)
        b = a + a.mT
        b.diagonal(dim1=1, dim2=2).copy_(diag.new_ones(n * w).scatter_(0, self.pos, diag).view(n, w))
        inv, info = torch.linalg.inv_ex(b)
        self.inv = _keep(getattr(self, "inv", None), (inv + inv.mT) * 0.5)  # 丸めの範囲でも前処理の対称性を保つ
        return bool((info == 0).all())

    def tensors(self):
        """``__call__`` が読むテンソル（CUDA グラフの番地の確認用）。"""
        return self.pos, self.inv

    def __call__(self, r):
        x = r.new_zeros(len(r), self.count * self.width).index_copy_(1, self.pos, r)
        z = torch.bmm(self.inv, x.view(len(r), self.count, self.width).permute(1, 2, 0))
        return z.permute(2, 0, 1).flatten(1).index_select(1, self.pos)


class _PcgState:
    """PCG の反復の状態。CUDA グラフでは番地を固定した静的な領域として使い回す。"""

    __slots__ = ("active", "broken", "p", "r", "rho", "steps", "target", "x")

    def __init__(self, **values):
        for name in self.__slots__:
            setattr(self, name, values[name])

    @classmethod
    def empty(cls, nrhs: int, n: int, like: torch.Tensor):
        vec = like.new_zeros(nrhs, n)
        col = like.new_zeros(nrhs, 1)
        flag = torch.zeros(nrhs, 1, dtype=torch.bool, device=like.device)
        return cls(x=vec, r=vec.clone(), p=vec.clone(), rho=col, active=flag, broken=flag.clone(),
                   steps=torch.zeros(nrhs, 1, dtype=torch.long, device=like.device), target=col.clone())

    def load(self, other: _PcgState):
        for name in self.__slots__:
            getattr(self, name).copy_(getattr(other, name))


class SymmetricLduSolver:
    """固定格子用の PCG。対称性を仮定し、非対角は lower だけ受け取る。

    cell_centres は (セル数, 3) [m]。auto は x 方向に押し出した格子で
    separable（変数分離）、次に z 方向の短い列で line、座標がない場合や
    適した並びがない場合は jacobi を使う。軸が異なる場合は座標列を入れ替える。
    使用中の方式は preconditioner を参照。接続・座標の変更時は作り直す。
    数値計算専用で自動微分には対応しない。``max_cross`` は変数分離の断面のセル数の上限
    （省略時は ``max_cross_section(格子のデバイス)``）。

    CUDA では反復 4 回ぶん（収束の確認の間隔）を CUDA グラフに記録して再生し、1 反復に数十個ある小さなカーネルの
    起動を 1 回にまとめる。演算と順序は記録しない場合と同じ。``cuda_graph`` で切り替える（省略時はクラス属性
    ``SymmetricLduSolver.cuda_graph``）。記録できなかったときは、その解き手では記録せずに解く。
    """

    cuda_graph: bool = True

    def __init__(
        self,
        addr: LduAddressing,
        cell_centres: torch.Tensor | None = None,
        *,
        preconditioner: str = "auto",
        max_cross: int | None = None,
        cuda_graph: bool | None = None,
    ):
        if preconditioner not in ("auto", "separable", "line", "jacobi"):
            raise ValueError(f"未知の前処理: {preconditioner}")
        if addr.n_cells <= 0 or addr.owner.ndim != 1 or addr.owner.shape != addr.neighbour.shape:
            raise ValueError("正のセル数と、面数に等しい長さの owner, neighbour が必要")
        if addr.owner.device != addr.neighbour.device:
            raise ValueError("owner と neighbour は同じデバイスに置くこと")
        self.addr = addr
        self._block = None
        self.preconditioner = "jacobi"
        self._diag = self._lower = self._inv = None
        if cuda_graph is not None:
            self.cuda_graph = bool(cuda_graph)
        self._graphs: dict = {}  # 右辺数 → 記録したグラフと静的な状態
        self._graph_failed = False
        if cell_centres is not None and preconditioner != "jacobi":
            if cell_centres.shape != (addr.n_cells, 3):
                raise ValueError("cell_centres は (セル数, 3) が必要")
            xyz = _coordinates(cell_centres)
            owner, neighbour = addr.owner.cpu().numpy(), addr.neighbour.cpu().numpy()
            cap = max_cross_section(addr.owner.device) if max_cross is None else int(max_cross)
            for name, kind in (("separable", _Separable), ("line", _Lines)):
                if preconditioner in ("auto", name):
                    self._block = kind.build(xyz, owner, neighbour, addr.owner.device, cap)
                    if self._block is not None:
                        self.preconditioner = name
                        break

    def _check(self, a, shape):
        if a.shape != shape or a.dtype != torch.float64 or a.device != self.addr.owner.device:
            raise ValueError(f"{shape} の float64 を格子と同じデバイスに置くこと")

    @torch.no_grad()
    def update(self, diag: torch.Tensor, lower: torch.Tensor | None = None, *, refactor: bool | None = None):
        """対角・内部面の係数 [S] をコピーする。初回は lower も必要。

        update(diag) は触媒層の反応微分などの変化を想定し、前処理の分解を
        再利用する。lower も渡すと既定では再分解。refactor で上書きできる。
        変化が大きく反復数が増えた場合は refactor=True を指定する。
        Jacobi の逆対角は毎回更新する。いずれも行列積は最新の係数を使う。
        """
        self._check(diag, (self.addr.n_cells,))
        if lower is not None:
            self._check(lower, self.addr.owner.shape)
            self._lower = _keep(self._lower, lower)
        elif self._lower is None:
            raise ValueError("初回の update には lower が必要")
        refresh = lower is not None if refactor is None else refactor
        factor = self._block is not None and (refresh or self._diag is None)
        if factor and not self._block.factor(diag, self._lower):
            # 軸方向の結合がゼロなど、変数分離が成立しない場合も CG を使える。
            self._block = None
            self.preconditioner = "jacobi"
        self._diag = _keep(self._diag, diag)
        if self._block is None:
            self._inv = _keep(self._inv, diag.reciprocal())

    def _apply(self, r):
        return r * self._inv if self._block is None else self._block(r)

    def _matvec(self, x):
        return ldu_matvec_batched(self.addr, self._diag, self._lower, self._lower, x)

    def _step(self, s, first: bool):
        """PCG の 1 反復。``s`` の状態（x, r, p, rho, active, broken, steps, target）をその場で更新する。

        収束した右辺は active が偽になり、以後 x と r は変わらない（余分に回しても結果は同じ）。
        """
        r, p, rho, active = s.r, s.p, s.rho, s.active
        z = self._apply(r)
        new = (r * z).sum(1, keepdim=True)
        if first:
            p.copy_(z)
        else:
            p.mul_(torch.where(active, new / rho, 0.0)).add_(z)  # z + β p と同じ丸め
        rho.copy_(new)
        ap = self._matvec(p)
        pap = (p * ap).sum(1, keepdim=True)
        valid = (pap > 0) & (rho > 0) & torch.isfinite(pap) & torch.isfinite(rho)
        s.broken |= active & ~valid
        active &= valid
        alpha = torch.where(active, rho / pap, 0.0)
        s.x.addcmul_(alpha, p)
        r.addcmul_(-alpha, ap)
        s.steps += active
        active &= torch.linalg.vector_norm(r, dim=1, keepdim=True) > s.target

    def _graph_inputs(self):
        """グラフが読む係数と前処理のテンソル。番地が変わったら記録し直す。"""
        tensors = (self._diag, self._lower) + (self._block.tensors() if self._block is not None else (self._inv,))
        return tuple(t.data_ptr() for t in tensors)

    def _graph_for(self, s, nrhs: int):
        """右辺数 ``nrhs`` のグラフ（初回用と 2 回目以降用）。記録できなければ None。"""
        key = (self.preconditioner, self._graph_inputs())
        self._graphs = {k: v for k, v in self._graphs.items() if v[0] == key}
        if nrhs in self._graphs:
            return self._graphs[nrhs]
        st = _PcgState.empty(nrhs, self.addr.n_cells, self._diag)
        st.load(s)

        def chunk(first):
            def run():
                for k in range(_CHUNK):
                    self._step(st, first and k == 0)
            return run

        graphs = _capture(self._diag.device, {True: chunk(True), False: chunk(False)})
        if graphs is None:
            self._graph_failed = True
            return None
        entry = (key, st, graphs)
        self._graphs[nrhs] = entry
        return entry

    @torch.no_grad()
    def solve(
        self,
        b: torch.Tensor,
        x0: torch.Tensor | None = None,
        *,
        tol: float = 1e-12,
        rel_tol: float = 0.0,
        max_iter: int = 1000,
    ) -> tuple[torch.Tensor, SolverPerformance | list[SolverPerformance]]:
        """b, x0 は (セル数,) または (右辺数, セル数)。後者の info は右辺ごとのリスト。

        判定は ||b−Ax||₂ ≤ max(tol ||b||₂, rel_tol ||b−Ax₀||₂)。
        ||b||₂ がゼロなら 1 として絶対許容差を使う。報告値もこの右辺ノルムで
        規格化し、最後に真の残差を再計算する。初期値は省略時ゼロ。
        """
        if self._diag is None:
            raise RuntimeError("先に update で係数を設定すること")
        if min(tol, rel_tol, max_iter) < 0:
            raise ValueError("許容差と反復上限は非負が必要")
        single = b.ndim == 1
        if b.ndim not in (1, 2):
            raise ValueError("右辺は一次元または二次元が必要")
        self._check(b, (*b.shape[:-1], self.addr.n_cells))
        if x0 is not None:
            self._check(x0, b.shape)
        b = b.reshape(-1, self.addr.n_cells)
        # 初期値が大きく補正が微小な電位では、毎回の x₀ への加算で桁を失う。
        # A Δx = b − A x₀ を解き、最後に一度だけ足す。
        r = b.clone() if x0 is None else b - self._matvec(x0.reshape_as(b))

        def norm(v):
            return torch.linalg.vector_norm(v, dim=1, keepdim=True)

        scale = norm(b)
        scale = torch.where(scale == 0, 1.0, scale)
        initial = norm(r)
        target = torch.maximum(tol * scale, rel_tol * initial)
        active = initial > target
        s = _PcgState(x=torch.zeros_like(b), r=r, p=torch.empty_like(b), rho=torch.empty_like(initial),
                      active=active, broken=torch.zeros_like(active),
                      steps=torch.zeros_like(active, dtype=torch.long), target=target)
        # CUDA は複数反復ごとにだけホストへ戻す。収束済みの右辺はその場で固定。
        poll = _CHUNK if b.is_cuda else 1
        start = 0
        use = _graph_allowed(self.cuda_graph, self._graph_failed, b, max_iter)
        entry = self._graph_for(s, len(b)) if use else None
        if entry is not None:
            _, st, graphs = entry
            st.load(s)
            s = st
            while start + poll <= max_iter and bool(s.active.any()):
                graphs[start == 0].replay()
                start += poll
            if start + poll <= max_iter:
                start = max_iter  # 全部の右辺が収束した
        for it in range(start, max_iter):
            if it % poll == 0 and not bool(s.active.any()):
                break
            self._step(s, it == 0)

        x = s.x.clone() if entry is not None else s.x  # 静的な状態は次の解で上書きされる
        steps, broken = s.steps, s.broken
        if x0 is not None:
            x += x0.reshape_as(b)
        final = norm(b - self._matvec(x))
        # 未達の場合は、漸化式の丸め誤差による見かけの収束も成功扱いしない。
        stats = torch.cat((initial / scale, final / scale, steps, final <= target, broken), 1)
        logs = []
        for start, end, count, ok, failed in stats.tolist():
            info = SolverPerformance(f"PCG({self.preconditioner})", "", start, end, int(count), bool(ok))
            info.breakdown = bool(failed)
            logs.append(info)
        return (x[0], logs[0]) if single else (x, logs)


class _BicgState:
    """BiCGStab の反復の状態。CUDA グラフでは番地を固定した静的な領域として使い回す。"""

    __slots__ = ("alpha", "omega", "p", "r", "r_new", "rhat", "rho", "v", "x", "x_new")

    def __init__(self, b: torch.Tensor):
        for name in ("p", "r", "r_new", "rhat", "v", "x", "x_new"):
            setattr(self, name, torch.zeros_like(b))
        for name in ("alpha", "omega", "rho"):
            setattr(self, name, b.new_ones(()))

    def load(self, other: _BicgState):
        for name in self.__slots__:
            getattr(self, name).copy_(getattr(other, name))

    def accept(self):
        self.x.copy_(self.x_new)
        self.r.copy_(self.r_new)


class LduBiCGStab:
    """非対称の LDU 行列（対流・拡散の式など）の倍精度 BiCGStab（右前処理）。

    前処理は対称部分 (A + Aᵀ)/2 に対する ``SymmetricLduSolver`` の前処理（変数分離・線・Jacobi）。
    薄い層の拡散（z 方向の強い結合）を前処理が吸収し、流路の向きの対流の非対称は反復で扱う。
    対称部分で前処理が作れなければ Jacobi に戻る。

    CUDA では ``SymmetricLduSolver`` と同じく、収束の確認の間の反復 4 回ぶんを CUDA グラフに記録して再生する
    （``cuda_graph``、省略時はクラス属性 ``LduBiCGStab.cuda_graph``）。演算と順序は記録しない場合と同じ。
    """

    cuda_graph: bool = True

    def __init__(self, addr: LduAddressing, cell_centres: torch.Tensor | None = None, *,
                 preconditioner: str = "auto", max_cross: int | None = None, cuda_graph: bool | None = None):
        self.addr = addr
        self._sym = SymmetricLduSolver(addr, cell_centres, preconditioner=preconditioner, max_cross=max_cross)
        self._diag = self._lower = self._upper = None
        if cuda_graph is not None:
            self.cuda_graph = bool(cuda_graph)
        self._graph = None  # (番地の組, 静的な状態, グラフ)
        self._graph_failed = False

    @property
    def preconditioner(self) -> str:
        return self._sym.preconditioner

    @torch.no_grad()
    def update(self, diag: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, *, refactor: bool = True):
        """係数をコピーし、対称部分の前処理を作り直す（``refactor=False`` なら前の前処理を使い続ける）。"""
        self._sym.update(diag, 0.5 * (lower + upper), refactor=refactor)
        self._diag = _keep(self._diag, diag)
        self._lower = _keep(self._lower, lower)
        self._upper = _keep(self._upper, upper)

    def _matvec(self, x):
        return ldu_matvec_batched(self.addr, self._diag, self._lower, self._upper, x[None])[0]

    def _apply(self, r):
        return self._sym._apply(r[None])[0]

    def _step(self, s: _BicgState, fresh: bool):
        """BiCGStab の 1 反復。x_new, r_new に次の値を書く（x, r の受け入れは呼び出し側）。"""
        rho_new = torch.dot(s.rhat, s.r)
        if fresh:
            s.p.copy_(s.r)
        else:
            beta = (rho_new / s.rho) * (s.alpha / s.omega)
            s.p.copy_(s.r + beta * (s.p - s.omega * s.v))
        y = self._apply(s.p)
        s.v.copy_(self._matvec(y))
        s.alpha.copy_(rho_new / torch.dot(s.rhat, s.v))
        h = s.r - s.alpha * s.v
        z = self._apply(h)
        t = self._matvec(z)
        tt = torch.dot(t, t)
        s.omega.copy_(torch.where(tt > 0, torch.dot(t, h) / torch.where(tt > 0, tt, torch.ones_like(tt)),
                                  torch.zeros_like(tt)))
        s.x_new.copy_(s.x + s.alpha * y + s.omega * z)
        s.r_new.copy_(h - s.omega * t)
        s.rho.copy_(rho_new)

    def _graph_for(self, s: _BicgState):
        """収束の確認の間の反復 4 回（最初の反復が再出発かどうかで 2 つ）のグラフ。記録できなければ None。"""
        sym = self._sym
        ptrs = (self._diag, self._lower, self._upper, *(sym._block.tensors() if sym._block is not None
                                                         else (sym._inv,)))
        key = (len(s.x), sym.preconditioner, tuple(t.data_ptr() for t in ptrs))
        if self._graph is not None and self._graph[0] == key:
            return self._graph
        self._graph = None
        st = _BicgState(s.x)
        st.load(s)

        def chunk(fresh):
            def run():
                for k in range(_CHUNK):
                    self._step(st, fresh and k == 0)
                    if k < _CHUNK - 1:
                        st.accept()
            return run

        graphs = _capture(self._diag.device, {True: chunk(True), False: chunk(False)})
        if graphs is None:
            self._graph_failed = True
            return None
        self._graph = (key, st, graphs)
        return self._graph

    @torch.no_grad()
    def solve(self, b: torch.Tensor, x0: torch.Tensor | None = None, *, tol: float = 1e-12,
              max_iter: int = 1000) -> tuple[torch.Tensor, SolverPerformance]:
        """||b − A x||₂ ≤ tol ||b||₂ まで解く（b がゼロなら絶対値）。"""
        if self._diag is None:
            raise RuntimeError("先に update で係数を設定すること")
        s = _BicgState(b)
        if x0 is not None:
            s.x.copy_(x0)
        s.r.copy_(b - self._matvec(s.x) if x0 is not None else b)
        scale = float(torch.linalg.vector_norm(b)) or 1.0
        target = tol * scale
        initial = float(torch.linalg.vector_norm(s.r))
        s.rhat.copy_(s.r)
        it = 0
        converged = initial <= target
        breakdown = False
        poll = _CHUNK if b.is_cuda else 1
        graph = None
        if not converged and _graph_allowed(self.cuda_graph, self._graph_failed, b, max_iter):
            graph = self._graph_for(s)
            if graph is not None:
                graph[1].load(s)
                s, graph = graph[1], graph[2]
        x_good = s.x.clone()
        restarts = replaced = 0
        fresh = True
        while not converged and it < max_iter:
            if graph is not None and it + poll <= max_iter:
                # 反復 4 回をまとめて再生する（最後の反復の x_new, r_new は下の確認のあとに受け入れる）
                graph[fresh].replay()
                it += poll
            else:
                self._step(s, fresh)
                it += 1
            fresh = False
            if it % poll == 0 or it == max_iter:
                rn = float(torch.linalg.vector_norm(s.r_new))
                if not math.isfinite(rn) or not bool(torch.isfinite(s.x_new).all()) or float(s.omega) == 0.0:
                    # 破綻（ρ や ω が 0）：最後に有限だった解から、影の残差を取り直して再出発する
                    restarts += 1
                    if restarts > 5:
                        breakdown = True
                        s.x.copy_(x_good)
                        break
                    s.x.copy_(x_good)
                    s.r.copy_(b - self._matvec(s.x))
                    s.rhat.copy_(s.r)
                    fresh = True
                    continue
                s.accept()
                x_good.copy_(s.x)
                converged = rn <= target
                if converged and replaced < 3:
                    # 漸化式の残差は丸めで真の残差から離れる（大きな格子の温度で 1e-12 に対して真の残差 1e-10）。
                    # 真の残差で確かめ、届いていなければ真の残差から再出発する
                    r_true = b - self._matvec(s.x)
                    if float(torch.linalg.vector_norm(r_true)) > target:
                        replaced += 1
                        s.r.copy_(r_true)
                        s.rhat.copy_(r_true)
                        fresh, converged = True, False
            else:
                s.accept()
        x = s.x.clone()
        final = float(torch.linalg.vector_norm(b - self._matvec(x)))
        perf = SolverPerformance(f"PBiCGStab({self.preconditioner})", "", initial / scale, final / scale, it,
                                 final <= target)
        perf.breakdown = breakdown
        return x, perf


class RefactorPolicy:
    """前処理の分解（断面の固有値分解など）を、解の繰り返しのあいだ使い回す方針。

    擬似時間ステップのように係数が少しずつ変わる繰り返しでは、古い係数で作った前処理でも反復数はわずかしか
    増えない（行列積は常に最新の係数を使うので、解は変わらない）。初回、作り直してから ``every`` 回解いたとき、
    直前の反復数が作り直した直後の反復数の ``growth`` 倍 + ``slack`` を超えたときに作り直す。``every=1`` で毎回。
    """

    def __init__(self, every: int = 10, growth: float = 1.5, slack: int = 5):
        if every < 1 or growth < 1.0 or slack < 0:
            raise ValueError("every ≥ 1, growth ≥ 1, slack ≥ 0 が必要")
        self.every, self.growth, self.slack = int(every), float(growth), int(slack)
        self.since: int | None = None  # 作り直してから解いた回数
        self.base = self.last = 0  # 作り直した直後と直前の反復数
        self.count = 0  # 作り直した回数

    def due(self) -> bool:
        return self.since is None or self.since >= self.every or self.last > self.growth * self.base + self.slack

    def record(self, iterations: int, refactored: bool) -> None:
        if refactored or self.since is None:
            self.since, self.base = 0, int(iterations)
            self.count += 1
        self.since += 1
        self.last = int(iterations)


def solve_reusing(solver, policy: RefactorPolicy, coeffs: tuple, b: torch.Tensor, x0: torch.Tensor | None = None,
                  *, tol: float, max_iter: int, accept: float = 100.0):
    """``policy`` に従って前処理を使い回して解く。収束しなければ前処理を作り直して解き直し、それでも届かなければ
    初期値 0 から解き直す。

    ``solver`` は ``SymmetricLduSolver`` か ``LduBiCGStab``、``coeffs`` はその ``update`` に渡す係数
    （``(diag, lower)`` か ``(diag, lower, upper)``。``SymmetricLduSolver`` は 2 回目から ``lower=None`` でよい）。
    残差が ``tol`` の ``accept`` 倍以下なら収束とみなす（丸めの下限で止まった場合。格子が大きいと下限が上がる）。
    戻り値は ``(x, perf, ok)``
    （``perf`` は ``solver.solve`` の戻り値のまま）。``ok`` が偽なら呼び出し側で直接法などに切り替える。
    """

    def check(perf):
        infos = perf if isinstance(perf, list) else [perf]
        return all(i.converged or i.final_residual <= accept * tol for i in infos), max(i.n_iterations for i in infos)

    refactor = policy.due()
    solver.update(*coeffs, refactor=refactor)
    x, perf = solver.solve(b, x0, tol=tol, max_iter=max_iter)
    ok, iters = check(perf)
    if not ok and not refactor:
        solver.update(*coeffs, refactor=True)
        x, perf = solver.solve(b, x0, tol=tol, max_iter=max_iter)
        ok, iters = check(perf)
        refactor = True
    if not ok and x0 is not None:
        # 初期値が解から遠く ||A x₀|| ≫ ||b|| だと、真の残差の丸めの下限が tol ||b|| を超える。初期値 0 から解き直す
        x, perf = solver.solve(b, None, tol=tol, max_iter=max_iter)
        ok, iters = check(perf)
    policy.record(iters, refactor)
    return x, perf, ok
