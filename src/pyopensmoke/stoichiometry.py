"""化学量論と反応次数（OpenSMOKE++ `StoichiometricMap`）。

上流は「化学種ごとに、係数 1・2・3・0.5・その他 の反応を並べたリスト」という圧縮形式で
化学量論を保存している。ここでは読み込み時に密行列（化学種 × 反応）へ展開し、
計算は torch の行列演算で行う。

- `nu_reactants[s, j]`, `nu_products[s, j]`：化学量論係数（生成速度の計算に使う）
- `order_forward[s, j]`, `order_reverse[s, j]`：反応次数（濃度の積に使う。FORD/RORD で化学量論と異なり得る）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import static_any
from .xmlio import TokenStream


def net_progress_rate(k, forward, reverse):
    """Keep the OpenSMOKE operation order, including near equilibrium."""
    return (forward if reverse is None else forward - reverse) * k


def directional_progress_rates(k, forward, reverse):
    """Scale the concentration products used by net_progress_rate, in mechanism order."""
    net = net_progress_rate(k, forward, reverse)
    if reverse is None:
        return net, torch.zeros_like(net), net
    return forward * k, reverse * k, net


@dataclass
class Stoichiometry:
    nu_reactants: np.ndarray  # (n_species, n_reactions)
    nu_products: np.ndarray  # (n_species, n_reactions)
    order_forward: np.ndarray  # (n_species, n_reactions)
    order_reverse: np.ndarray  # (n_species, n_reactions)（可逆反応のみ非ゼロ）
    change_of_moles: np.ndarray  # (n_reactions,) Σν_生成物 − Σν_反応物

    @property
    def n_species(self) -> int:
        return self.nu_reactants.shape[0]

    @property
    def n_reactions(self) -> int:
        return self.nu_reactants.shape[1]

    @property
    def nu_net(self) -> np.ndarray:
        return self.nu_products - self.nu_reactants


def _read_classes(ts: TokenStream, n_species: int) -> list:
    """numX1..numX5（化学種ごとの件数）を 5 つ読む。"""
    out = []
    for _ in range(5):
        v = ts.vector_int()
        if len(v) != n_species:
            raise ValueError("化学量論ブロックの化学種数が一致しない")
        out.append(v)
    return out


def _read_lists(ts: TokenStream) -> tuple:
    """jX1..jX5（反応番号、1 始まり）と valueX5 を読む。"""
    j = [[k - 1 for k in ts.vector_int()] for _ in range(5)]
    value5 = ts.vector_float()
    return j, value5


def _fill(matrix: np.ndarray, nums: list, lists: list, value5: list) -> None:
    """圧縮形式（化学種ごと・係数クラスごと）を密行列へ展開する。"""
    coefficient_of_class = [1.0, 2.0, 3.0, 0.5, None]
    n_species = matrix.shape[0]
    pointers = [0] * 5
    p5 = 0
    for i in range(n_species):
        for cls in range(5):
            for _ in range(nums[cls][i]):
                j = lists[cls][pointers[cls]]
                pointers[cls] += 1
                if cls == 4:
                    matrix[i, j] += value5[p5]
                    p5 += 1
                else:
                    matrix[i, j] += coefficient_of_class[cls]


def parse_stoichiometry(text: str, n_species: int, n_reactions: int) -> Stoichiometry:
    """`<Stoichiometry>` の本文を読む（`StoichiometricMap::ReadFromASCIIFile` と同じ順序）。"""
    ts = TokenStream(text)
    num_dir = _read_classes(ts, n_species)
    num_rev_tot = _read_classes(ts, n_species)
    num_rev_eq = _read_classes(ts, n_species)
    j_dir, v_dir5 = _read_lists(ts)
    j_rev_tot, v_rev_tot5 = _read_lists(ts)
    j_rev_eq, v_rev_eq5 = _read_lists(ts)
    change_of_moles = np.array(ts.vector_float(), dtype=float)
    explicit_orders = ts.bool()

    nu_r = np.zeros((n_species, n_reactions))
    nu_p = np.zeros((n_species, n_reactions))
    _fill(nu_r, num_dir, j_dir, v_dir5)
    _fill(nu_p, num_rev_tot, j_rev_tot, v_rev_tot5)

    if explicit_orders:
        lam_num_dir = _read_classes(ts, n_species)
        lam_num_rev = _read_classes(ts, n_species)
        lam_j_dir, lam_v_dir5 = _read_lists(ts)
        lam_j_rev, lam_v_rev5 = _read_lists(ts)
    else:
        lam_num_dir, lam_j_dir, lam_v_dir5 = num_dir, j_dir, v_dir5
        lam_num_rev, lam_j_rev, lam_v_rev5 = num_rev_eq, j_rev_eq, v_rev_eq5
    ord_f = np.zeros((n_species, n_reactions))
    ord_r = np.zeros((n_species, n_reactions))
    _fill(ord_f, lam_num_dir, lam_j_dir, lam_v_dir5)
    _fill(ord_r, lam_num_rev, lam_j_rev, lam_v_rev5)
    if len(change_of_moles) != n_reactions:
        raise ValueError("changeOfMoles の長さが反応数と一致しない")
    return Stoichiometry(nu_r, nu_p, ord_f, ord_r, change_of_moles)


class ConcentrationProducts:
    """反応ごとの濃度の積 Π_s c_s^λ_sj（`StoichiometricMap::ProductOfConcentrations`）。

    次数 1・2・3 は掛け算で厳密に計算する。次数 < 1 を含む反応（上流の「非素反応」）は
    上流と同じ平滑化（`ProductOfConcentrationsForNonElementaryReactions`）を使い、
    濃度 0 付近で導関数が発散しないようにする。それ以外の非整数次数は c^λ（c ≥ 0 に切り詰め）。
    """

    # 非素反応の平滑化定数（上流と同じ）
    C_STAR = 1.0e-8
    ALFA = 1.0e-5
    DELTA = 1.0e9

    def __init__(self, order: np.ndarray):
        n_species, n_reactions = order.shape
        slots = [np.nonzero(order[:, j])[0] for j in range(n_reactions)]
        k_max = max([len(s) for s in slots] + [1])
        idx = np.full((n_reactions, k_max), n_species, dtype=np.int64)  # 余りは末尾の「1」列を指す
        lam = np.ones((n_reactions, k_max))
        for j, s in enumerate(slots):
            idx[j, : len(s)] = s
            lam[j, : len(s)] = order[s, j]
        nonelementary = np.array(
            [bool(np.any(order[s, j] < 1.0)) for j, s in enumerate(slots)], dtype=bool
        )
        self.n_species = n_species
        self.index = torch.as_tensor(idx)
        self.order = torch.as_tensor(lam)
        self.nonelementary = torch.as_tensor(nonelementary)
        self._build_masks()

    def _build_masks(self):
        lam = self.order
        self.is1 = lam == 1.0
        self.is2 = lam == 2.0
        self.is3 = lam == 3.0
        other = ~(self.is1 | self.is2 | self.is3)
        self.smooth = other & (lam < 1.0) & self.nonelementary[:, None]
        self.general = other & ~self.smooth

    def to(self, device=None, dtype=None) -> ConcentrationProducts:
        new = object.__new__(ConcentrationProducts)
        new.n_species = self.n_species
        new.index = self.index.to(device=device)
        new.order = self.order.to(device=device, dtype=dtype)
        new.nonelementary = self.nonelementary.to(device=device)
        new._build_masks()
        return new

    def prepared(self):
        """被覆率の積分中に、固定の反応次数マスクを評価するたびに CUDA と同期しない。"""
        general, smooth = static_any(self.general), static_any(self.smooth)
        return lambda c: self._evaluate(c, general, smooth)

    def __call__(self, c: torch.Tensor) -> torch.Tensor:
        """c: (B, n_species) → (B, n_reactions)。"""
        return self._evaluate(c, static_any(self.general), static_any(self.smooth))

    def _evaluate(self, c, general, smooth):
        ones = torch.ones_like(c[:, :1])
        c_ext = torch.cat([c, ones], dim=1)
        f = c_ext[:, self.index]  # (B, n_r, K)
        lam = self.order
        val = torch.where(self.is1, f, torch.ones_like(f))
        val = torch.where(self.is2, f * f, val)
        val = torch.where(self.is3, f * f * f, val)
        if general:
            base = torch.where(self.general, f.clamp_min(0.0), torch.ones_like(f))
            val = torch.where(self.general, torch.pow(base, lam), val)
        if smooth:
            H = 1.50 * np.log(self.ALFA / (1.0 - self.ALFA))
            K = 2.00 * np.log((1.0 - self.ALFA) / self.ALFA) / self.C_STAR
            fs = torch.where(self.smooth, f, torch.ones_like(f))
            m = (torch.tanh(K * fs + H) + 1.0) / 2.0
            base = (fs + m / self.DELTA).clamp_min(1e-300)
            gamma = m * torch.pow(base, lam) + (1.0 - m) * self.C_STAR ** (lam - 1.0) * fs
            val = torch.where(self.smooth, gamma, val)
        out = val[..., 0]
        for k in range(1, val.shape[-1]):
            out = out * val[..., k]
        return out
