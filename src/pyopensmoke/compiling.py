"""torch.compile を安全に使うための小道具。"""

from __future__ import annotations

import warnings

import torch


class CompiledWithFallback:
    """torch.compile した関数。コンパイルか実行に失敗したら 1 回だけ警告し、以後は元の関数で計算する。

    CPU ではコンパイラ（C++）が無い・古いなど環境に依存した失敗がありうるので、計算自体は止めない。
    元の関数でも同じ例外が出る本物の誤りは、そのまま呼び出し側に上がる。
    """

    def __init__(self, fn, what: str, **compile_options):
        self.eager = fn
        self.what = what
        self.compiled = torch.compile(fn, **compile_options)
        self.failed = False

    def __call__(self, *args, **kwargs):
        if not self.failed:
            try:
                return self.compiled(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001  コンパイラの不具合はさまざまな例外で出る
                self.failed = True
                warnings.warn(f"{self.what}をコンパイルできないため eager で計算する: "
                              f"{type(exc).__name__}: {exc}"[:500], RuntimeWarning, stacklevel=2)
        return self.eager(*args, **kwargs)


def raise_recompile_limit(limit: int = 64) -> None:
    """形ごとの再コンパイルが既定の上限（8）に達して黙って eager に落ちないようにする。"""
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(cfg, name) and getattr(cfg, name) < limit:
            setattr(cfg, name, limit)
