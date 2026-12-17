"""torch.compile の失敗時に eager へ戻る仕組み。"""

import pytest
import torch

from pyopensmoke.compiling import CompiledWithFallback


def test_falls_back_to_eager_once_and_warns():
    f = CompiledWithFallback(lambda x: 2 * x, "試験用の関数")

    def broken(*_args):
        raise RuntimeError("compiler not available")

    f.compiled = broken
    with pytest.warns(RuntimeWarning, match="試験用の関数"):
        assert f(torch.ones(2)).tolist() == [2.0, 2.0]
    assert f.failed
    assert f(torch.ones(1)).tolist() == [2.0]  # 2 回目からは警告なしで eager


def test_genuine_errors_still_raise():
    f = CompiledWithFallback(lambda x: x @ x, "試験用の関数")
    f.compiled = f.eager
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError):
        f(torch.ones(2, 3))
