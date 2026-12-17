import os

import pytest


@pytest.fixture(autouse=True)
def disable_chemistry_compile_by_default(monkeypatch):
    """短い計算では化学の torch.compile を既定で切り、外部からの指定は尊重する。"""
    if "PYCATALYTICFOAM_COMPILE" not in os.environ:
        monkeypatch.setenv("PYCATALYTICFOAM_COMPILE", "0")
