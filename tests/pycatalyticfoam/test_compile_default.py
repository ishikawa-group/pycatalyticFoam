"""化学の torch.compile の既定（conftest は短い試験のため PYCATALYTICFOAM_COMPILE=0 にしている）。"""

import shutil

import pytest
import torch

from pycatalyticfoam import CatalyticFoam

from ._cases import CASE
from .mock_mechanism import h2o2_mock


def _solver(tmp_path, name, **kwargs):
    case = tmp_path / name
    shutil.copytree(CASE, case)
    return CatalyticFoam.from_openfoam(case, verbose=False, **kwargs)


def test_default_compiles_except_isat_phases(tmp_path, monkeypatch):
    monkeypatch.delenv("PYCATALYTICFOAM_COMPILE", raising=False)
    s = _solver(tmp_path, "a", mechanism=h2o2_mock())
    assert s.compile_chemistry and s._compile_for("het")
    s.settings.isat_heterogeneous.enabled = True  # ISAT の相は既定ではコンパイルしない
    assert s._use_isat("het") and not s._compile_for("het")
    s = _solver(tmp_path, "b", mechanism=h2o2_mock(), compile_chemistry=True)
    s.settings.isat_heterogeneous.enabled = True  # 明示すれば従う
    assert s._compile_for("het")
    monkeypatch.setenv("PYCATALYTICFOAM_COMPILE", "0")
    assert not _solver(tmp_path, "c", mechanism=h2o2_mock()).compile_chemistry


@pytest.mark.slow
def test_compiled_chemistry_matches_eager_in_the_solver(tmp_path, monkeypatch):
    """既定（コンパイルあり）の連成計算が eager と丸め誤差の範囲で一致し、どの関数も eager に落ちない。"""
    monkeypatch.delenv("PYCATALYTICFOAM_COMPILE", raising=False)
    a = _solver(tmp_path, "on")
    b = _solver(tmp_path, "off", compile_chemistry=False)
    for _ in range(5):
        a.step()
        b.step()
    r = a._het_reactor_obj()
    assert not r._rhs_fast.failed and not r._jac_fast.failed
    for ya, yb in zip(a.Y, b.Y):
        assert torch.allclose(ya.internal, yb.internal, rtol=1e-9, atol=1e-20)
    assert torch.allclose(a.U.internal, b.U.internal, rtol=1e-9, atol=1e-15)
