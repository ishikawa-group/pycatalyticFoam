"""CUDA での化学種輸送の行列積と Triton の既定動作。"""

import pytest
import torch

from pyopenfoam.meshgen import block_fv_mesh

from ._cases import CASE, plug_flow


@pytest.fixture
def fixed_cuda_reductions(monkeypatch):
    """2 回の流れ・化学の計算で面の加算順を揃え、行列積の違いだけを比較する。"""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.gpu
def test_species_use_triton_by_default_on_cuda(tmp_path, fixed_cuda_reductions):
    """CUDA では化学種をまとめて解く行列積が既定で Triton になり（定常と非定常で同じ経路）、非定常の数ステップで
    batchedMatvec torch と線形ソルバーの許容誤差（Yi 1e-9）の範囲で一致する。"""
    if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA CUDA SM80+")
    pytest.importorskip("triton")
    Y = {}
    for mode in ("torch", "default"):
        mesh = block_fv_mesh(CASE / "system" / "blockMeshDict", device="cuda", dtype=torch.float64)
        s = plug_flow(tmp_path, f"species_{mode}", mesh=mesh)
        if mode == "torch":
            for key in ("Yi", "YiFinal"):
                s.settings.fv_solution["solvers"][key]["batchedMatvec"] = "torch"
        for _ in range(5):
            s.step()
        Y[mode] = s._Y_matrix()
        ell = s._species_addressing.__dict__.get("_ell_indices")  # Triton を使ったときだけ作られる
        assert (ell is not None) == (mode == "default")
    torch.testing.assert_close(Y["default"], Y["torch"], rtol=1e-6, atol=1e-8)
