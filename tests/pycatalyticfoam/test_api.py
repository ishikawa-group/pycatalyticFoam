"""Python だけで組んだケースと OpenFOAM 形式のケースが同じ計算になることを確かめる（反応なし、模擬機構）。"""

import shutil

import pytest
import torch
import yaml

from pycatalyticfoam import CatalyticFoam
from pyopenfoam.meshgen import block_fv_mesh

from ._cases import CASE, INLET_Y
from .mock_mechanism import h2o2_mock


def _api_solver(tmp_path):
    mesh = block_fv_mesh(CASE / "system" / "blockMeshDict")
    s = CatalyticFoam.create(mesh, h2o2_mock(), inert_species="N2", case_dir=tmp_path / "api", verbose=False)
    s.set_initial_conditions(temperature=573.15, pressure=101325.0, velocity=(0, 0, 0), mass_fractions={"N2": 1.0})
    s.set_inlet(velocity=1.0, temperature=573.15, mass_fractions=INLET_Y)  # 既定のパッチ名、垂直流入の速さ
    s.set_outlet(pressure=101325.0)
    s.set_wall("inertWall")
    s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)
    s.set_physics(heterogeneous_reactions=False)
    s.set_time(end_time=0.5, delta_t=1e-8, max_co=0.05, write_interval=0.01)
    return s


def _of_solver(tmp_path):
    case = tmp_path / "of"
    shutil.copytree(CASE, case)
    s = CatalyticFoam.from_openfoam(case, mechanism=h2o2_mock(), verbose=False)
    s.pm.heterogeneous_reactions = False
    return s


def test_python_api_matches_openfoam_case(tmp_path):
    a, b = _api_solver(tmp_path), _of_solver(tmp_path)
    a.initialize()
    for _ in range(40):
        a.step()
        b.step()
    assert a.time == pytest.approx(b.time, rel=1e-4)
    assert torch.allclose(a.U.internal, b.U.internal, rtol=1e-4, atol=1e-6)
    assert torch.allclose(a.p.internal, b.p.internal, rtol=1e-9, atol=1e-3)
    for ya, yb in zip(a.Y, b.Y):
        assert torch.allclose(ya.internal, yb.internal, atol=1e-7)


def test_case_yaml_and_write_interval(tmp_path):
    cfg = {
        "inert_species": "N2",
        "mesh": {"blockMeshDict": str(CASE / "system" / "blockMeshDict")},
        "initial": {"temperature": 573.15, "pressure": 101325, "velocity": [0, 0, 0], "mass_fractions": {"N2": 1.0}},
        "boundaries": {
            "inlet": {"type": "inlet", "velocity": [1.0, 0, 0], "temperature": 573.15, "mass_fractions": INLET_Y},
            "outlet": {"type": "outlet", "pressure": 101325},
            "inertWall": {"type": "wall"},
            "reactingWall": {"type": "catalytic_wall", "alfa_catalyst": 10.0},
        },
        "physics": {"heterogeneous_reactions": False},
        "time": {"end_time": 2.0e-3, "delta_t": 1.0e-8, "max_co": 0.05, "write_interval": 1.0e-3},
        "solver": {"device": "cpu", "verbose": False},
        "output": {"directory": "out"},
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg))
    s = CatalyticFoam.from_yaml(path, mechanism=h2o2_mock())
    res = s.run()
    # adjustableRunTime：書き出し時刻にちょうど止まり、時間刻みが潰れない
    assert s.time == pytest.approx(2.0e-3, rel=1e-12)
    assert s.time_index < 200
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["0.001", "0.002"]
    # 2 ms は起動時の音響波が往復している最中なので Δp の符号は決まらない（有限であることだけ見る）
    assert torch.isfinite(torch.tensor(res.pressure_drop()))
    ysum = sum(y.internal for y in s.Y)
    assert torch.allclose(ysum, torch.ones_like(ysum), atol=1e-12)


def test_case_yaml_rejects_missing_patch(tmp_path):
    cfg = {"inert_species": "N2", "mesh": {"blockMeshDict": str(CASE / "system" / "blockMeshDict")},
           "boundaries": {"inlet": {"type": "outlet", "pressure": 1e5}}, "solver": {"device": "cpu"}}
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(KeyError, match="no boundary condition"):
        CatalyticFoam.from_yaml(path, mechanism=h2o2_mock())


def test_inlet_speed_is_normal_and_constraint_patches_reject_conditions(tmp_path):
    s = _api_solver(tmp_path)
    pt = s.mesh.patch("inlet")
    assert torch.allclose(s.U.boundary[pt.index].value, torch.tensor([1.0, 0.0, 0.0], dtype=s.mesh.dtype))
    empty = next(p.name for p in s.mesh.patches if p.type == "empty")
    with pytest.raises(ValueError, match="constraint patch"):
        s.set_wall(empty)


def test_run_stops_at_steady_state(tmp_path):
    s = _api_solver(tmp_path)
    s.set_time(end_time=1.0, delta_t=1e-4, adjust_time_step=False, write_interval=1.0)
    s.initialize()
    # 変化の速さは必ず閾値未満 → 窓の分だけ進んで止まる
    s.run(write=False, steady_tol=1e30, steady_window=5e-4)
    assert len(s.history) == 5
    assert {"rate_Y", "rate_U", "rate_theta"} <= set(s.history[-1].monitors)
    assert not s.is_steady(1e-30, 5e-4)
