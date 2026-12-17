"""C++ 版の代わりに使うための入出力：CHEMKIN の直接読み込み・startFrom・gas::MW と gas::cTot・ログの行。"""

import re
import shutil
from copy import deepcopy

import pytest
import torch

from pycatalyticfoam.case import _start_time
from pycatalyticfoam.solver import R_GAS, chemkin_input_for, load_case_mechanism
from pyopenfoam.fields import read_vol_field
from pyopensmoke.constants import R_J_KMOL

from ._cases import CASE, KINETIC, plug_flow


def test_auto_reads_the_chemkin_files_next_to_the_kinetics_folder(capsys):
    """input.dic があれば CHEMKIN を直接読み、前処理器の出力を読んだときと同じ速度になる。"""
    folder = KINETIC / "kinetics"
    assert chemkin_input_for(folder) == KINETIC / "input.dic"
    ck = load_case_mechanism(folder, "auto")
    assert "CHEMKIN" in capsys.readouterr().out
    ref = load_case_mechanism(folder, "opensmoke")
    T = torch.tensor([600.0, 900.0], dtype=torch.float64)
    p = torch.full((2,), 1e5, dtype=torch.float64)
    X = torch.rand(2, ref.gas.n_species, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    X = X / X.sum(1, keepdim=True)
    c = X * (p / (R_J_KMOL * T))[:, None]
    z = torch.rand(2, ref.surface.n_site, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    z = z / z.sum(1, keepdim=True)
    G = ref.surface.site_density[None].expand(2, -1)
    a = ck.surface.production_rates(T, p, c, z, G)
    b = ref.surface.production_rates(T, p, c, z, G)
    assert torch.allclose(a[0], b[0], rtol=1e-13, atol=0.0)
    assert torch.allclose(ck.gas.viscosity(T, X), ref.gas.viscosity(T, X), rtol=1e-10, atol=0.0)


def test_mechanism_source_without_input_dic(tmp_path):
    """input.dic がなければ auto は出力フォルダを読み、chemkin はエラーにする。"""
    folder = tmp_path / "kinetic" / "kinetics"
    shutil.copytree(KINETIC / "kinetics", folder)
    assert chemkin_input_for(folder) is None
    assert load_case_mechanism(folder, "auto", verbose=False).surface is not None
    with pytest.raises(FileNotFoundError):
        load_case_mechanism(folder, "chemkin", verbose=False)
    # 出力フォルダがなくても input.dic と CHEMKIN ファイルがあれば読める（前処理器が要らない）
    only_chemkin = tmp_path / "only" / "kinetic"
    only_chemkin.mkdir(parents=True)
    for name in ("input.dic", "Thermo.tdc", "Kinetics.kin", "Surface.sur", "Transport.tra"):
        shutil.copy(KINETIC / name, only_chemkin / name)
    mech = load_case_mechanism(only_chemkin / "kinetics", "auto", verbose=False)
    assert mech.gas.transport is not None and mech.surface.kinetics.kind == "ubiqep"


def test_start_from_latest_and_first_time(tmp_path):
    for name in ("0", "0.5", "1e-3", "2", "constant", "system"):
        (tmp_path / name).mkdir()
    assert _start_time(tmp_path, {"startFrom": "latestTime", "startTime": 0}) == 2.0
    assert _start_time(tmp_path, {"startFrom": "firstTime"}) == 0.0
    assert _start_time(tmp_path, {"startFrom": "startTime", "startTime": 0.5}) == 0.5
    assert _start_time(tmp_path, {"startTime": 0.25}) == 0.25
    with pytest.raises(ValueError):
        _start_time(tmp_path, {"startFrom": "nextWrite"})


def test_written_mean_molecular_weight_and_total_concentration(tmp_path):
    """C++ 版と同じ名前・単位で gas::MW [kg/kmol] と gas::cTot = p/(RT) [kmol/m³] を書く。"""
    s = plug_flow(tmp_path, "io", energy=True)
    s.run(max_steps=2, write=False)
    tdir = s.write()
    mw = read_vol_field(tdir / "gas::MW", s.mesh)
    ctot = read_vol_field(tdir / "gas::cTot", s.mesh)
    _, mw_mix = s.gas.mole_fractions_from_mass(s._Y_matrix())
    assert torch.allclose(mw.internal.reshape(-1), mw_mix, rtol=1e-15, atol=0.0)
    expected = s.p.internal / (R_GAS * s.T.internal)
    assert torch.allclose(ctot.internal.reshape(-1), expected.reshape(-1), rtol=1e-15, atol=0.0)
    assert "[1 0 0 0 -1 0 0]" in (tdir / "gas::MW").read_text()


def test_log_has_the_lines_the_cpp_watchdog_reads(tmp_path, capsys):
    """C++ 版のログを見張るスクリプトは、'^Time = ' と、Umax を含む最後の行の数値（括弧を除く）を読む。"""
    s = plug_flow(tmp_path, "log")
    s.verbose = True
    s.run(max_steps=1, write=False)
    out = capsys.readouterr().out
    assert re.search(r"^Time = \S+", out, re.MULTILINE)
    line = [ln for ln in out.splitlines() if "Umax" in ln][-1]
    assert re.fullmatch(r" Umin: \(\S+ \S+ \S+\) Umax: \(\S+ \S+ \S+\)", line)
    values = [float(v) for v in line.replace("(", " ").replace(")", " ").split() if not v.endswith(":")]
    u = s.U.internal
    assert values[3] == pytest.approx(float(u[:, 0].max()), rel=1e-5)
    assert re.search(r"^ExecutionTime = \S+ s  ClockTime = \d+ s$", out, re.MULTILINE)


def test_restart_takes_the_index_and_time_step_of_the_written_time(tmp_path):
    """OpenFOAM と同じく、再開では uniform/time の index と（自動調整なら）deltaT を引き継ぐ。"""
    s = plug_flow(tmp_path, "restart")
    s.settings.time.adjust_time_step = True
    s.run(max_steps=3, write=False)
    tdir = s.write()
    dt, index = s.dt, s.time_index
    s.dt, s.time_index = 1e-12, 0
    s.read_fields(tdir)
    assert s.time_index == index == 3
    assert s.dt == pytest.approx(dt, rel=1e-15)
    s.settings.time.adjust_time_step = False  # 固定の刻みなら controlDict の値のまま
    s.dt = 1e-12
    s.read_fields(tdir)
    assert s.dt == 1e-12


def test_auto_does_not_substitute_stale_xml(tmp_path):
    clone = tmp_path / "kinetic"
    shutil.copytree(KINETIC, clone)
    path = clone / "Surface.sur"
    path.write_text(path.read_text().replace("UBIQEP /", "LHDE /", 1))
    with pytest.raises(NotImplementedError, match="LHDE"):
        load_case_mechanism(clone / "kinetics", verbose=False)
    assert load_case_mechanism(clone / "kinetics", "opensmoke", verbose=False).surface is not None


@pytest.mark.parametrize("key,value", [("odeSolver", "unsupported"), ("maximumOrder", "2"), ("spark", "on")])
def test_case_rejects_unsupported_controls(tmp_path, key, value):
    from pycatalyticfoam.case import read_case_settings

    clone = tmp_path / "case"
    shutil.copytree(CASE, clone)
    path = clone / "constant/solverOptions"
    content = re.sub(rf"{key}\s+[^;]+;", f"{key} {value};", path.read_text())
    path.write_text(content)
    with pytest.raises(NotImplementedError):
        read_case_settings(clone)


def test_incomplete_transport_and_variable_density_fail_closed(tmp_path):
    s = plug_flow(tmp_path, "validation")
    s.set_physics(diffusivity_model="lewis-numbers", lewis_numbers={"N2": 1.})
    with pytest.raises(ValueError, match="Lewis numbers"):
        s.initialize()
    s.set_physics(diffusivity_model="multi-component")
    s.mech = deepcopy(s.mech)
    s.mech.surface.kinetics.site_change[0, 0] = 1.
    with pytest.raises(NotImplementedError, match="variable site density"):
        s.initialize()
