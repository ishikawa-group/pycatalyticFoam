"""触媒パッチごとに別の反応機構を使う（複数触媒）。"""

import re
from pathlib import Path

import pytest
import torch
import yaml

from pycatalyticfoam import CatalyticFoam
from pycatalyticfoam.catalysts import compose_mechanism
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

from ._cases import CASE, INLET_Y, KINETICS

_MAIN = {}


def main_mechanism():
    if "m" not in _MAIN:
        _MAIN["m"] = Mechanism.from_opensmoke(KINETICS)
    return _MAIN["m"]


def renamed_sites_yaml(tmp_path) -> Path:
    """同じ化学で表面種の名前だけ X(s) → X(p) に変えた機構（別の触媒の代わり）。"""
    mech = main_mechanism()
    mech.to_yaml(tmp_path / "main.yaml")
    text = (tmp_path / "main.yaml").read_text()
    for n in sorted(mech.surface.site_species_names, key=len, reverse=True):
        text = re.sub(r"(?<![\w(])" + re.escape(n) + r"(?![\w)])", n.replace("(s)", "(p)"), text)
    path = tmp_path / "renamed.yaml"
    path.write_text(text)
    return path


def solver(tmp_path, name, catalytic):
    """入口と同じ組成で満たした流路（最初のステップから表面反応が進む）。catalytic(s) で壁を与える。"""
    mesh = block_fv_mesh(CASE / "system" / "blockMeshDict")
    s = CatalyticFoam.create(mesh, main_mechanism(), inert_species="N2", case_dir=tmp_path / name, verbose=False)
    s.set_initial_conditions(temperature=573.15, pressure=101325.0, velocity=(0, 0, 0), mass_fractions=INLET_Y)
    s.set_inlet(velocity=1.0, temperature=573.15, mass_fractions=INLET_Y)
    s.set_outlet(pressure=101325.0)
    catalytic(s)
    s.set_time(end_time=1.0, delta_t=1e-5, adjust_time_step=False, max_co=0.1, write_interval=1.0)
    s.initialize()
    for _ in range(4):
        s.step(couple_surface_mass=False)
    return s


def test_composed_copy_and_renamed_sites_reproduce_the_main_mechanism(tmp_path):
    ref = solver(tmp_path, "ref", lambda s: (s.set_wall("inertWall"),
                                              s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)))
    copy = solver(tmp_path, "copy", lambda s: (s.set_wall("inertWall"), s.set_catalytic_wall(
        "reactingWall", alfa_catalyst=10.0, mechanism=Mechanism.from_opensmoke(KINETICS))))
    renamed = solver(tmp_path, "renamed", lambda s: (s.set_wall("inertWall"), s.set_catalytic_wall(
        "reactingWall", alfa_catalyst=10.0, mechanism=renamed_sites_yaml(tmp_path))))
    h2 = ref.species.index("H2")
    assert float((ref.Y[h2].internal - ref.Y[h2].old.internal).abs().max()) > 0  # 反応が進んでいる
    # YAML を通した機構は速度定数が丸め誤差だけ違い、刻み幅制御がそれを ODE の許容誤差程度まで広げる
    # （主要種で相対 1e-11、ODE の atol を下回る痕跡種はそれ以上）。対応付けの誤りなら O(1) でずれる
    for other in (copy, renamed):
        for ya, yb in zip(ref.Y, other.Y):
            assert torch.allclose(ya.internal, yb.internal, rtol=1e-8, atol=1e-14)
    r_ref, r_ren = ref.result(), renamed.result()
    for n in ("Rh(s)", "H(s)", "O(s)", "OH(s)"):
        assert torch.allclose(r_ref.coverage(n, "reactingWall"), r_ren.coverage(n.replace("(s)", "(p)"), "reactingWall"),
                              rtol=1e-8, atol=1e-10)
    assert "Rh(p)" in renamed.site_species and "Rh(s)" in renamed.site_species  # 被覆率の場は全触媒の和集合


def test_zero_loading_catalyst_behaves_like_an_inert_wall(tmp_path):
    inert = solver(tmp_path, "inert", lambda s: (s.set_wall("inertWall"),
                                                  s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)))
    zero = solver(tmp_path, "zero", lambda s: (
        s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0),
        s.set_catalytic_wall("inertWall", alfa_catalyst=0.0, mechanism=renamed_sites_yaml(tmp_path))))
    assert len(zero.catalyst_groups()) == 2
    for ya, yb in zip(inert.Y, zero.Y):
        assert torch.allclose(ya.internal, yb.internal, rtol=1e-8, atol=1e-14)


def test_catalyst_gas_species_must_be_in_the_main_mechanism(tmp_path):
    mech = main_mechanism()
    mech.to_yaml(tmp_path / "m.yaml")
    doc = yaml.safe_load((tmp_path / "m.yaml").read_text())
    n2 = next(sp for sp in doc["species"] if sp["name"] == "N2")
    doc["species"].append({**n2, "name": "N2X"})
    doc.pop("opensmoke-transport", None)  # 輸送物性は 2 種ごとの当てはめなので、足した種の分は無い（この確認には不要）
    next(ph for ph in doc["phases"] if ph["thermo"] == "ideal-gas")["species"].append("N2X")
    (tmp_path / "extra.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match="N2X"):
        compose_mechanism(mech, Mechanism.from_yaml(tmp_path / "extra.yaml"))
