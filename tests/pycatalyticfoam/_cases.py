"""反応機構の位置、入口組成と一様な栓流を使う試験ケース。"""

from pathlib import Path

from pycatalyticfoam import CatalyticFoam
from pyopenfoam.foamfile import parse_foam_text
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "tutorials" / "case"
HOMOHET = ROOT / "tutorials" / "case_homohet"  # 気相反応 H2 + 1/2 O2 → H2O（総括反応）付き
KINETIC = CASE / "kinetic"
KINETICS = KINETIC / "kinetics"
INLET_Y = {"H2": 0.002985, "O2": 0.011845, "N2": 0.98517}
_MECH = {}

# 16 セルで従来の SIMPLE の停止理由を検査する条件。上限は元の p と U の許容値を保つ。
LEGACY_SIMPLE = {
    "flow_solver": "simple", "simple_tol": 1e-5, "simple_linear_tol": 1e-6, "limiter_strategy": "freeze",
}


def plug_flow(tmp_path, name, upwind: bool = False, homogeneous: bool = False, energy: bool = False, mesh=None):
    """一様な栓流（壁の滑りなしは流束に効かないので、まっすぐな流路では発散 0）で満たした流路。"""
    src = HOMOHET if homogeneous else CASE
    if src not in _MECH:
        _MECH[src] = Mechanism.from_opensmoke(src / "kinetic" / "kinetics")
    if mesh is None:
        mesh = block_fv_mesh(CASE / "system" / "blockMeshDict")
    s = CatalyticFoam.create(mesh, _MECH[src], inert_species="N2", case_dir=tmp_path / name, verbose=False)
    s.set_physics(homogeneous_reactions=homogeneous, energy_equation=energy)
    s.set_initial_conditions(temperature=573.15, pressure=101325.0, velocity=(0.5, 0, 0), mass_fractions=INLET_Y)
    s.set_inlet(velocity=(0.5, 0, 0), temperature=573.15, mass_fractions=INLET_Y)
    s.set_outlet(pressure=101325.0)
    s.set_wall("inertWall")
    s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)
    s.set_time(end_time=1.0, delta_t=1e-4, adjust_time_step=False, write_interval=1.0)
    if upwind:  # 制限関数の切り替え（定常で 1e-3 程度の揺れ）を除いて、疑似時間刻みへの依存だけを見る
        div = s.settings.fv_schemes["divSchemes"]
        for key in ("div(phi,Yi_h)", "div(Jc,Yi)", "div(phi,T)"):
            div[key] = parse_foam_text("x Gauss upwind;")["x"]
    s.initialize()
    return s
