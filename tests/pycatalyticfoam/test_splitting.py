"""化学を先に解く分割法で、化学の結果を輸送の前の時刻の値にする（consistent_splitting）。"""

import torch

from pycatalyticfoam import CatalyticFoam
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

from ._cases import CASE, INLET_Y

T_END = 4e-5


def run(tmp_path, algo: str, dt: float, consistent: bool = False, mech=None) -> torch.Tensor:
    mesh = block_fv_mesh(CASE / "system" / "blockMeshDict")
    s = CatalyticFoam.create(mesh, mech, inert_species="N2", case_dir=tmp_path / f"{algo}_{dt:g}_{consistent}", verbose=False)
    s.set_initial_conditions(temperature=573.15, pressure=101325.0, velocity=(0, 0, 0), mass_fractions=INLET_Y)
    s.set_inlet(velocity=1.0, temperature=573.15, mass_fractions=INLET_Y)
    s.set_outlet(pressure=101325.0)
    s.set_wall("inertWall")
    s.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)
    s.set_physics(strang_algorithm=algo, consistent_splitting=consistent)
    s.set_time(end_time=T_END, delta_t=dt, adjust_time_step=False, max_co=1.0, write_interval=1.0)
    s.initialize()
    for _ in range(round(T_END / dt)):
        s.step(couple_surface_mass=False)
    return s.Y[s.species.index("H2")].internal[s.topology.cells].clone()


def test_consistent_splitting_converges_to_the_fine_step_solution(tmp_path):
    mech = Mechanism.from_opensmoke(CASE / "kinetic" / "kinetics")
    ref = run(tmp_path, "TransportReactionMomentum", T_END / 32, mech=mech)
    dY_ref = (ref - INLET_Y["H2"]).abs().max()  # 触媒で H2 が減った量の目安
    err = {}
    for algo in ["ReactionTransport", "ReactionTransportReaction", "ReactionTransportHybrid"]:
        for consistent in (False, True):
            y = run(tmp_path, algo, T_END / 4, consistent, mech)
            err[algo, consistent] = float((y - ref).abs().max() / dY_ref)
    # 上流どおり（False）では輸送前の化学による気相の変化が捨てられる：ReactionTransport では気相が反応しない
    assert err["ReactionTransport", False] > 0.5, err
    assert err["ReactionTransport", True] < 0.2 * err["ReactionTransport", False], err
    assert err["ReactionTransportReaction", True] < 0.2 * err["ReactionTransportReaction", False], err
    assert err["ReactionTransportHybrid", False] > 0.5, err
    assert err["ReactionTransportHybrid", True] < 0.2 * err["ReactionTransportHybrid", False], err
