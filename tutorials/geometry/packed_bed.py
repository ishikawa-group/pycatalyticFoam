"""Generate and view a seeded bed. Optional second mechanism for a per-particle mixture."""

import argparse
from pathlib import Path

from pycatalyticfoam import Reactor

KINETICS = Path(__file__).resolve().parents[1] / "case/kinetic/kinetics"


def main(args):
    r = Reactor.packed_bed(
        length=0.012, diameter=0.004, particle_diameter=0.001, n_particles=12, seed=42, mesh_size=0.00045
    )
    if args.second_mechanism:
        r.mix_catalysts(
            fractions={"Rh": 0.75, "second": 0.25},
            mechanisms={"Rh": KINETICS, "second": args.second_mechanism},
            basis="particle_count",
            seed=10,
        )
    else:
        r.set_particle_catalysts(dict.fromkeys(range(len(r.particle_positions)), KINETICS))
    print(f"Fluid fraction after contact shrinkage = {r.porosity:.5f}", r.mesh_quality())
    r.write(args.output)
    r.view_catalysts(save=args.output / "bed.png", show=False)
    if args.solve:
        s = r.create_solver(inert_species="N2", case_dir=args.output, verbose=False)
        s.set_physics(heterogeneous_reactions=False)
        s.set_inlet(velocity=0.01, temperature=300.0, mass_fractions={"N2": 1})
        s.set_outlet()
        s.set_time(end_time=1e-6, delta_t=1e-6)
        result = s.run()
        result.plot_slice("pressure", normal="x", save=args.output / "pressure.png", show=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/geometry_bed"))
    parser.add_argument("--second-mechanism", type=Path)
    parser.add_argument("--solve", action="store_true")
    main(parser.parse_args())
