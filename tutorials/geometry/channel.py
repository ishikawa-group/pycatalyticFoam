"""Generate, solve and plot a partially coated channel. Run from any working directory."""

import argparse
from pathlib import Path

from pycatalyticfoam import Reactor

KINETICS = Path(__file__).resolve().parents[1] / "case/kinetic/kinetics"


def main(directory):
    reactor = Reactor.channel(length=0.008, height=0.001, width=0.0005, cells=(24, 6))
    reactor.set_catalyst_region(KINETICS, x_range=(0.002, 0.008), z_range=(0.001, 0.001))
    reactor.write(directory)
    reactor.view_catalysts(save=directory / "coating.png", show=False)
    solver = reactor.create_solver(
        inert_species="N2", case_dir=directory, compile_chemistry=False, verbose=False
    )
    feed = {"H2": 0.003, "O2": 0.012, "N2": 0.985}
    solver.set_initial_conditions(temperature=573.15, mass_fractions=feed)
    solver.set_inlet(velocity=0.1, temperature=573.15, mass_fractions=feed)
    solver.set_outlet()
    solver.set_time(end_time=1e-4, delta_t=1e-6, write_interval=5e-5)
    result = solver.run()
    result.plot("H2", fraction="mole", save=directory / "hydrogen.png", show=False)
    result.plot_profile(["temperature", "H2"], save=directory / "profile.png", show=False)
    result.plot_history(["p"], save=directory / "residuals.png", show=False)
    print(f"t = {result.time:g} s, pressure drop = {result.pressure_drop():.6g} Pa")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/geometry_channel"))
    main(parser.parse_args().output)
