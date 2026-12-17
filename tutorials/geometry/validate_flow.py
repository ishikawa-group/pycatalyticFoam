"""Transient isothermal Poiseuille verification on CPU, from a uniform initial velocity."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from pycatalyticfoam import Reactor

# Use the repository's constant-transport gas so the analytical viscosity is exactly known.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "pycatalyticfoam"))
from mock_mechanism import MockGas, MockMechanism


def measure(solver, length):
    m = solver.mesh
    x = m.C[:, 0].numpy()
    # Structured sweeps have one cross section per x layer.
    _, ids = np.unique((x / length).round(10), return_inverse=True)
    v = m.V.numpy()
    volumes = np.bincount(ids, weights=v)

    def avg(values):
        return np.bincount(ids, weights=v * values) / volumes

    xs, p = avg(x), avg(solver.p.internal.numpy())
    developed = (xs > length * 0.50) & (xs < length * 0.85)
    return -np.polyfit(xs[developed], p[developed], 1)[0], avg(solver.U.internal[:, 0].numpy())[
        developed
    ].mean()


def run(shape, nx, nr, end):
    d, length, speed, mu = 0.002, 0.016, 0.02, 2e-5
    if shape == "channel":
        r = Reactor.channel(length=length, height=d, cells=(nx, 2 * nr))
        factor = 12
    else:
        r = Reactor.tube(
            dimension=2 if shape == "wedge" else 3,
            length=length,
            diameter=d,
            cells=(nx, nr),
            half=shape == "half",
        )
        factor = 32
    mech = MockMechanism(MockGas(["N2"], [28.014], mu=mu))
    s = r.create_solver(mech, inert_species="N2", verbose=False, batched_species=False)
    s.set_physics(heterogeneous_reactions=False)
    s.set_initial_conditions(velocity=(speed, 0, 0))
    s.set_inlet(velocity=speed, temperature=300.0, mass_fractions={"N2": 1})
    s.set_outlet()
    # The default velocity and pressure gradients are linear, with corrected Laplacians.
    s.set_time(end_time=end, delta_t=2e-6, max_co=1.0, max_delta_t=0.004, write_interval=end / 2)
    s.initialize()
    previous = None
    while s.time < end * (1 - 1e-10):
        s.step()
        if previous is None and s.time >= end / 2 - 1e-10:
            previous = measure(s, length)[0]
    slope, u = measure(s, length)
    exact = factor * mu * speed / d**2
    print(
        f"{shape:8s} cells={s.mesh.n_cells} steps={s.time_index} t={s.time:.5g} U={u:.8f} "
        f"slope={slope:.7f} Pa/m theory={exact:.5f} error={100 * (slope / exact - 1):+.3f}% "
        f"half-to-end={100 * (slope / previous - 1):+.3f}%",
        flush=True,
    )
    # Volume-weighted radial means, at the same developed stations used for pressure.
    region = (s.mesh.C[:, 0] > 0.50 * length) & (s.mesh.C[:, 0] < 0.85 * length)
    if shape != "channel":
        radii = s.mesh.C[region, 1:].norm(dim=1).numpy() / (d / 2)
        bins = np.minimum((radii * nr).astype(int), nr - 1)
        weights = s.mesh.V[region].numpy()
        volume = np.bincount(bins, weights=weights, minlength=nr)
        ur = s.U.internal[region, 0].numpy() / speed
        valid = volume > 0
        rm = np.bincount(bins, weights=weights * radii, minlength=nr)[valid] / volume[valid]
        um = np.bincount(bins, weights=weights * ur, minlength=nr)[valid] / volume[valid]
        rms = np.sqrt(np.average((ur - 2 * (1 - radii**2)) ** 2, weights=weights))
        trans = s.U.internal[region, 1:].norm(dim=1).max().item()
        print(f"  axial profile RMS / Umean={rms:.5f}; peak transverse speed={trans:.4g} m/s", flush=True)
        return rm, um


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--shape",
        nargs="+",
        default=["channel", "wedge", "pipe", "half"],
        choices=["channel", "wedge", "pipe", "half"],
    )
    p.add_argument("--nx", type=int, default=24)
    p.add_argument("--nr", type=int, default=6)
    p.add_argument("--end", type=float, default=0.24)
    args = p.parse_args()
    torch.set_num_threads(1)
    profiles = {shape: run(shape, args.nx, args.nr, args.end) for shape in args.shape}
    if "wedge" in profiles and "pipe" in profiles:
        rw, uw = profiles["wedge"]
        rp, up = profiles["pipe"]
        common = np.linspace(max(rp.min(), rw.min()), min(rp.max(), rw.max()), 50)
        diff = np.interp(common, rp, up) - np.interp(common, rw, uw)
        print(f"pipe/wedge radial profile RMS / Umean = {np.sqrt(np.mean(diff**2)):.5f}")
