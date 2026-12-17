"""コマンドライン：``pycatalyticfoam run <case>`` / ``pycatalyticfoam info <case>``。"""

from __future__ import annotations

import argparse
import sys

import torch


def _dtype(s: str) -> torch.dtype:
    return {"float64": torch.float64, "float32": torch.float32}[s]


def main(argv: list[str] | None = None) -> int:
    codes = ("Exit codes: 0 success (including recovered steady linear solves), "
             "1 execution error, 2 invalid arguments, 3 not converged or failed result checks "
             "(output options still apply).")
    ap = argparse.ArgumentParser(prog="pycatalyticfoam", description="PyTorch port of catalyticFoam",
                                 epilog=codes)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", epilog=codes, help="run a case: an OpenFOAM-layout catalyticFoam directory or a case.yaml")
    r.add_argument("case")
    r.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    r.add_argument("--dtype", default=None, choices=["float64", "float32"], help="default float64")
    r.add_argument("--end-time", type=float, default=None, help="override controlDict endTime [s]")
    r.add_argument("--max-steps", type=int, default=None, help="cap transient steps (or --steady flow steps)")
    r.add_argument("--steady-tol", type=float, help="require steady rates [1/s] in a transient run")
    r.add_argument("--steady-window", type=float, help="window [s] for --steady-tol (default: 200 steps)")
    r.add_argument("--simple-iterations", type=int, default=5000, help="SIMPLE iteration limit per flow stage")
    r.add_argument("--max-iterations", type=int, default=500, help="iteration limit per steady chemistry stage")
    r.add_argument("--coupling-cycles", type=int, default=3, help="steady re-coupling limit (0 disables)")
    r.add_argument("--pressure-corrector", default=None, choices=["of14", "of9"],
                   help="of14: OpenFOAM 14 correctPressure (default); of9: upstream pEqn_9x.H")
    r.add_argument("--start-time", default=None, help="time directory to start from (default: controlDict startTime)")
    r.add_argument("--no-write", action="store_true")
    r.add_argument("--vtk", default=None, help="also write VTK files of the final state into this directory")
    r.add_argument("--log-every", type=int, default=1)
    r.add_argument("--isat-mapping", default=None, choices=["consistent", "upstream"],
                   help="ISAT mapping gradient: consistent (default) or upstream (reproduces catalyticFoam, for comparison)")
    r.add_argument("--compile-chemistry", default="auto", choices=["auto", "on", "off"],
                   help="torch.compile the chemistry (auto: on unless PYCATALYTICFOAM_COMPILE=0; off for phases using ISAT)")
    r.add_argument("--mechanism", default="auto", choices=["auto", "chemkin", "opensmoke"],
                   help="auto: read the CHEMKIN files of the input.dic next to the kinetics folder if there is one, "
                        "else the preprocessed folder; chemkin / opensmoke: only that source")
    r.add_argument("--steady", action="store_true",
                   help="solve for the steady state (run_steady) instead of marching to endTime")
    r.add_argument("--flow-solver", default=None, choices=["transient", "simple"],
                   help="with --steady: how the flow stage is solved (transient pseudo-time or SIMPLE)")
    r.add_argument("--chemistry", default=None, choices=["auto", "direct", "isat"],
                   help="heterogeneous chemistry: batched direct integration or ISAT (auto: follow isatOptions)")

    i = sub.add_parser("info", help="print mesh, mechanism and settings of a case")
    i.add_argument("case")
    i.add_argument("--mechanism", default="auto", choices=["auto", "chemkin", "opensmoke"])

    c = sub.add_parser("chemkin", help="read CHEMKIN files (a preprocessor input.dic) and check them; "
                                       "the catalyticFoam_CHEMKINPreProcessor step is not needed")
    c.add_argument("input_dic")
    c.add_argument("--yaml", default=None, help="also write the mechanism as Cantera-compatible YAML")

    b = sub.add_parser("blockmesh", help="generate constant/polyMesh from system/blockMeshDict (OpenFOAM-compatible ordering)")
    b.add_argument("case")

    cmp_ = sub.add_parser("compare", help="compare two OpenFOAM-format results (same mesh) at given times")
    cmp_.add_argument("reference")
    cmp_.add_argument("test")
    cmp_.add_argument("--times", nargs="+", required=True)
    cmp_.add_argument("--fields", nargs="*", default=None)
    cmp_.add_argument("--catalytic-patches", nargs="*", default=None)
    cmp_.add_argument("--min-ref", type=float, default=0.0, help="skip fields whose reference magnitude is below this")
    cmp_.add_argument("--top", type=int, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "compare":
        from .compare import compare_cases, format_report

        for t in args.times:
            rep = compare_cases(args.reference, args.test, t, fields=args.fields,
                                catalytic_patches=args.catalytic_patches)
            print(format_report(rep, top=args.top, min_ref=args.min_ref))
        return 0
    if args.cmd == "blockmesh":
        from pathlib import Path

        from pyopenfoam.meshgen import block_mesh, write_polymesh

        pts, faces, own, nei, bnd = block_mesh(Path(args.case) / "system" / "blockMeshDict")
        d = write_polymesh(args.case, pts, faces, own, nei, bnd)
        print(f"wrote {d}: points={len(pts)} faces={len(faces)} cells={int(own.max()) + 1}")
        return 0

    from .solver import CatalyticFoam

    if args.cmd == "info":
        from pyopenfoam.mesh import read_polymesh
        from pyopensmoke import Mechanism

        from .case import read_case_settings
        from .solver import load_case_mechanism

        s = read_case_settings(args.case)
        print(read_polymesh(args.case).summary())
        mech = load_case_mechanism(s.kinetics_folder, args.mechanism)
        print(mech.summary())
        print(s.physical)
        return 0

    if args.cmd == "chemkin":
        from pyopensmoke import Mechanism

        mech = Mechanism.from_input_dic(args.input_dic)
        print(mech.summary())
        if args.yaml:
            mech.to_yaml(args.yaml)
            print(f"wrote {args.yaml}")
        return 0

    compile_chem = {"auto": None, "on": True, "off": False}[args.compile_chemistry]
    if args.case.endswith((".yaml", ".yml")):
        solver = CatalyticFoam.from_yaml(
            args.case, device=args.device, dtype=args.dtype,
            pressure_corrector=args.pressure_corrector, chemistry_backend=args.chemistry,
            isat_mapping=args.isat_mapping, compile_chemistry=compile_chem,
        )
    else:
        opts = {k: v for k, v in (("pressure_corrector", args.pressure_corrector),
                                  ("chemistry_backend", args.chemistry),
                                  ("isat_mapping", args.isat_mapping)) if v is not None}
        solver = CatalyticFoam.from_openfoam(
            args.case,
            device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
            dtype=_dtype(args.dtype or "float64"),
            start_time=args.start_time,
            compile_chemistry=compile_chem,
            mechanism_source=args.mechanism,
            **opts,
        )
    if args.steady or solver.mode == "steady":
        if args.steady_tol is not None or args.steady_window is not None:
            ap.error("--steady-tol and --steady-window are for transient runs")
        result = solver.run_steady(end_time=args.end_time, write=not args.no_write, log_every=args.log_every,
                                   max_steps=args.max_steps, flow_solver=args.flow_solver,
                                   simple_iterations=args.simple_iterations, max_iterations=args.max_iterations,
                                   coupling_cycles=args.coupling_cycles)
    else:
        start = solver.time
        result = solver.run(end_time=args.end_time, write=not args.no_write, max_steps=args.max_steps,
                            log_every=args.log_every, steady_tol=args.steady_tol, steady_window=args.steady_window)
        if not result.converged and not args.no_write and solver.time != start and not solver.write_now:
            solver.write()
    vtk = args.vtk or getattr(solver, "output_vtk", None)
    if vtk:
        result.write_vtk(vtk)
    status = 0 if result.converged else 3
    print(f"{result} (exit code {status})")
    print("End")  # C++ 版と同じ最後の行
    return status


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
