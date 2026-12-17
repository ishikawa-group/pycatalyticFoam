"""catalyticFoam の BatchReactor* と OpenSMOKE++ の Gear 法で反応器の参照解を作る。

ref_reactor.cpp のビルド（make_reference.py と同じライブラリ＋ solver/ode のヘッダ）：

    SRC=<catalyticFoam>/libraries/openSMOKEpp4catalyticFoam/source
    ODE=<catalyticFoam>/solver/ode
    clang++ -std=c++14 -O2 -w -I$SRC -I$ODE -I/opt/homebrew/include -I/opt/homebrew/include/eigen3 ref_reactor.cpp \
        -L/opt/homebrew/lib -lboost_filesystem -lboost_program_options -lboost_regex -lboost_date_time -o ref_reactor
    python make_reactor_reference.py ./ref_reactor

出力：tests/pyopensmoke/data/reactor_reference.json（各ケースの入力と各時刻の解）。
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "data" / "reactor_reference.json"
R = 8314.4621

# tutorials/case の触媒壁セル（x 方向 20 cm / 75 セル、厚さ 0.01 cm、z 方向 5 cm / 20 セル）
DX, DY, DZ = 0.20 / 75, 1.0e-4, 0.05 / 20
VOLUME, AREA = DX * DY * DZ, DX * DY

CASE_Y = {"H2": 0.002985, "O2": 0.011845, "N2": 0.98517}  # tutorials/case/0 の入口組成
SPHERE_Y = {"CO": 0.02, "H2O": 0.02, "N2": 0.96}  # tutorials/sphere/0
CH4_AIR_Y = {"CH4": 0.055, "O2": 0.22, "N2": 0.725}  # GRI3.0 + Pt：気相の三体・fall-off も反応器の中で使う
GRI_PT = "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics"

CASES = [
    # name, folder, kind, constP, energy, homogeneous, reactionHeat, alfa, rtol, atol, T, P, Y, times
    ("case_upstream", "tutorials/case/kinetic/kinetics", "het", 1, 0, 0, 1, 10.0, 1e-7, 1e-12, 573.15, 101325.0,
     CASE_Y, [1e-6, 1e-5, 1e-4]),
    ("case_tight", "tutorials/case/kinetic/kinetics", "het", 1, 0, 0, 1, 10.0, 1e-10, 1e-16, 573.15, 101325.0,
     CASE_Y, [1e-6, 1e-5, 1e-4]),
    ("case_constV_energy", "tutorials/case/kinetic/kinetics", "het", 0, 1, 0, 1, 10.0, 1e-10, 1e-16, 573.15,
     101325.0, CASE_Y, [1e-5, 1e-4, 1e-3]),
    ("homohet_energy", "tutorials/case_homohet/kinetic/kinetics", "het", 1, 1, 1, 1, 10.0, 1e-10, 1e-16, 900.0,
     101325.0, CASE_Y, [1e-5, 1e-4, 1e-3]),
    ("sphere_wgs", "tutorials/sphere/WGS_UBI/kinetics", "het", 1, 0, 0, 1, 5.0, 1e-10, 1e-16, 850.0, 101325.0,
     SPHERE_Y, [1e-6, 1e-5, 1e-4]),
    ("gri30_pt_energy", GRI_PT, "het", 1, 1, 1, 1, 5.0, 1e-10, 1e-16, 1200.0, 101325.0, CH4_AIR_Y,
     [1e-6, 1e-5, 1e-4]),
    ("gri30_gas_ignition", GRI_PT, "hom", 1, 1, 1, 0, 0.0, 1e-10, 1e-16, 1500.0, 101325.0, CH4_AIR_Y,
     [1e-5, 1e-4, 3e-4]),
    ("gas_constP", "tutorials/case_homohet/kinetic/kinetics", "hom", 1, 1, 1, 0, 0.0, 1e-10, 1e-16, 1000.0,
     101325.0, CASE_Y, [1e-5, 1e-4, 1e-3]),
    ("gas_constV", "tutorials/case_homohet/kinetic/kinetics", "hom", 0, 1, 1, 0, 0.0, 1e-10, 1e-16, 1000.0,
     101325.0, CASE_Y, [1e-5, 1e-4, 1e-3]),
]


def main(driver: str) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from pyopensmoke import Mechanism

    results = {}
    for name, folder, kind, cp, energy, homog, heat, alfa, rtol, atol, T, P, Ydict, times in CASES:
        mech = Mechanism.from_opensmoke(ROOT / folder)
        gas = mech.gas
        Y = [Ydict.get(n, 0.0) for n in gas.species_names]
        mw_mix = 1.0 / sum(y / float(m) for y, m in zip(Y, gas.mw))
        rho = P * mw_mix / (R * T)
        mass = rho * VOLUME
        record = {"folder": folder, "kind": kind, "constant_pressure": bool(cp), "energy": bool(energy),
                  "homogeneous_reactions": bool(homog), "reaction_heat": bool(heat), "alfa": alfa, "rtol": rtol,
                  "atol": atol, "T": T, "P": P, "rho": rho, "mass": mass, "volume": VOLUME, "area": AREA,
                  "Y": Y, "times": times}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            if kind == "het":
                z = [0.0] * mech.surface.n_site
                z[0] = 1.0  # createCatalyticFields.H：最初のサイト種（空きサイト）を 1
                record["z"] = z
                args = [driver, str(out), str(ROOT / folder), "het", str(cp), str(energy), str(homog), str(heat),
                        repr(alfa), repr(rtol), repr(atol), repr(T), repr(P), repr(mass), repr(VOLUME), repr(AREA)]
                args += [str(len(times))] + [repr(t) for t in times] + [repr(v) for v in Y] + [repr(v) for v in z]
            else:
                args = [driver, str(out), str(ROOT / folder), "hom", str(cp), str(energy), repr(rtol), repr(atol),
                        repr(T), repr(P), repr(rho), str(len(times))] + [repr(t) for t in times] + [repr(v) for v in Y]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
            record["y"] = json.loads(out.read_text())["y"]
        results[name] = record
        print(name, "ok")
    OUT.write_text(json.dumps(results, indent=1))
    print("written", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
