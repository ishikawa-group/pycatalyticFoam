"""上流 OpenSMOKE++（C++）で参照値を作り tests/pyopensmoke/data/opensmoke_reference.json に保存する。

再生成の手順（Boost と Eigen が必要。macOS なら brew install boost eigen）：

    SRC=<catalyticFoam>/libraries/openSMOKEpp4catalyticFoam/source
    clang++ -std=c++14 -O1 -w -I$SRC -I/opt/homebrew/include -I/opt/homebrew/include/eigen3 ref_driver.cpp \
        -L/opt/homebrew/lib -lboost_filesystem -lboost_program_options -lboost_regex -lboost_date_time -o ref_driver
    python make_reference.py ./ref_driver

テスト実行時には C++ は不要（保存済みの JSON と比べる）。
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "data" / "opensmoke_reference.json"

CASES = [
    # (名前, 機構フォルダ, T [K], P [Pa], 乱数シード, 気相の 0 を残すか)
    ("case_573K", "tutorials/case/kinetic/kinetics", 573.15, 101325.0, 1, False),
    ("case_900K_2bar", "tutorials/case/kinetic/kinetics", 900.0, 2.0e5, 2, False),
    ("case_sparse", "tutorials/case/kinetic/kinetics", 650.0, 101325.0, 3, True),
    ("homohet_1200K", "tutorials/case_homohet/kinetic/kinetics", 1200.0, 101325.0, 4, False),
    ("homohet_573K", "tutorials/case_homohet/kinetic/kinetics", 573.15, 101325.0, 5, True),
    ("isat_700K", "tutorials/case_isat/kinetic/kinetics", 700.0, 101325.0, 8, False),
    ("sphere_850K", "tutorials/sphere/WGS_UBI/kinetics", 850.0, 101325.0, 6, False),
    ("sphere_1100K", "tutorials/sphere/WGS_UBI/kinetics", 1100.0, 1.5e5, 7, True),
    # make_test_mechanisms.py で作った機構（falloff・三体・可逆・FORD、通常形式の表面反応）
    ("features_1000K", "tests/pyopensmoke/data/mechanisms/features/kinetics", 1000.0, 101325.0, 11, False),
    ("features_1500K_5bar", "tests/pyopensmoke/data/mechanisms/features/kinetics", 1500.0, 5.0e5, 12, False),
    ("features_700K_sparse", "tests/pyopensmoke/data/mechanisms/features/kinetics", 700.0, 2.0e4, 13, True),
    ("features_2500K_low_p", "tests/pyopensmoke/data/mechanisms/features/kinetics", 2500.0, 1.0e3, 14, False),
    ("gri30_pt_1200K", "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics", 1200.0, 101325.0, 15, False),
    ("gri30_pt_800K_sparse", "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics", 800.0, 3.0e5, 16, True),
    ("gri30_pt_1800K", "tests/pyopensmoke/data/mechanisms/gri30_pt/kinetics", 1800.0, 1.0e4, 17, False),
]


def n_species(folder: Path) -> tuple:
    import re
    text = (folder / "kinetics.xml").read_text()
    ng = int(re.search(r"<NumberOfSpecies>\s*(\d+)", text).group(1))
    ns = 0
    sf = folder / "kinetics.surface.xml"
    if sf.exists():
        ns = int(re.search(r"<NumberOfSiteSpecies>\s*(\d+)", sf.read_text()).group(1))
    return ng, ns


def main(driver: str) -> None:
    results = {}
    for name, rel, T, P, seed, sparse in CASES:
        folder = ROOT / rel
        ng, ns = n_species(folder)
        rng = np.random.default_rng(seed)
        x = rng.dirichlet(np.ones(ng))
        z = rng.dirichlet(np.ones(ns)) if ns else np.zeros(0)
        if sparse:
            x[rng.random(ng) < 0.5] = 0.0
            x /= x.sum()
            if ns:
                z[rng.random(ns) < 0.5] = 0.0
                z /= z.sum()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            args = [driver, str(out), str(folder), repr(T), repr(P)] + [repr(float(v)) for v in x] + [repr(float(v)) for v in z]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data = json.loads(out.read_text())
        data.update({"folder": rel, "x": x.tolist(), "z": z.tolist()})
        results[name] = data
        print(name, "ok")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    print("written", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
