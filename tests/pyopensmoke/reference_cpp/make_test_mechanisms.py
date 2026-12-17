"""検証用の反応機構を CHEMKIN 形式で作り、上流の前処理器（catalyticFoam preprocessor-kinetic）で XML にする。

チュートリアルの機構は表面が UBI-QEP、気相が総括 1 反応だけなので、次の 2 つで残りの経路を検証する。

- gri30_pt：GRI-Mech 3.0（Cantera 同梱 gri30.yaml を yaml2ck で CHEMKIN へ）＋ Deutschmann の Pt 表面機構
  （Cantera 同梱 ptcombust.yaml の表面反応をこのスクリプトで CHEMKIN 表面形式へ）。三体・Troe・Lindemann・
  熱力学的可逆・重複反応、sticking・被覆率依存・反応次数指定の表面反応を含む。
- features：H2/O2 系の小さな手作り機構。SRI（3・5 係数）、Troe 3 係数、特定の衝突相手 (+H2O)、
  明示的逆反応（REV）、分数次数（FORD、平滑化経路）、表面の Motz-Wise・Langmuir-Hinshelwood・
  熱力学的可逆反応を含む（表面の REV は上流の前処理器が未対応）。

前処理器のビルド：

    SRC=<catalyticFoam>/libraries/openSMOKEpp4catalyticFoam/source
    clang++ -std=c++14 -O1 -w -I$SRC -I/opt/homebrew/include -I/opt/homebrew/include/eigen3 \
        <catalyticFoam>/preprocessor-kinetic/CHEMKIN_PreProcessor.C -L/opt/homebrew/lib \
        -lboost_filesystem -lboost_program_options -lboost_regex -lboost_date_time -o chemkin_pp
    python make_test_mechanisms.py ./chemkin_pp

出力：tests/pyopensmoke/data/mechanisms/<名前>/{chemkin/*, kinetics/kinetics.xml, kinetics/kinetics.surface.xml}
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cantera as ct
import yaml
from cantera import yaml2ck

OUT = Path(__file__).resolve().parents[1] / "data" / "mechanisms"

INPUT_DIC = """Dictionary CHEMKIN_PreProcessor
{
    @Thermodynamics   Thermo.tdc;
    @Kinetics         Kinetics.kin;
    @Transport        Transport.tra;
    @Surface          Surface.sur;
    @Output           kinetics;
}
"""


def thermo_entry(species: ct.Species, phase: str) -> str:
    """NASA 7 係数を CHEMKIN の固定書式（80 桁 × 4 行）で書く。"""
    c = species.thermo.coeffs
    t_mid, high, low = c[0], c[1:8], c[8:15]
    elements = "".join(f"{el:<2}{int(round(n)):>3}" for el, n in species.composition.items())
    line1 = (f"{species.name:<18}{'':6}{elements:<20}{phase}{species.thermo.min_temp:10.2f}"
             f"{species.thermo.max_temp:10.2f}{t_mid:8.2f}{'':6}1")
    coeffs = list(high) + list(low)

    def fmt(values):
        return "".join(f"{v:15.8E}" for v in values)

    return "\n".join([line1, f"{fmt(coeffs[0:5])}    2", f"{fmt(coeffs[5:10])}    3",
                      f"{fmt(coeffs[10:14]):<75}    4"]) + "\n"


def chemkin_equation(equation: str) -> str:
    """Cantera の反応式（係数と化学種の間に空白）を CHEMKIN 形式（空白なし）に直す。"""
    tokens = equation.split()
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.replace(".", "", 1).isdigit() and i + 1 < len(tokens):
            out.append(tok + tokens[i + 1])
            i += 2
            continue
        out.append(tok)
        i += 1
    return "".join(out)


def tidy_gas_mechanism(text: str) -> str:
    """yaml2ck の出力を OpenSMOKE の前処理器が読める形にする（係数と化学種・(+M) の空白を除く）。"""
    lines = []
    in_reactions = False
    for line in text.splitlines():
        if line.startswith("REACTIONS"):
            in_reactions = True
            lines.append(line)
            continue
        if in_reactions and ("=>" in line or "<=>" in line or "=" in line.split("!")[0]) and "/" not in line:
            parts = line.split()
            # 末尾 3 つが Arrhenius 係数
            equation = " ".join(parts[:-3]).replace(" (+", "(+")
            lines.append(f"{chemkin_equation(equation)}  {' '.join(parts[-3:])}")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def write_gri30(tmp: Path) -> None:
    gas = ct.Solution("gri30.yaml")
    yaml2ck.convert(gas, mechanism_path=tmp / "Kinetics.kin", thermo_path=tmp / "Thermo.tdc",
                    transport_path=tmp / "Transport.tra", overwrite=True)
    text = (tmp / "Kinetics.kin").read_text().replace("O H C N Ar", "O H C N Ar Pt")
    (tmp / "Kinetics.kin").write_text(tidy_gas_mechanism(text))


def append_surface_thermo(tmp: Path, surface: ct.Interface, names) -> None:
    text = (tmp / "Thermo.tdc").read_text().rstrip()
    assert text.endswith("END")
    entries = "".join(thermo_entry(surface.species(n), "S") for n in names)
    (tmp / "Thermo.tdc").write_text(text[:-3] + entries + "END\n")


def write_ptcombust_surface(tmp: Path) -> None:
    """ptcombust.yaml の Pt 表面反応を CHEMKIN 表面形式で書く（単位は cm, mol, J/mol のまま）。"""
    data_dir = Path(ct.__file__).parent / "data"
    doc = yaml.safe_load((data_dir / "ptcombust.yaml").read_text())
    surface = ct.Interface("ptcombust.yaml", "Pt_surf")
    phase = [p for p in doc["phases"] if p["name"] == "Pt_surf"][0]
    names = surface.species_names
    append_surface_thermo(tmp, surface, names)
    lines = ["MATERIAL MAT-1", "", f"SITE/PT_SURFACE/    SDEN/{phase['site-density']:.6E}/"]
    lines.append("    " + "  ".join(names))
    lines += ["END", "", "REACTIONS JOULES/MOLE MOLES"]
    for r in doc["reactions"]:
        equation = chemkin_equation(r["equation"])
        if "sticking-coefficient" in r:
            k = r["sticking-coefficient"]
        else:
            k = r["rate-constant"]
        lines.append(f"{equation}   {float(k['A']):.10E} {float(k['b'])} {float(k['Ea'])}")
        if "sticking-coefficient" in r:
            lines.append("STICK")
        for sp, cov in r.get("coverage-dependencies", {}).items():
            lines.append(f"COV /{sp} {float(cov['a'])} {float(cov['m'])} {float(cov['E'])}/")
        for sp, order in r.get("orders", {}).items():
            lines.append(f"FORD /{sp} {float(order)}/")
        if r.get("duplicate"):
            lines.append("DUPLICATE")
    lines.append("END")
    (tmp / "Surface.sur").write_text("\n".join(lines) + "\n")


FEATURES_GAS = """ELEMENTS
H O N AR Pt
END

SPECIES
H2 H O O2 OH H2O HO2 H2O2 N2 AR
END

REACTIONS
H+O2<=>O+OH                3.547E+15  -0.406  1.6599E+04
H2+O<=>H+OH                5.080E+04   2.670  6.290E+03
REV /1.0E+04 2.5 4.0E+03/
H2+OH<=>H2O+H              2.160E+08   1.510  3.430E+03
H2+M<=>H+H+M               4.577E+19  -1.400  1.0438E+05
H2/2.5/ H2O/12.0/ AR/0.0/
O+O+M<=>O2+M               6.165E+15  -0.500  0.0
H2/2.5/ H2O/12.0/ AR/0.83/
H+O2(+M)<=>HO2(+M)         1.475E+12   0.600  0.0
LOW/6.366E+20 -1.720 5.248E+02/
TROE/0.8 1.0E-30 1.0E+30/
H2/2.0/ H2O/11.0/ O2/0.78/
H2O2(+M)<=>OH+OH(+M)       2.951E+14   0.000  4.843E+04
LOW/1.202E+17 0.000 4.550E+04/
SRI/0.5 300.0 2000.0/
H2/2.5/ H2O/12.0/
O+OH(+M)<=>HO2(+M)         1.0E+13     0.000  0.0
LOW/1.0E+17 -1.0 0.0/
SRI/0.4 200.0 1500.0 1.1 0.2/
H+OH(+H2O)<=>H2O(+H2O)     2.5E+13     0.000  0.0
LOW/4.0E+22 -2.0 0.0/
HO2+H=>H2+O2               1.660E+13   0.000  8.23E+02
FORD /HO2 0.5/
HO2+OH=>H2O+O2             2.890E+13   0.000 -4.97E+02
FORD /OH 1.5/
FORD /HO2 0.8/
H2O2+OH<=>HO2+H2O          1.000E+12   0.000  0.0
DUPLICATE
H2O2+OH<=>HO2+H2O          5.800E+14   0.000  9.557E+03
DUPLICATE
H2+0.5O2=>H2O              1.0E+12     0.0    2.0E+04
FORD /O2 0.25/
END
"""

FEATURES_SURFACE = """MATERIAL MAT-1

SITE/PT_SURFACE/    SDEN/2.7063E-9/
    PT(S)  H(S)  H2O(S)  OH(S)  O(S)
END

REACTIONS JOULES/MOLE MWON
H2+2PT(S)=>2H(S)           0.046   0.0   0.0
STICK
COV /H(S) 0.0 -1.0 0.0/
2H(S)=>H2+2PT(S)           3.7E+21  0.0  6.74E+04
COV /H(S) 0.5 0.0 -6.0E+03/
O2+2PT(S)=>2O(S)           0.07     0.0  0.0
STICK
MWOFF
H(S)+O(S)<=>OH(S)+PT(S)    3.7E+21  0.0  1.15E+04
H(S)+OH(S)<=>H2O(S)+PT(S)  3.7E+21  0.0  1.74E+04
OH(S)+OH(S)<=>H2O(S)+O(S)  3.7E+21  0.0  4.82E+04
H2O+PT(S)=>H2O(S)          0.75     0.0  0.0
STICK
H2O(S)=>H2O+PT(S)          1.0E+13  0.0  4.03E+04
OH(S)=>OH+PT(S)            1.0E+13  0.0  1.928E+05
FORD /OH(S) 0.8/
H2+O(S)=>H2O(S)            1.0E+15  0.0  5.0E+04
LANG /H2 2.0E+02 0.0 -1.0E+03 1.0/
LANG /O2 5.0E+01 0.5 -2.0E+03 1.0/
END
"""


def write_features(tmp: Path) -> None:
    gas = ct.Solution("gri30.yaml")
    yaml2ck.convert(gas, mechanism_path=tmp / "unused.kin", thermo_path=tmp / "Thermo.tdc",
                    transport_path=tmp / "Transport.tra", overwrite=True)
    (tmp / "unused.kin").unlink()
    (tmp / "Kinetics.kin").write_text(FEATURES_GAS)
    surface = ct.Interface("ptcombust.yaml", "Pt_surf")
    append_surface_thermo(tmp, surface, ["PT(S)", "H(S)", "H2O(S)", "OH(S)", "O(S)"])
    (tmp / "Surface.sur").write_text(FEATURES_SURFACE)


def build(name: str, writer, preprocessor: str) -> None:
    target = OUT / name
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        writer(tmp)
        (tmp / "input.dic").write_text(INPUT_DIC)
        proc = subprocess.run([preprocessor, "--input", "input.dic"], cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0 or not (tmp / "kinetics" / "kinetics.xml").exists():
            print(proc.stdout[-4000:])
            raise RuntimeError(f"前処理に失敗: {name}")
        if target.exists():
            shutil.rmtree(target)
        (target / "chemkin").mkdir(parents=True)
        (target / "kinetics").mkdir()
        for f in ("Kinetics.kin", "Thermo.tdc", "Transport.tra", "Surface.sur", "input.dic"):
            shutil.copy(tmp / f, target / "chemkin" / f)
        for f in ("kinetics.xml", "kinetics.surface.xml"):
            shutil.copy(tmp / "kinetics" / f, target / "kinetics" / f)
    print(name, "ok")


if __name__ == "__main__":
    pp = str(Path(sys.argv[1]).resolve())
    build("features", write_features, pp)
    build("gri30_pt", lambda tmp: (write_gri30(tmp), write_ptcombust_surface(tmp)), pp)
