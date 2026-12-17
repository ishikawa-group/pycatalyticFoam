"""CHEMKIN 形式の反応機構を直接読む（`catalyticFoam_CHEMKINPreProcessor` の代わり）。

`Mechanism.from_chemkin(...)` と `Mechanism.from_input_dic("kinetic/input.dic")` の中身。C++ の前処理器
（OpenSMOKE++ 0.15）と同じ規則で読み、同じ数値の機構を作る：

- 熱力学（Thermo.tdc）：NASA 7 係数の固定桁の書式。化学種名・元素名は大文字にして照合する。
  分子量は OpenSMOKE++ の原子量表（H・C・N・O などは単精度に丸めた値）で求め、元素は
  現れた順に並べてから C・H・O・N を先頭へ入れ替える（前処理器の XML と同じ並び）。
- 気相反応（Kinetics.kin）：素反応・三体（+M）・fall-off（Lindemann・Troe・SRI、(+M) と (+化学種)）、
  第三体効率、陽な逆反応（REV）、反応次数（FORD）、DUPLICATE。単位は REACTIONS 行の
  CAL/MOLE・KCAL/MOLE・JOULES/MOLE・KJOULES/MOLE・KELVINS・EVOLTS と MOLES・MOLECULES。
- 表面反応（Surface.sur）：SITE と SDEN、占有サイト数、質量作用則（= / <=> は熱力学から逆反応）、
  付着確率（STICK、MWON/MWOFF）、被覆率依存（COV）、反応次数（FORD）、Langmuir-Hinshelwood（LANG）、
  UBI-QEP（HEATS_OF_CHEMISORPTION と UBIQEP）。
- 輸送物性（Transport.tra）：Lennard-Jones パラメータから、前処理器と同じ運動論の式で粘度・熱伝導率・
  二成分拡散係数・熱拡散比を 300〜3600 K の 10 点で求め、ln T（熱拡散比は T）の 3 次式に当てはめる。
  正規方程式は Eigen の FullPivLU と同じ規則で解く（熱拡散比の行列はほぼ特異で、前処理器は定数項と
  1 次の項を 0 にする。この癖も同じにする）。

対応しない書式（PLOG・CHEB・HIGH（化学活性化）・LUMPED・LHDE・LHNU・LHPR・RORD・反応ごとの UNITS・
BULK 相・複数のサイト相・表面の陽な逆反応・TEMP による多区間の熱力学）は NotImplementedError にする。
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ._opensmoke_tables import (
    ATOMIC_WEIGHTS,
    DELTA_STAR,
    FIT_ASTAR,
    FIT_BSTAR,
    FIT_CSTAR,
    OMEGA11,
    OMEGA22,
    T_STAR,
)
from .constants import (
    K_BOLTZMANN,
    MAX_MW_THERMAL_DIFFUSION_RATIOS,
    N_AVOGADRO_KMOL,
    R_CAL_MOL,
    R_J_KMOL,
    R_J_MOL,
)
from .gas import TransportFits
from .yamlio import format_equation

N_AVOGADRO_MOL = N_AVOGADRO_KMOL * 1e-3
J_FROM_CAL = R_J_MOL / R_CAL_MOL
J_FROM_EV = 1.6021765314e-19

# REACTIONS 行のエネルギー単位 → J/kmol にする係数（ReactionPolicy_CHEMKIN::ConversionFactors）
ENERGY_UNITS = {
    "CAL": 1e3 * J_FROM_CAL, "CAL/MOLE": 1e3 * J_FROM_CAL,
    "KCAL": 1e6 * J_FROM_CAL, "KCAL/MOLE": 1e6 * J_FROM_CAL,
    "JOUL": 1e3, "JOULES": 1e3, "JOULES/MOLE": 1e3,
    "KJOU": 1e6, "KJOULES": 1e6, "KJOULES/MOLE": 1e6,
    "EVOL": 1e3 * N_AVOGADRO_MOL * J_FROM_EV, "EVOLTS": 1e3 * N_AVOGADRO_MOL * J_FROM_EV,
    "KELV": 1e3 * R_J_MOL, "KELVINS": 1e3 * R_J_MOL,
}
QUANTITY_UNITS = {"MOLE": 1.0, "MOLES": 1.0, "MOLEC": N_AVOGADRO_MOL, "MOLECULES": N_AVOGADRO_MOL}
PRESSURE_UNITS = {"ATM", "BAR", "DYN", "DYNES", "PAS", "PASCALS", "TOR", "TORR"}

_GAS_KEYWORDS_UNSUPPORTED = {"HIGH", "PLOG", "CHEB", "TCHEB", "PCHEB", "RORD", "UNITS", "LT", "RLT", "JAN", "FIT1",
                             "EXCI", "MOME", "XSMI", "TDEP", "USRPROG", "LUMPED", "EXTPLOG", "EXTFALLOFF"}
_SURFACE_KEYWORDS_UNSUPPORTED = {"LUMPED", "LHDE", "LHNU", "LHPR", "RORD", "UNITS", "USRPROG", "REV", "BOHM",
                                 "ENRGDEP", "YIELD"}


def _strip(line: str) -> str:
    return line.split("!", 1)[0].rstrip()


def _float(text: str, what: str) -> float:
    try:
        return float(text.replace("D", "E").replace("d", "e"))
    except ValueError:
        raise ValueError(f"{what}: 数値でない {text!r}") from None


def atomic_weight(symbol: str) -> float:
    """OpenSMOKE++ の原子量 [kg/kmol]。記号は大文字小文字を問わない（電子 E は 0）。"""
    if symbol in ATOMIC_WEIGHTS:
        return ATOMIC_WEIGHTS[symbol]
    cap = symbol.capitalize()
    if cap in ATOMIC_WEIGHTS:
        return ATOMIC_WEIGHTS[cap]
    raise ValueError(f"元素 {symbol!r} の原子量が OpenSMOKE++ の表にない")


# ----------------------------------------------------------------------------
# input.dic
# ----------------------------------------------------------------------------


@dataclass
class ChemkinFiles:
    thermo: Path
    kinetics: Path
    surface: Path | None = None
    transport: Path | None = None
    output: Path | None = None  # 前処理器の出力フォルダ（@Output）


def read_input_dic(path) -> ChemkinFiles:
    """前処理器の入力辞書（`Dictionary CHEMKIN_PreProcessor { @Thermodynamics ...; }`）を読む。"""
    path = Path(path)
    text = re.sub(r"//.*", "", path.read_text())
    entries = dict(re.findall(r"@(\w+)\s+([^;]+);", text))
    unknown = set(entries) - {"Thermodynamics", "Kinetics", "Surface", "Transport", "Output"}
    if unknown:
        raise NotImplementedError(f"{path}: 前処理器の指定 {sorted(unknown)} は未対応")
    if "Thermodynamics" not in entries or "Kinetics" not in entries:
        raise ValueError(f"{path}: @Thermodynamics と @Kinetics が要る")

    def resolve(key):
        value = entries.get(key)
        if value is None:
            return None
        p = Path(value.strip().strip('"'))
        return p if p.is_absolute() else path.parent / p

    return ChemkinFiles(thermo=resolve("Thermodynamics"), kinetics=resolve("Kinetics"), surface=resolve("Surface"),
                        transport=resolve("Transport"), output=resolve("Output"))


# ----------------------------------------------------------------------------
# 熱力学（NASA 7 係数）
# ----------------------------------------------------------------------------


@dataclass
class ThermoRecord:
    name: str
    composition: list  # [(元素（大文字）, 数)]（記録の順）
    phase: str
    t_low: float
    t_mid: float
    t_high: float
    high: list  # 7 係数
    low: list


def _record_composition(line: str, name: str) -> list:
    atomic = line[24:44] + line[73:78]
    out = []
    for k in range(0, len(atomic), 5):
        el = atomic[k:k + 2].strip()
        num = atomic[k + 2:k + 5].strip()
        if not el or el[0].isdigit():
            continue
        n = _float(num, f"熱力学 {name} の元素 {el} の数") if num else 0.0
        if n != 0.0:
            out.append((el.upper(), n))
    return out


def read_thermo(path) -> dict:
    """Thermo.tdc → {大文字の化学種名: ThermoRecord}（同じ名前が複数あれば最初のもの）。"""
    lines = [ln.rstrip("\n") for ln in Path(path).read_text().splitlines()]
    good = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("!")]
    start = next((i for i, ln in enumerate(good) if ln.split()[0].upper().startswith("THER")), None)
    if start is None:
        raise ValueError(f"{path}: THERMO 行がない")
    defaults = [_float(v, "THERMO の温度") for v in good[start + 1].split()[:3]]
    if len(defaults) != 3:
        raise ValueError(f"{path}: THERMO の次の行に温度 3 つ（低・中・高）が要る")
    records = {}
    i = start + 2
    while i < len(good):
        line = good[i]
        if line.split()[0].upper() == "END":
            break
        if i + 3 >= len(good):
            raise ValueError(f"{path}: 熱力学の記録が途中で終わっている（{line.strip()!r}）")
        name = line[:16].split()[0].upper() if line[:16].strip() else line.split()[0].upper()
        if len(line) > 80 and line[80:].strip().startswith("&"):
            raise NotImplementedError(f"{path}: {name}: 元素の追加行（&）は未対応")
        body = good[i + 1:i + 4]
        if body[0].split()[0].upper() == "TEMP":
            raise NotImplementedError(f"{path}: {name}: TEMP による多区間の熱力学は未対応")
        coeffs = []
        for row, count in zip(body, (5, 5, 4)):
            coeffs += [_float(row[15 * k:15 * (k + 1)], f"熱力学 {name}") for k in range(count)]
        t_low = _float(line[45:55], f"{name} の T_low") if line[45:55].strip() else defaults[0]
        t_high = _float(line[55:65], f"{name} の T_high") if line[55:65].strip() else defaults[2]
        t_mid = _float(line[65:73], f"{name} の T_mid") if line[65:73].strip() else defaults[1]
        if not (t_low <= t_mid <= t_high):
            raise ValueError(f"{path}: {name}: 温度の並びが T_low ≤ T_mid ≤ T_high でない")
        if name not in records:
            records[name] = ThermoRecord(name=name, composition=_record_composition(line, name),
                                         phase=line[44:45], t_low=t_low, t_mid=t_mid, t_high=t_high,
                                         high=coeffs[0:7], low=coeffs[7:14])
        i += 4
    return records


def _element_order(records: list) -> list:
    """前処理器（AtomicCompositionTable::CreateAtomicElementLists）と同じ元素の並び。"""
    names = []
    for rec in records:
        for el, _ in rec.composition:
            if el not in names:
                names.append(el)
    current = 0
    for target in ("C", "H", "O", "N"):
        if target in names:
            j = names.index(target)
            names[current], names[j] = names[j], names[current]
            current += 1
    return names


def _species_entry(name: str, rec: ThermoRecord, sites: float | None = None) -> dict:
    composition = {}
    for el, n in rec.composition:
        composition[el] = composition.get(el, 0.0) + n
    entry = {"name": name, "composition": composition,
             "thermo": {"model": "NASA7", "temperature-ranges": [rec.t_low, rec.t_mid, rec.t_high],
                        "data": [list(rec.low), list(rec.high)]}}
    if sites is not None:
        entry["sites"] = sites
    return entry


# ----------------------------------------------------------------------------
# 反応式と補助行
# ----------------------------------------------------------------------------

_COLLIDER = re.compile(r"\(\+([^()]+)\)")
_COEF = re.compile(r"^(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)(.+)$")
_AUX = re.compile(r"([^\s/]+)\s*(?:/([^/]*)/)?")


class _Names(dict):
    """化学種名の表（そのままの名前で引き、なければ大文字で引く）。"""

    def __init__(self, names):
        super().__init__((s, s) for s in names)
        self.upper = {s.upper(): s for s in names}

    def find(self, name: str) -> str | None:
        return self.get(name) or self.upper.get(name.upper())


def _lookup(name: str, species: _Names) -> str | None:
    return species.find(name)


def _parse_side(text: str, species: dict, what: str) -> tuple:
    """反応式の片側（空白なし）→ ({化学種: 係数}, 衝突相手 None / 'M' / '(+M)' / '(+X)')。"""
    collider = None
    found = _COLLIDER.findall(text)
    if found:
        if len(found) > 1:
            raise ValueError(f"{what}: (+...) が 2 つある")
        x = found[0]
        collider = "(+M)" if x.upper() == "M" else x
        text = _COLLIDER.sub("", text)
    parts = text.split("+")
    terms = []
    for part in parts:
        if part == "" and terms:
            terms[-1] += "+"  # 末尾が + の化学種名（イオン）
        else:
            terms.append(part)
    out = {}
    for term in terms:
        if term == "":
            raise ValueError(f"{what}: 空の項")
        if term.upper() == "M":
            if collider is not None:
                raise ValueError(f"{what}: M と (+...) が両方ある")
            collider = "M"
            continue
        name = _lookup(term, species)
        coef = 1.0
        if name is None:
            m = _COEF.match(term)
            if m:
                coef = float(m.group(1))
                name = _lookup(m.group(2), species)
        if name is None:
            raise ValueError(f"{what}: 化学種 {term!r} が宣言されていない")
        out[name] = out.get(name, 0.0) + coef
    return out, collider


def _parse_reaction_line(line: str, species: dict, what: str) -> dict:
    tokens = line.split()
    if len(tokens) < 4:
        raise ValueError(f"{what}: 反応式と A・b・E が要る: {line.strip()!r}")
    A, b, E = (_float(t, f"{what} の速度定数") for t in tokens[-3:])
    eq = "".join(tokens[:-3])
    for arrow, reversible in (("<=>", True), ("=>", False), ("=", True)):
        if arrow in eq:
            lhs, rhs = eq.split(arrow, 1)
            break
    else:
        raise ValueError(f"{what}: 反応式に = がない: {line.strip()!r}")
    reac, c1 = _parse_side(lhs, species, f"{what} {eq}")
    prod, c2 = _parse_side(rhs, species, f"{what} {eq}")
    if c1 != c2:
        raise ValueError(f"{what} {eq}: 左右の衝突相手が違う（{c1} / {c2}）")
    return {"text": eq, "reactants": reac, "products": prod, "reversible": reversible, "collider": c1,
            "A": A, "b": b, "E": E, "aux": []}


def _is_reaction_line(line: str) -> bool:
    return "=" in re.sub(r"/[^/]*/", "", line)


def _read_reactions(lines: list, species: dict, what: str) -> list:
    reactions = []
    for line in lines:
        if not line.strip():
            continue
        if _is_reaction_line(line):
            reactions.append(_parse_reaction_line(line, species, f"{what} {len(reactions) + 1}"))
            continue
        if not reactions:
            raise ValueError(f"{what}: 反応の前に補助行がある: {line.strip()!r}")
        for m in _AUX.finditer(line.strip()):
            reactions[-1]["aux"].append((m.group(1), m.group(2)))
    return reactions


def _numbers(values: str | None, n_min: int, n_max: int, what: str) -> list:
    if values is None:
        raise ValueError(f"{what}: /値/ がない")
    out = [_float(v, what) for v in values.split()]
    if not (n_min <= len(out) <= n_max):
        raise ValueError(f"{what}: 値の数 {len(out)}（{n_min}〜{n_max} 個）")
    return out


def _species_value(values: str | None, species: dict, what: str) -> tuple:
    words = (values or "").split()
    if len(words) < 2:
        raise ValueError(f"{what}: /化学種 値.../ が要る")
    name = _lookup(words[0], species)
    if name is None:
        raise ValueError(f"{what}: 化学種 {words[0]!r} が宣言されていない")
    return name, [_float(v, what) for v in words[1:]]


def _units_from_line(words: list, what: str, allow_motz: bool = False) -> tuple:
    e_conv, a_conv, motz = ENERGY_UNITS["CAL/MOLE"], 1.0, False
    for w in words:
        u = w.upper()
        if u in ENERGY_UNITS:
            e_conv = ENERGY_UNITS[u]
        elif u in QUANTITY_UNITS:
            a_conv = QUANTITY_UNITS[u]
        elif allow_motz and u in ("MWON", "MWOFF"):
            motz = u == "MWON"
        elif u in PRESSURE_UNITS:
            raise NotImplementedError(f"{what}: 圧力単位の濃度（{w}）は未対応")
        else:
            raise NotImplementedError(f"{what}: REACTIONS 行の指定 {w!r} は未対応")
    return e_conv, a_conv, motz


def _section_key(head: str) -> str | None:
    h = head.upper()
    if h == "MATERIAL" or h == "HEATS_OF_CHEMISORPTION":
        return h
    if h.startswith("SITE"):
        return "SITE"
    if h.startswith("BULK"):
        return "BULK"
    for key in ("ELEMENTS", "SPECIES", "REACTIONS", "THERMO"):
        if h[:4] == key[:4] and key.startswith(h.split("/")[0]):
            return key
    return None


def _sections(path) -> list:
    """コメントを除いた行を [(キーワード, 見出し行の残り, 本文の行)] に分ける（SITE は見出し行全体）。"""
    out = []
    current = None
    for raw in Path(path).read_text().splitlines():
        line = _strip(raw).strip()
        if not line:
            continue
        head = line.split()[0]
        key = _section_key(head)
        if key is not None:
            rest = line if key == "SITE" else line[len(head):].strip()
            current = [key, rest, []]
            out.append(current)
            continue
        if head.upper() == "END":
            current = None
            continue
        if current is None:
            raise ValueError(f"{path}: 節の外の行: {line!r}")
        current[2].append(line)
    return out


# ----------------------------------------------------------------------------
# 気相反応
# ----------------------------------------------------------------------------


def _arrhenius_si(A, b, E, factor, e_conv):
    return {"A": A * factor, "b": b, "Ea": E * e_conv / R_J_KMOL}


def _gas_entries(reactions: list, e_conv: float, a_conv: float, what: str) -> list:
    entries = []
    c = 1e3 / a_conv  # mol/cm³（または分子/cm³）→ kmol/m³
    for j, r in enumerate(reactions):
        name = f"{what} {j + 1} ({r['text']})"
        orders = dict(r["reactants"])
        eff, troe, sri, low, rev, duplicate = {}, None, None, None, None, False
        for key, values in r["aux"]:
            ku = key.upper()
            if ku in ("DUP", "DUPLICATE"):
                duplicate = True
            elif ku == "LOW":
                low = _numbers(values, 3, 3, f"{name} LOW")
            elif ku == "TROE":
                troe = _numbers(values, 3, 4, f"{name} TROE")
            elif ku == "SRI":
                sri = _numbers(values, 3, 5, f"{name} SRI")
            elif ku == "REV":
                rev = _numbers(values, 3, 3, f"{name} REV")
            elif ku == "FORD":
                s, v = _species_value(values, r["species"], f"{name} FORD")
                if len(v) != 1:
                    raise ValueError(f"{name}: FORD requires one order")
                orders[s] = v[0]
            elif ku in _GAS_KEYWORDS_UNSUPPORTED:
                raise NotImplementedError(f"{name}: {key} は未対応")
            elif values is not None:
                s = _lookup(key, r["species"])
                if s is None:
                    raise ValueError(f"{name}: 補助行のキーワードまたは化学種 {key!r} が分からない")
                eff[s] = _numbers(values, 1, 1, f"{name} 第三体効率 {key}")[0]
            else:
                raise NotImplementedError(f"{name}: {key} は未対応")
        collider = r["collider"]
        lam = sum(orders.values())
        entry = {}
        if collider in (None, "M"):
            if low is not None or troe is not None or sri is not None:
                raise ValueError(f"{name}: LOW・TROE・SRI は (+M) の反応にだけ書ける")
            extra = 1.0 if collider == "M" else 0.0
            entry["rate-constant"] = _arrhenius_si(r["A"], r["b"], r["E"], c ** (1.0 - lam - extra), e_conv)
            if collider == "M":
                entry["type"] = "three-body"
            if rev is not None:
                if not r["reversible"]:
                    raise ValueError(f"{name}: REV は可逆反応にだけ書ける")
                lam_p = sum(r["products"].values())
                entry["opensmoke-reverse-rate-constant"] = _arrhenius_si(*rev, c ** (1.0 - lam_p - extra), e_conv)
        else:
            if low is None:
                raise ValueError(f"{name}: (+M) の反応には LOW が要る")
            if rev is not None:
                raise NotImplementedError(f"{name}: fall-off 反応の REV は前処理器も受け付けない")
            entry["type"] = "falloff"
            entry["low-P-rate-constant"] = _arrhenius_si(*low, c ** (-lam), e_conv)
            entry["high-P-rate-constant"] = _arrhenius_si(r["A"], r["b"], r["E"], c ** (1.0 - lam), e_conv)
            if troe is not None:
                entry["Troe"] = dict(zip(("A", "T3", "T1", "T2"), troe))
            if sri is not None:
                entry["SRI"] = dict(zip(("A", "B", "C", "D", "E"), sri))
        if collider not in (None, "M", "(+M)") and eff:
            raise ValueError(f"{name}: 特定の化学種の fall-off に第三体効率は書けない")
        if eff:
            entry["efficiencies"] = eff
        col = None if collider is None else ("M" if collider == "M" else
                                             "(+M)" if collider == "(+M)" else f"(+{collider})")
        entry["equation"] = format_equation(r["reactants"], r["products"], r["reversible"], col)
        if any(abs(orders[s] - r["reactants"].get(s, 0.0)) > 0 for s in orders):
            entry["orders"] = orders
            if any(s not in r["reactants"] for s in orders):
                entry["nonreactant-orders"] = True
        if duplicate:
            entry["duplicate"] = True
        entries.append(entry)
    return entries


def read_gas_kinetics(path, thermo: dict) -> tuple:
    """Kinetics.kin → (化学種名, 反応の項目（SI）)。"""
    species, lines, units = [], None, []
    for key, rest, body in _sections(path):
        if key == "ELEMENTS":
            if "/" in " ".join(body) + rest:
                raise NotImplementedError(f"{path}: ELEMENTS の原子量指定は未対応")
        elif key == "SPECIES":
            species += (rest + " " + " ".join(body)).split()
        elif key == "REACTIONS":
            if lines is not None:
                raise NotImplementedError(f"{path}: REACTIONS 節が複数ある")
            units, lines = rest.split(), body
        elif key == "THERMO":
            raise NotImplementedError(f"{path}: 反応ファイル内の THERMO は未対応（Thermo.tdc に書くこと）")
        else:
            raise ValueError(f"{path}: 気相の反応ファイルに {key} 節がある")
    if len(set(species)) != len(species):
        raise ValueError(f"{path}: 化学種が重複して宣言されている")
    missing = [s for s in species if s.upper() not in thermo]
    if missing:
        raise ValueError(f"{path}: 熱力学データがない化学種 {missing}")
    table = _Names(species)
    reactions = _read_reactions(lines or [], table, f"{path.name} の反応")
    for r in reactions:
        r["species"] = table
    e_conv, a_conv, _ = _units_from_line(units, f"{path}")
    return species, _gas_entries(reactions, e_conv, a_conv, f"{path.name} の反応")


# ----------------------------------------------------------------------------
# 表面反応
# ----------------------------------------------------------------------------


def _surface_entries(reactions, n_gas_names: set, site_names: set, e_conv, a_conv, motz_default, what):
    entries, ubi = [], []
    for j, r in enumerate(reactions):
        name = f"{what} {j + 1} ({r['text']})"
        if r["collider"] is not None:
            raise NotImplementedError(f"{name}: 第三体を含む表面反応は未対応")
        orders = dict(r["reactants"])
        stick, motz, duplicate = False, None, False
        cov, lang, ubi_spec = {}, {}, None
        for key, values in r["aux"]:
            ku = key.upper()
            if ku == "STICK":
                stick = True
            elif ku == "MWON":
                motz = True
            elif ku == "MWOFF":
                motz = False
            elif ku in ("DUP", "DUPLICATE"):
                duplicate = True
            elif ku == "COV":
                s, v = _species_value(values, r["species"], f"{name} COV")
                if s not in site_names:
                    raise NotImplementedError(f"{name}: サイト種以外 {s!r} の COV は未対応")
                if len(v) != 3:
                    raise ValueError(f"{name} COV: 値は 3 つ（a m E）")
                if s in cov:
                    raise ValueError(f"{name}: duplicate COV for {s}")
                cov[s] = {"a": v[0], "m": v[1], "E": v[2] * e_conv / R_J_KMOL}
            elif ku == "FORD":
                s, v = _species_value(values, r["species"], f"{name} FORD")
                if len(v) != 1:
                    raise ValueError(f"{name}: FORD requires one order")
                orders[s] = v[0]
            elif ku == "LANG":
                s, v = _species_value(values, r["species"], f"{name} LANG")
                if s not in n_gas_names:
                    raise ValueError(f"{name}: LANG の化学種は気相種であること")
                if len(v) != 4:
                    raise ValueError(f"{name} LANG: 値は 4 つ（K0 b H order）")
                if s in lang:
                    raise ValueError(f"{name}: 同じ化学種に LANG が 2 回ある")
                lang[s] = v
            elif ku == "UBIQEP":
                ubi_spec = (values or "").split()
            elif ku in _SURFACE_KEYWORDS_UNSUPPORTED:
                raise NotImplementedError(f"{name}: {key} は未対応")
            else:
                raise NotImplementedError(f"{name}: 補助行 {key!r} は未対応")
        if motz is not None and not stick:
            raise ValueError(f"{name}: MWON/MWOFF requires STICK")
        if ubi_spec is not None and (stick or cov or lang):
            raise NotImplementedError(f"{name}: UBI-QEP cannot be combined with STICK/COV/LANG")
        if lang and (stick or cov):
            raise ValueError(f"{name}: LANG は STICK・COV と併用できない")
        equation = format_equation(r["reactants"], r["products"], r["reversible"])
        if ubi_spec is not None:
            if r["reversible"]:
                raise ValueError(f"{name}: UBI-QEP の反応は不可逆（=>）で書くこと")
            ubi.append({"equation": equation, "reactants": r["reactants"], "products": r["products"], "A": r["A"],
                        "b": r["b"], "sigma": r["E"], "ubiqep": ubi_spec, "orders": orders, "name": name})
            continue
        entry = {"equation": equation}
        if stick:
            gas = [s for s in r["reactants"] if s in n_gas_names]
            if len(gas) != 1 or r["reactants"][gas[0]] != 1.0:
                raise ValueError(f"{name}: STICK の反応は気相種 1 分子の吸着であること")
            entry["sticking-coefficient"] = {"A": r["A"], "b": r["b"], "Ea": r["E"] * e_conv / R_J_KMOL}
            entry["sticking-species"] = gas[0]
            entry["Motz-Wise"] = bool(motz_default if motz is None else motz)
        else:
            g = sum(v for s, v in orders.items() if s in n_gas_names)
            s_ = sum(v for s, v in orders.items() if s in site_names)
            factor = (1e-3 ** (1.0 - g - s_) / 1e-4 ** (1.0 - 1.5 * g - s_) / a_conv ** (1.0 - g - s_))
            entry["rate-constant"] = _arrhenius_si(r["A"], r["b"], r["E"], factor, e_conv)
        if cov:
            entry["coverage-dependencies"] = cov
        if any(abs(orders[s] - r["reactants"].get(s, 0.0)) > 0 for s in orders):
            entry["orders"] = orders
            if any(s not in r["reactants"] for s in orders):
                entry["nonreactant-orders"] = True
        if lang:
            entry["opensmoke-langmuir"] = {
                "denominator-order": 2.0, "pressure-units": False,
                "species": {s: {"lnA": math.log(v[0] / (1e3 / a_conv) ** v[3]), "b": v[1],
                                "H": (v[2] / R_CAL_MOL if e_conv == ENERGY_UNITS["CAL"]
                                      else v[2] * e_conv / R_J_KMOL),
                                "order": v[3], "numerator": False} for s, v in lang.items()},
            }
        if duplicate:
            entry["duplicate"] = True
        entries.append(entry)
    return entries, ubi


def _parse_site(text: str, body: list, what: str) -> tuple:
    m = re.match(r"SITE\s*/\s*([^/]*)/\s*SDEN\s*/\s*([^/]+)/(.*)$", text, re.IGNORECASE)
    if m is None:
        raise ValueError(f"{what}: SITE/名前/ SDEN/値/ の形でない: {text!r}")
    name, sden, rest = m.group(1).strip(), _float(m.group(2).strip(), f"{what} SDEN"), m.group(3)
    words = re.findall(r"[^\s/]+(?:\s*/[^/]*/)?", rest + " " + " ".join(body))
    species, occupancy = [], []
    for w in words:
        mm = re.match(r"([^\s/]+)\s*(?:/([^/]*)/)?$", w)
        species.append(mm.group(1))
        occupancy.append(_float(mm.group(2).strip(), f"{what} {mm.group(1)} の占有数") if mm.group(2) else 1.0)
    return name, sden, species, occupancy


def _parse_heats(rest: str, body: list, sites: dict, gas: dict, what: str) -> dict:
    text = rest + " " + " ".join(body)
    m = re.search(r"TREF\s*/\s*([^/]+)/", text, re.IGNORECASE)
    if m is None:
        raise ValueError(f"{what}: HEATS_OF_CHEMISORPTION に TREF/値/ がない")
    t_ref = _float(m.group(1).strip(), f"{what} TREF")
    text = text[:m.start()] + text[m.end():]
    heats = []
    for sp, values in re.findall(r"([^\s/]+)\s*/([^/]*)/", text):
        name = _lookup(sp, sites) or _lookup(sp, gas)
        if name is None:
            raise ValueError(f"{what}: 化学種 {sp!r} が宣言されていない")
        words = values.split()
        if len(words) < 2 or len(words) % 2:
            raise ValueError(f"{what}: {sp} の値は「温度係数 Q0 [被覆率の化学種 値]...」")
        cov = {}
        for k in range(2, len(words), 2):
            s = _lookup(words[k], sites)
            if s is None:
                raise ValueError(f"{what}: {sp} の被覆率依存の化学種 {words[k]!r} がサイト種にない")
            cov[s] = _float(words[k + 1], f"{what} {sp}")
        heats.append({"species": name, "temperature-coefficient": _float(words[0], f"{what} {sp}"),
                      "Q0": _float(words[1], f"{what} {sp}"), "coverage": cov})
    return {"reference-temperature": t_ref, "chemisorption-heats": heats}


def _ubi_reactions(ubi: list) -> list:
    """UBIQEP /クラス 型 DIR|REV ラベル.../ の反応を、正逆の組（DIR の直後に REV）にまとめる。"""
    out = []
    for k in range(0, len(ubi), 2):
        f = ubi[k]
        if k + 1 >= len(ubi):
            raise ValueError(f"{f['name']}: UBI-QEP の DIR の次に REV の反応が要る")
        rv = ubi[k + 1]
        spec_f, spec_r = f["ubiqep"], rv["ubiqep"]
        if len(spec_f) < 3 or spec_f[2].upper() != "DIR" or len(spec_r) < 3 or spec_r[2].upper() != "REV":
            raise ValueError(f"{f['name']}: UBI-QEP の反応は DIR と REV を続けて書くこと")
        if f["reactants"] != rv["products"] or f["products"] != rv["reactants"]:
            raise ValueError(f"{f['name']}: UBI-QEP REV is not the reverse of DIR")
        if spec_f[0] != spec_r[0] or spec_f[3:] != spec_r[3:]:
            raise ValueError(f"{f['name']}: UBI-QEP の DIR と REV でクラスやラベルが違う")
        out.append({"class": int(spec_f[0]), "forward": f, "reverse": rv,
                    "types": (spec_f[1].upper(), spec_r[1].upper()), "labels": spec_f[3:]})
    return out


def read_surface(path, gas_species: list, thermo: dict) -> dict:
    """Surface.sur → 表面相の項目（SI）。"""
    site = None
    lines = None
    units = []
    heats = None
    for key, rest, body in _sections(path):
        if key == "MATERIAL":
            continue
        if key == "SITE":
            if site is not None:
                raise NotImplementedError(f"{path}: 複数のサイト相は未対応")
            site = _parse_site(rest, body, f"{path}")
        elif key == "BULK":
            raise NotImplementedError(f"{path}: BULK 相は未対応")
        elif key == "REACTIONS":
            if lines is not None:
                raise NotImplementedError(f"{path}: multiple surface REACTIONS sections")
            units, lines = rest.split(), body
        elif key == "HEATS_OF_CHEMISORPTION":
            if heats is not None:
                raise NotImplementedError(f"{path}: multiple HEATS_OF_CHEMISORPTION sections")
            heats = (rest, body)
        else:
            raise ValueError(f"{path}: 表面の反応ファイルに {key} 節がある")
    if site is None:
        raise ValueError(f"{path}: SITE 節がない")
    site_name, sden, site_species, occupancy = site
    missing = [s for s in site_species if s.upper() not in thermo]
    if missing:
        raise ValueError(f"{path}: 熱力学データがないサイト種 {missing}")
    table = _Names(list(gas_species) + site_species)
    reactions = _read_reactions(lines or [], table, f"{path.name} の反応")
    for r in reactions:
        r["species"] = table
    e_conv, a_conv, motz = _units_from_line(units, f"{path}", allow_motz=True)
    entries, ubi = _surface_entries(reactions, set(gas_species), set(site_species), e_conv, a_conv, motz,
                                    f"{path.name} の反応")
    out = {"name": site_name, "sden": sden, "species": site_species, "occupancy": occupancy,
           "reactions": entries, "motz": motz}
    if ubi:
        if entries:
            raise NotImplementedError(f"{path}: UBI-QEP と通常の表面反応の混在は未対応")
        if heats is None:
            raise ValueError(f"{path}: UBIQEP の反応には HEATS_OF_CHEMISORPTION が要る")
        out["ubiqep"] = _parse_heats(*heats, _Names(site_species), _Names(gas_species), f"{path}")
        out["ubiqep"]["pairs"] = _ubi_reactions(ubi)
    return out


# ----------------------------------------------------------------------------
# 輸送物性
# ----------------------------------------------------------------------------


def read_transport(path) -> dict:
    """Transport.tra → {大文字の化学種名: (形, ε/k [K], σ [Å], μ [Debye], α [Å³], Z_rot(298))}。"""
    out = {}
    for raw in Path(path).read_text().splitlines():
        line = _strip(raw)
        words = line.split()
        if not words or words[0].upper() == "END":
            continue
        if len(words) < 7:
            raise ValueError(f"{path}: 輸送データの行は 名前 形 ε/k σ μ α Zrot: {line!r}")
        name = words[0].upper()
        if name not in out:
            out[name] = (int(_float(words[1], f"{name} の形")),) + tuple(_float(w, name) for w in words[2:7])
    return out


def _locate(table, x) -> int:
    """OpenSMOKEVector::LocateInSortedVector（1 始まり、x より小さい最後の要素の番号）。"""
    return sum(1 for v in table if x > v)


def _quad3(xs, ys, x):
    x1, x2, x3 = xs
    udx21 = 1.0 / (x2 - x1)
    dx31 = x3 - x1
    dx32 = x3 - x2
    dxx1 = x - x1
    dxx2 = x - x2
    udx321 = 1.0 / (dx31 * dx32)
    a1 = ys[0]
    a2 = (ys[1] - a1) * udx21
    a3 = (ys[2] - a1 - a2 * dx31) * udx321
    return a1 + dxx1 * (a2 + a3 * dxx2)


def _collision_integral(table, t, d, high_fit):
    """前処理器の Ω(1,1)* / Ω(2,2)*（表の 3 点 2 次補間、T* > 表の範囲は多項式）。"""
    ts = T_STAR
    if t > ts[35]:
        a, b, c, e = high_fit
        return a + t * (b + t * (c - t * e))
    it = 1 if t < ts[1] else _locate(ts, t)
    x = (ts[it - 1], ts[it], ts[it + 1])
    if abs(d) <= 1e-5:
        return _quad3(x, (table[it - 1][0], table[it][0], table[it + 1][0]), t)
    ds = DELTA_STAR
    if d < ds[1]:
        idx = 1
    elif d > ds[6]:
        idx = 6
    else:
        idx = _locate(ds, d)
    ys = [_quad3(x, (table[it - 1][c], table[it][c], table[it + 1][c]), t) for c in (idx - 1, idx, idx + 1)]
    return _quad3((ds[idx - 1], ds[idx], ds[idx + 1]), ys, d)


def omega11(t_star: float, delta_star: float) -> float:
    return _collision_integral(OMEGA11, max(t_star, 0.09), delta_star, (0.623, -0.136e-2, 0.346e-5, 0.343e-8))


def omega22(t_star: float, delta_star: float) -> float:
    if t_star < 0.09:
        t_star = 1.0  # 前処理器と同じ（警告を出して 1 にする）
    return _collision_integral(OMEGA22, t_star, delta_star, (0.703, -0.146e-2, 0.357e-5, 0.343e-8))


def _fullpiv_solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Eigen::FullPivLU::solve と同じ規則（完全ピボット、閾値 n·ε·|最大ピボット| 以下の
    ピボットは 0 と見なし、その変数を 0 にする）。"""
    n = A.shape[0]
    lu = np.array(A, dtype=float)
    rows = np.arange(n)
    cols = np.arange(n)
    max_pivot = 0.0
    nonzero = n
    for k in range(n):
        sub = np.abs(lu[k:, k:])
        flat = int(np.argmax(sub.T))  # 列優先で最初の最大
        c, r = divmod(flat, n - k)
        biggest = sub[r, c]
        if biggest == 0.0:
            nonzero = k
            break
        max_pivot = max(max_pivot, biggest)
        r += k
        c += k
        if r != k:
            lu[[k, r]] = lu[[r, k]]
            rows[[k, r]] = rows[[r, k]]
        if c != k:
            lu[:, [k, c]] = lu[:, [c, k]]
            cols[[k, c]] = cols[[c, k]]
        if k < n - 1:
            lu[k + 1:, k] /= lu[k, k]
            lu[k + 1:, k + 1:] -= np.outer(lu[k + 1:, k], lu[k, k + 1:])
    threshold = max_pivot * n * np.finfo(float).eps
    rank = int(sum(abs(lu[i, i]) > threshold for i in range(nonzero)))
    c = np.array(B, dtype=float)[rows]
    for i in range(n):  # 単位下三角
        c[i] -= lu[i, :i] @ c[:i]
    out = np.zeros_like(c)
    if rank == 0:
        return out
    for i in range(rank - 1, -1, -1):  # 上三角（先頭 rank × rank）
        c[i] = (c[i] - lu[i, i + 1:rank] @ c[i + 1:rank]) / lu[i, i]
    out[cols[:rank]] = c[:rank]
    return out


def fit_transport(names: list, mw: np.ndarray, thermo: list, data: list) -> TransportFits:
    """Lennard-Jones パラメータ → 前処理器と同じ当てはめ係数（TransportFits）。

    names, mw [kg/kmol], thermo（ThermoRecord）, data（read_transport の値）は同じ順。
    """
    n = len(names)
    shape = np.array([d[0] for d in data])
    eps_k = np.array([d[1] for d in data])  # ε/k [K]
    sigma = np.array([d[2] for d in data])  # [Å]
    mu = np.array([d[3] for d in data]) * 1e-6  # [√(Å³ erg)]
    alpha = np.array([d[4] for d in data])  # [Å³]
    zrot298 = np.array([d[5] for d in data])
    mu[mu < 1e-38] = 0.0
    boltz = K_BOLTZMANN * 1e7  # [erg/K]
    eps = boltz * eps_k
    mu_star = mu / np.sqrt(eps * sigma ** 3)

    def pair(j, k):
        e_jk = math.sqrt(eps_k[j] * eps_k[k])
        s_jk = 0.5 * (sigma[j] + sigma[k])
        if mu[j] == 0.0 and mu[k] != 0.0:
            xsi = 1.0 + 0.25 * (alpha[j] / sigma[j] ** 3) * mu_star[k] ** 2 * math.sqrt(eps[k] / eps[j])
            e_jk *= xsi * xsi
            s_jk *= xsi ** (-1.0 / 6.0)
        elif mu[k] == 0.0 and mu[j] != 0.0:
            xsi = 1.0 + 0.25 * (alpha[k] / sigma[k] ** 3) * mu_star[j] ** 2 * math.sqrt(eps[j] / eps[k])
            e_jk *= xsi * xsi
            s_jk *= xsi ** (-1.0 / 6.0)
        return e_jk, s_jk

    delta_jk = np.zeros((n, n))
    coeff_djk = np.zeros((n, n))
    for j in range(n):
        for k in range(n):
            e_jk, s_jk = pair(j, k)
            mu_jk_star = math.sqrt(mu[j] * mu[k]) / math.sqrt(e_jk * boltz * s_jk ** 3)
            delta_jk[j, k] = 0.5 * mu_jk_star ** 2
            m_jk = 2.0 * mw[j] * mw[k] / (mw[j] + mw[k])
            coeff_djk[j, k] = 2.6693e-7 / (math.sqrt(m_jk) * s_jk ** 2)
    coeff_dkk = 2.6693e-7 / (np.sqrt(mw) * sigma ** 2)
    coeff_eta = 26.693e-7 * np.sqrt(mw) / sigma ** 2
    zrota = 0.5 * math.pi ** 1.5
    zrotb = 2.0 + 0.25 * math.pi ** 2
    zrotc = math.pi ** 1.5
    two_pi = 2.0 / math.pi
    five_3r = 5.0 / (3.0 * R_J_MOL)
    aux298 = np.sqrt(eps_k / 298.0)
    f298 = 1.0 + aux298 * (zrota + aux298 * (zrotb + aux298 * zrotc))
    cv_trans = 1.5 * R_J_MOL
    cv_rot = np.where(shape == 0, 0.0, np.where(shape == 1, R_J_MOL, cv_trans))

    def viscosity(T):
        return np.array([coeff_eta[k] * math.sqrt(T) / omega22(T / eps_k[k], 0.0) for k in range(n)])

    def cp_mass(T):  # [J/(kg K)]（T > T_mid で高温側）
        out = np.zeros(n)
        for k, rec in enumerate(thermo):
            a = rec.high if T > rec.t_mid else rec.low
            out[k] = (a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])))) * R_J_MOL / (mw[k] * 1e-3)
        return out

    def conductivity(T, eta):
        cv = cp_mass(T) - R_J_KMOL / mw
        aux = np.sqrt(eps_k / T)
        f_t = 1.0 + aux * (zrota + aux * (zrotb + aux * zrotc))
        zrot = zrot298 * f298 / f_t
        cv_vib = cv * mw * 1e-3 - cv_trans - cv_rot
        rho = 100.0 / (R_J_MOL * T) * mw
        dkk = np.array([coeff_dkk[k] * T ** 1.5 / omega11(T / eps_k[k], 0.0) for k in range(n)])
        f_vib = rho * dkk / eta
        A = 2.5 - f_vib
        B = zrot + two_pi * (five_3r * cv_rot + f_vib)
        f_trans = 2.5 * (1.0 - two_pi * cv_rot / cv_trans * A / B)
        f_rot = f_vib * (1.0 + two_pi * A / B)
        lam = np.where(shape == 0, eta / mw * (f_trans * cv_trans),
                       eta / mw * (f_trans * cv_trans + f_rot * cv_rot + f_vib * cv_vib))
        return lam * 1000.0

    def binary(T):
        out = np.zeros((n, n))
        tp = T ** 1.5
        for j in range(n):
            for k in range(j + 1, n):
                t_star = T / math.sqrt(eps_k[j] * eps_k[k])
                out[j, k] = out[k, j] = coeff_djk[j, k] * tp / omega11(t_star, delta_jk[j, k])
            out[j, j] = coeff_dkk[j] * tp / omega11(T / eps_k[j], 0.0)
        return out

    td = [k for k in range(n) if mw[k] <= MAX_MW_THERMAL_DIFFUSION_RATIOS]

    def teta(T):
        out = np.zeros((len(td), n))
        for i, k in enumerate(td):
            for j in range(n):
                e_kj, _ = pair(k, j)
                x = math.log(T / e_kj)
                powers = [x ** p for p in range(7)]
                a = sum(c * p for c, p in zip(FIT_ASTAR, powers))
                b = sum(c * p for c, p in zip(FIT_BSTAR, powers))
                c_ = sum(c * p for c, p in zip(FIT_CSTAR, powers))
                out[i, j] = (7.5 * (2.0 * a + 5.0) * (6.0 * c_ - 5.0) / (a * (16.0 * a - 12.0 * b + 55.0))
                             * (mw[k] - mw[j]) / (mw[k] + mw[j]))
        return out

    n_points = 10
    for attempt in range(5):
        t_min, t_max = 300.0, 3600.0 - 200.0 * attempt
        dT = (t_max - t_min) / (n_points - 1)
        temps = []
        T = t_min
        for _ in range(n_points):
            temps.append(T)
            T += dT
        X = np.array([[1.0, lt, lt * lt, lt * lt * lt] for lt in (math.log(T) for T in temps)])
        XTX = X.T @ X
        etas = np.array([viscosity(T) for T in temps])
        eta_fit = _fullpiv_solve(XTX, X.T @ np.log(etas))
        lam_fit = _fullpiv_solve(XTX, X.T @ np.log(np.array([conductivity(T, e) for T, e in zip(temps, etas)])))
        D = np.array([binary(T) for T in temps])  # (points, n, n)
        gamma = np.zeros((n, n, 4))
        for j in range(n):
            gamma[j] = _fullpiv_solve(XTX, X.T @ np.log(D[:, j, :])).T
        Xt = np.array([[1.0, T, T * T, T * T * T] for T in temps])
        th = np.array([teta(T) for T in temps]).reshape(n_points, -1)
        teta_fit = _fullpiv_solve(Xt.T @ Xt, Xt.T @ th) if td else np.zeros((4, 0))
        if all(np.isfinite(a).all() for a in (eta_fit, lam_fit, gamma, teta_fit)):
            break
    else:
        raise ValueError("輸送物性の当てはめに失敗した（輸送データを確認すること）")
    for j in range(n):
        gamma[j, j] = 0.0
    teta_arr = teta_fit.T.reshape(len(td), n, 4)
    lj = np.stack([mw / N_AVOGADRO_KMOL, sigma * 1e-10, eps_k], axis=1)
    return TransportFits(
        mw=torch.as_tensor(np.asarray(mw, dtype=float)), eta=torch.as_tensor(eta_fit.T.copy()),
        lam=torch.as_tensor(lam_fit.T.copy()), gamma=torch.as_tensor(gamma),
        teta=torch.as_tensor(teta_arr.copy()), teta_species=torch.as_tensor(np.array(td, dtype=np.int64)),
        lennard_jones=lj,
    )


# ----------------------------------------------------------------------------
# 組み立て
# ----------------------------------------------------------------------------

UBI_TYPE_NAMES = {"ADS": "adsorption", "DES": "desorption", "SUP": "surface"}


def _ubi_section(surf: dict, phase_name: str, gas_names: list, site_names: list) -> dict:
    """UBIQEP の反応を YAML の `opensmoke-ubiqep` 節の形にする。"""
    from .surface import UBI_TYPES

    spec = surf["ubiqep"]
    reactions = []
    for p in spec["pairs"]:
        f, rv = p["forward"], p["reverse"]
        sides = []
        for r, t in ((f, p["types"][0]), (rv, p["types"][1])):
            typ = UBI_TYPE_NAMES.get(t)
            if typ is None or typ not in UBI_TYPES:
                raise NotImplementedError(f"{r['name']}: UBI-QEP の型 {t!r} は未対応")
            side = {"equation": r["equation"], "A": r["A"], "b": r["b"], "sigma": r["sigma"], "type": typ}
            if any(abs(r["orders"][s] - r["reactants"].get(s, 0.0)) > 0 for s in r["orders"]):
                side["orders"] = r["orders"]
            sides.append(side)
        roles = _ubi_roles(p, gas_names)
        ads = [s for s in f["reactants"] if s in gas_names]
        if UBI_TYPES[sides[0]["type"]] == UBI_TYPES["adsorption"]:
            if len(ads) != 1:
                raise ValueError(f"{f['name']}: UBI-QEP の吸着反応は気相種 1 つ")
            sides[0]["adsorbing-species"] = ads[0]
        reactions.append({"class": p["class"], "roles": roles, "forward": sides[0], "reverse": sides[1]})
    return {"phase": phase_name, "reference-temperature": spec["reference-temperature"],
            "chemisorption-heats": spec["chemisorption-heats"], "reactions": reactions}


# クラスごとの役割（前処理器 ReactionPolicy_Surface_CHEMKIN の UBI-QEP の検査と同じ）：
# 反応物・生成物は書いた順、ラベルは UBIQEP 行の気相種。
# クラス 6 だけは、前処理器が XML に A* B* C* D* の順で書き、ソルバー（KineticsMap_Surface_CHEMKIN）が
# C* D* A* B* の順で読むので、ソルバーが実際に使う役割は反応物が C*・D*、生成物が A*・B* になる。
# 文献の交換反応の換算吸着熱には生成物の Q を使うので、この対応が必要。
_UBI_LAYOUT = {
    1: (("A", "Star"), ("AStar",), ()),
    2: (("A2", "Star"), ("AStar",), ("A",)),
    3: (("A2", "Star"), ("AStar",), ("A",)),
    4: (("AB", "Star"), ("AStar", "BStar"), ("A", "B")),
    5: (("ABStar", "Star"), ("AStar", "BStar"), ("A", "B", "AB")),
    6: (("CStar", "DStar"), ("AStar", "BStar"), ("A", "B", "C", "D")),
    7: (("CStar",), ("AStar", "BStar"), ("A", "B", "C")),
    8: (("CStar", "DStar"), ("AStar",), ("A", "C", "D")),
}


def _ubi_roles(p, gas_names) -> dict:
    """UBI-QEP の反応対 → {役割: 化学種名}。"""
    f = p["forward"]
    cls = p["class"]
    if cls not in _UBI_LAYOUT:
        raise ValueError(f"{f['name']}: UBI-QEP のクラス {cls} は 1〜8")
    reac_roles, prod_roles, label_roles = _UBI_LAYOUT[cls]
    reac, prod, labels = list(f["reactants"]), list(f["products"]), p["labels"]
    if len(reac) != len(reac_roles) or len(prod) != len(prod_roles):
        raise ValueError(f"{f['name']}: UBI-QEP のクラス {cls} の反応式の形でない")
    if len(labels) != len(label_roles):
        raise ValueError(f"{f['name']}: UBI-QEP のクラス {cls} のラベルは {len(label_roles)} 個")
    gas = _Names(gas_names)
    roles = dict(zip(reac_roles, reac)) | dict(zip(prod_roles, prod))
    for role, label in zip(label_roles, labels):
        name = gas.find(label)
        if name is None:
            raise ValueError(f"{f['name']}: UBI-QEP のラベル {label!r} が気相種にない")
        roles[role] = name
    return roles


def mechanism_from_chemkin(thermo, kinetics, surface=None, transport=None, source: str = ""):
    """CHEMKIN の 4 ファイル → Mechanism（前処理器の出力と同じ数値）。"""
    from .yamlio import mechanism_from_doc

    thermo_path, kin_path = Path(thermo), Path(kinetics)
    records = read_thermo(thermo_path)
    gas_species, gas_entries = read_gas_kinetics(kin_path, records)
    gas_records = [records[s.upper()] for s in gas_species]
    gas_elements = _element_order(gas_records)
    species_entries = [_species_entry(s, records[s.upper()]) for s in gas_species]
    doc = {
        "units": {"length": "m", "quantity": "kmol", "activation-energy": "K"},
        "phases": [{"name": "gas", "thermo": "ideal-gas", "elements": [{"opensmoke-elements": gas_elements}],
                    "species": list(gas_species), "kinetics": "gas" if gas_entries else "none",
                    "reactions": ["reactions"]}],
        "reactions": gas_entries,
    }
    all_elements = list(gas_elements)
    surf = None
    if surface is not None:
        surf = read_surface(Path(surface), gas_species, records)
        site_records = [records[s.upper()] for s in surf["species"]]
        for el in _element_order(gas_records + site_records):
            if el not in all_elements:
                all_elements.append(el)
        species_entries += [_species_entry(s, records[s.upper()], occ)
                            for s, occ in zip(surf["species"], surf["occupancy"])]
        phase = {"name": surf["name"], "thermo": "ideal-surface",
                 "elements": [{"opensmoke-elements": all_elements}], "species": list(surf["species"]),
                 "kinetics": "surface", "reactions": ["surface-reactions"],
                 "site-density": surf["sden"] * 10.0, "Motz-Wise": surf["motz"]}
        doc["phases"].append(phase)
        doc["surface-reactions"] = surf["reactions"]
        if "ubiqep" in surf:
            doc["opensmoke-ubiqep"] = _ubi_section(surf, surf["name"], list(gas_species), list(surf["species"]))
    doc["species"] = species_entries
    doc["opensmoke-elements"] = [{"symbol": el, "atomic-weight": atomic_weight(el)} for el in all_elements]
    mech = mechanism_from_doc(doc, source=source or str(kin_path.parent))
    mech.description = f"CHEMKIN: {kin_path.parent}"
    if transport is not None:
        tdata = read_transport(Path(transport))
        missing = [s for s in gas_species if s.upper() not in tdata]
        if missing:
            raise ValueError(f"{transport}: 輸送データがない化学種 {missing}")
        mw = mech.gas.mw.cpu().numpy().astype(float)
        mech.gas.transport = fit_transport(list(gas_species), mw, gas_records,
                                           [tdata[s.upper()] for s in gas_species])
    elif mech.gas.kinetics is None and surface is None:
        warnings.warn("輸送データなしで読み込んだ（流れの計算には Transport.tra が要る）", RuntimeWarning, stacklevel=2)
    return mech
