"""触媒ごとに異なる表面反応機構（複数触媒）の組み立て。

1 つの CFD 計算の気相は 1 つ（主機構の気相：化学種の並び・熱力学・輸送物性・気相反応）。触媒パッチごとに別の
表面機構を使うときは、「主機構の気相 ＋ その触媒の表面相」を 1 つの機構に組み直して、その触媒の反応器に使う。
組み直しは Cantera 互換 YAML の上で行う（pyopensmoke の表面機構は気相種の番号を多くの配列に持つので、
テンソルを並べ替えるより、名前で参照する YAML で組むほうが確実）。

触媒の機構の気相種は、主機構の気相種の部分集合であればよい（並びは問わない）。共通の気相種の分子量が
違えば（相対 1e-4 超）、別の化学種を同じ名前で呼んでいる恐れがあるので ValueError にする。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

__all__ = ["compose_mechanism", "load_catalyst_mechanism"]

# 表面反応の節（pyopensmoke.yamlio の書き出しと同じ名前）
_SURFACE_SECTIONS = ("surface-reactions", "opensmoke-ubiqep", "opensmoke-surface-reactions")


def load_catalyst_mechanism(spec):
    """Mechanism オブジェクトか、パス（Cantera 互換 YAML または OpenSMOKE 前処理済みフォルダ）を Mechanism に。"""
    from pyopensmoke import Mechanism

    if isinstance(spec, Mechanism):
        return spec
    from .config import load_mechanism

    return load_mechanism(Path(spec))


def compose_mechanism(main, catalyst):
    """主機構 ``main`` の気相と ``catalyst`` の表面相で、新しい Mechanism を作る（CPU・float64）。"""
    from pyopensmoke import Mechanism

    if catalyst is main:
        return main
    if catalyst.surface is None:
        raise ValueError("the catalyst mechanism has no surface phase")
    main_gas = list(main.gas.species_names)
    cat_gas = list(catalyst.gas.species_names)
    missing = [n for n in cat_gas if n not in main_gas]
    if missing:
        raise ValueError(f"gas species {missing} of the catalyst mechanism are not in the main mechanism's gas phase "
                         f"({main_gas}); add them to the main mechanism")
    mw_main = main.gas.mw.double().cpu()
    mw_cat = catalyst.gas.mw.double().cpu()
    for j, name in enumerate(cat_gas):
        a, b = float(mw_main[main_gas.index(name)]), float(mw_cat[j])
        if abs(a - b) > 1e-4 * a:
            raise ValueError(f"gas species {name!r} has molecular weight {b} in the catalyst mechanism but {a} in "
                             "the main mechanism")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        main.to("cpu").to_yaml(tmp / "main.yaml")
        catalyst.to("cpu").to_yaml(tmp / "catalyst.yaml")
        a = yaml.safe_load((tmp / "main.yaml").read_text())
        b = yaml.safe_load((tmp / "catalyst.yaml").read_text())
        if a.get("units") != b.get("units"):
            raise ValueError("internal error: YAML units differ between the two mechanisms")
        gas_a = next(ph for ph in a["phases"] if ph.get("thermo") == "ideal-gas")
        surf_b = [ph for ph in b["phases"] if ph.get("thermo") != "ideal-gas"]
        for ph in surf_b:
            ph["adjacent-phases"] = [gas_a["name"]]
            if ph["name"] == gas_a["name"]:
                raise ValueError(f"surface phase name {ph['name']!r} clashes with the gas phase name")
        surf_names = {n for ph in surf_b for n in ph["species"]}
        gas_names = set(gas_a["species"])
        doc = {k: v for k, v in a.items() if k not in _SURFACE_SECTIONS and k not in ("phases", "species")}
        doc["description"] = f"{a.get('description', '')} + surface of {b.get('description', '')}".strip()
        elements = list(a.get("opensmoke-elements", []))
        for e in b.get("opensmoke-elements", []):
            if e not in elements:
                elements.append(e)
        if elements:
            doc["opensmoke-elements"] = elements
        doc["phases"] = [gas_a] + surf_b
        doc["species"] = ([s for s in a["species"] if s["name"] in gas_names]
                          + [s for s in b["species"] if s["name"] in surf_names])
        for key in _SURFACE_SECTIONS:
            if key in b:
                doc[key] = b[key]
        path = tmp / "composed.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        return Mechanism.from_yaml(path)
