"""反応機構（気相 + 表面相）の入れ物と読み込み口。

```python
mech = Mechanism.from_opensmoke("tutorials/case/kinetic/kinetics")   # 上流の前処理済み XML
mech = Mechanism.from_yaml("mechanism.yaml")                         # Cantera 互換 YAML（UBI-QEP は拡張）
mech = mech.to(device="cuda", dtype=torch.float64)
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .gas import GasMechanism, NasaThermo, TransportFits, parse_gas_kinetics
from .surface import SurfaceMechanism, parse_surface
from .xmlio import read_xml


def _format_coefficient(v: float) -> str:
    if abs(v - 1.0) < 1e-12:
        return ""
    if abs(v - round(v)) < 1e-12:
        return f"{round(v)} "
    return f"{v:g} "


def reaction_equation(names: list, nu_reac: np.ndarray, nu_prod: np.ndarray, reversible: bool) -> str:
    """化学量論から反応式の文字列を作る（YAML・要約用）。"""
    lhs = " + ".join(f"{_format_coefficient(nu_reac[i])}{names[i]}" for i in np.nonzero(nu_reac)[0])
    rhs = " + ".join(f"{_format_coefficient(nu_prod[i])}{names[i]}" for i in np.nonzero(nu_prod)[0])
    return f"{lhs} {'<=>' if reversible else '=>'} {rhs}"


@dataclass
class Mechanism:
    gas: GasMechanism
    surface: SurfaceMechanism | None = None
    description: str = ""
    source: str = ""

    # --- 読み込み -----------------------------------------------------------
    @classmethod
    def from_opensmoke(cls, folder: str | Path) -> Mechanism:
        """OpenSMOKE++（catalyticFoam_CHEMKINPreProcessor）の出力フォルダを読む。"""
        folder = Path(folder)
        root = read_xml(folder / "kinetics.xml")
        gas = _parse_gas(root)
        surface = None
        surf_file = folder / "kinetics.surface.xml"
        if surf_file.exists():
            surface = parse_surface(read_xml(surf_file))
            if surface.gas_species_names != gas.species_names:
                raise ValueError("kinetics.xml と kinetics.surface.xml の気相化学種が一致しない")
            names_all = surface.gas_species_names + surface.site_species_names
            st = surface.kinetics.stoich
            surface.reaction_equations = [
                reaction_equation(names_all, st.nu_reactants[:, j], st.nu_products[:, j],
                                  bool(surface.kinetics.reversible[j]))
                for j in range(st.n_reactions)
            ]
        return cls(gas=gas, surface=surface, description=f"OpenSMOKE++ XML: {folder}", source=str(folder))

    @classmethod
    def from_chemkin(cls, thermo: str | Path, kinetics: str | Path, surface: str | Path | None = None,
                     transport: str | Path | None = None) -> Mechanism:
        """CHEMKIN 形式のファイル（Thermo.tdc・Kinetics.kin・Surface.sur・Transport.tra）を直接読む。

        C++ の前処理器（catalyticFoam_CHEMKINPreProcessor）と同じ規則で、同じ数値の機構を作る
        （輸送物性は Lennard-Jones パラメータから当てはめる）。対応する書式は `pyopensmoke.chemkin`。
        """
        from .chemkin import mechanism_from_chemkin

        return mechanism_from_chemkin(thermo, kinetics, surface=surface, transport=transport)

    @classmethod
    def from_input_dic(cls, path: str | Path) -> Mechanism:
        """前処理器の入力辞書（kinetic/input.dic）が指す CHEMKIN ファイルを読む。"""
        from .chemkin import mechanism_from_chemkin, read_input_dic

        files = read_input_dic(path)
        return mechanism_from_chemkin(files.thermo, files.kinetics, surface=files.surface, transport=files.transport,
                                      source=str(Path(path)))

    @classmethod
    def from_yaml(cls, path: str | Path, gas_phase: str | None = None, surface_phase: str | None = None) -> Mechanism:
        """Cantera 互換 YAML を読む。相が複数あるときは gas_phase / surface_phase で名前を選ぶ。"""
        from .yamlio import mechanism_from_yaml

        return mechanism_from_yaml(path, gas_phase=gas_phase, surface_phase=surface_phase)

    def to_yaml(self, path: str | Path) -> None:
        from .yamlio import mechanism_to_yaml

        mechanism_to_yaml(self, path)

    # --- デバイス -----------------------------------------------------------
    def to(self, device=None, dtype=None) -> Mechanism:
        return Mechanism(
            gas=self.gas.to(device, dtype),
            surface=None if self.surface is None else self.surface.to(device, dtype),
            description=self.description,
            source=self.source,
        )

    # --- 情報 ---------------------------------------------------------------
    def summary(self) -> str:
        """化学種数・反応数などの要約を文字列で返す（print もする）。"""
        g = self.gas
        n_gas_r = 0 if g.kinetics is None else g.kinetics.n_reactions
        lines = [
            f"Mechanism: {self.description}",
            f"  gas species        : {g.n_species}",
            f"  gas reactions      : {n_gas_r}",
            f"  transport data     : {'yes' if g.transport is not None else 'no'}",
        ]
        if self.surface is not None:
            s = self.surface
            lines += [
                f"  surface material   : {s.material_name} ({s.kinetics.kind})",
                (f"  site phases        : {', '.join(s.phase_names)}"
                 f" (Γ0 = {', '.join(f'{v:.4g}' for v in s.site_density.tolist())} kmol/m²)"),
                f"  site species       : {s.n_site}",
                f"  surface reactions  : {s.kinetics.n_reactions}",
            ]
        text = "\n".join(lines)
        print(text)
        return text

    def validate(self) -> list:
        """反応ごとの元素収支・サイト収支などを調べ、問題の一覧（文字列）を返す。空なら問題なし。"""
        from .validation import validate_mechanism

        return validate_mechanism(self)

    def reaction_rates(self, state, *, phase="both") -> list[dict]:
        """1 状態の素反応速度を機構順に返す。phase は "gas", "surface", "both"。

        state は T [K], p [Pa], 気相モル分率 X、表面反応を評価するときはサイト被覆率 z を持つ辞書。
        X と z は機構順の 1 次元配列か、種名をキーにした辞書（省略種は 0）。各相の分率の和は 1。
        サイト相ごとの密度 Gamma [kmol/m²] も配列または相名の辞書で指定でき、既定は機構の基準値。

        各行は phase（反応の相）, index（相内で 0 始まり）, equation, forward, reverse, net, unit。
        速度は気相で kmol/(m³·s)、表面で kmol/(m²·s)。net は式の向きに正。UBI-QEP の正逆対は
        元の不可逆反応 2 行で表す。数値は Python の float。バッチや微分には gas / surface の
        directional_reaction_rates を使う。

        例: `mech.reaction_rates({"T": 900, "p": 101325, "X": {"H2": 0.6, "O2": 0.4}}, phase="gas")`。
        """
        from .reaction_rates import reaction_rates

        return reaction_rates(self, state, phase=phase)

    def rop(self, species, state, *, phase="both") -> list[dict]:
        """指定種が反応物または生成物に現れる反応の寄与を返す。state と phase は reaction_rates と共通。

        種名が両相にある場合は ("gas", 種名) または ("surface", 種名) で選ぶ。
        各行の phase, index, equation, unit に加え、nu は生成物係数 − 反応物係数、
        contribution は nu × net（生成は正、消費は負）。fraction は同じ反応相の正の寄与の総和で
        contribution を割った符号付きの割合。総生成が 0 の相では None。例: `mech.rop("H2O", state)`。
        """
        from .reaction_rates import rop

        return rop(self, species, state, phase=phase)

    def plot_rop(self, species, state, *, phase="both", top_n=10, save=None):
        """|contribution| 上位 top_n 件の非ゼロ寄与を相ごとに独立した横棒で描き、Figure を返す。

        save に .png や .svg のパスを指定できる。例: `mech.plot_rop("H2O", state, top_n=5)`。
        """
        from .reaction_network import plot_rop

        return plot_rop(self, species, state, phase=phase, top_n=top_n, save=save)

    def reaction_network(self, *, phase="both", element=None, state=None, threshold=0.0):
        """化学種と素反応をノードとする NetworkX DiGraph を返す。phase は反応の相を選ぶ。

        element は元素組成で種を選び、それらに接続する反応と辺を残す（元素記号の大文字小文字は不問）。
        辺は記載の反応式の向き。反応式は全体を保持し、原子の移動先は割り当てない。
        state は reaction_rates と共通。threshold (0–1) は元素選択後の各反応相の最大 |net| に
        対する割合。正の閾値では状態を要し、閾値未満の反応、フラックスが全て 0 の相の反応、
        孤立種を除く。0 では不活性種・停止反応を含む。例: `mech.reaction_network(element="O")`。
        """
        from .reaction_network import reaction_network

        return reaction_network(self, phase=phase, element=element, state=state, threshold=threshold)

    def plot_network(self, *, phase="both", element=None, state=None, threshold=0.0, save=None):
        """reaction_network と同じ選択で (Matplotlib Figure, NetworkX DiGraph) を返す。

        状態があると矢印は正味の流れを向き、太さは各相の最大 |net| を基準に線形に増す。
        G1/S1 等は相内の反応番号（表示は 1 始まり）。例: `mech.plot_network(element="H", save="H.svg")`。
        """
        from .reaction_network import plot_network

        return plot_network(self, phase=phase, element=element, state=state, threshold=threshold, save=save)


def _parse_gas(root) -> GasMechanism:
    elements = root.child("NamesOfElements").text.split()
    n = int(root.child("NumberOfSpecies").text.split()[0])
    names = root.child("NamesOfSpecies").text.split()
    comp = np.array(root.child("AtomicComposition").text.split(), dtype=float).reshape(n, len(elements))
    thermo_node = root.child("Thermodynamics")
    if thermo_node.attrs.get("type") != "NASA":
        raise NotImplementedError(f"熱力学データの型 {thermo_node.attrs}")
    nasa = np.array(thermo_node.child("NASA-coefficients").text.split(), dtype=float).reshape(n, 18)
    thermo = NasaThermo.from_opensmoke_coefficients(nasa)
    transport = None
    tr = root.find("Transport")
    if tr is not None:
        if tr.attrs.get("type") != "CHEMKIN":
            raise NotImplementedError(f"unsupported Transport {tr.attrs}")
        lj = root.find("Lennard-Jones")
        vm = root.find("ViscosityModel")
        transport = TransportFits.from_opensmoke_text(
            tr.text, n, None if lj is None else lj.text,
            viscosity_model=vm.text.strip() if vm is not None else "Wilke",
        )
    kinetics = None
    if root.find("Kinetics") is not None:
        kinetics = parse_gas_kinetics(root, n)
    gas = GasMechanism(
        species_names=names, element_names=elements, composition=comp,
        mw=torch.as_tensor(nasa[:, 17]), thermo=thermo, transport=transport, kinetics=kinetics,
    )
    if kinetics is not None:
        st = kinetics.stoich
        gas.reaction_equations = [
            reaction_equation(names, st.nu_reactants[:, j], st.nu_products[:, j], bool(kinetics.reversible[j]))
            for j in range(st.n_reactions)
        ]
    return gas
