"""材料・電極反応・運転条件の既定値（openFuelCell2 run/SOFC と同じ値）。

値の出典（openFuelCell2 コミット 72e4415 の run/SOFC）：
- 電子の導電率：``constant/phiEA|phiEC/regionProperties``（多孔質は σ (1 − ε)、上流の ``porousSigma`` で catalyst no）
- イオンの導電率：``constant/phiI/regionProperties``
- 多孔質：``constant/{fuel,air}/porousZones``（Darcy 係数 d [1/m2]、空隙率）
- 拡散：``constant/{fuel,air}/diffusivityModel``（屈曲度、細孔径）
- 電極反応：``constant/{fuel,air}/electroChemicalProperties``
- 運転条件：``0.orig`` と README（973.15 K、燃料 0.34 m/s・H2 0.9（質量分率）、空気 2 m/s・O2 0.23、+8000 A/m2）

例題の反応速度・輸送の値は上流でも「例示」の値で、特定のセルに合わせたものではない。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

__all__ = ["CellProperties", "htpemec_properties", "htpemfc_properties", "hydrogen_pump_properties",
           "pemec_properties", "pemfc_properties", "pemfc_surface_properties", "properties_for", "soec_properties",
           "sofc_co_h2_properties", "sofc_properties", "sofc_surface_properties", "sofc_x_properties"]


@dataclass
class CellProperties:
    """セルの材料・反応・運転条件。辞書はゾーン名をキーにする。"""

    temperature: float = 973.15  # [K]
    # 出口の圧力 [Pa]：流体の領域 → 値（無ければ 1e5。上流 run/SOFC は両方 1e5、run/SOEC は空気だけ 101325）
    outlet_pressure: dict = field(default_factory=dict)
    # 電子の導電率：ゾーン → (固体の導電率 [S/m], 空隙率)。実効値は σ (1 − ε)
    electron_conductivity: dict = field(default_factory=dict)
    # イオンの導電率 [S/m]
    ion_conductivity: dict = field(default_factory=dict)
    # 多孔質（流体の領域ごと）：領域 → ゾーン → {porosity, darcy [1/m2], tortuosity, pore_diameter [m],
    # diffusion}。diffusion は "dustyGas"（既定、上流 run/SOFC）か "porousFSG"（上流 run/SOEC）
    porous: dict = field(default_factory=dict)
    # 電極反応：反応名 → ElectrodeReaction の引数
    reactions: dict = field(default_factory=dict)
    # 入口：流体の領域 → {velocity [m/s] または utilization, mass_fractions または mole_fractions}。
    # utilization は利用率（0 より大きく 1 以下）。species・electron_number と、必要なら current [A]・
    # current_fraction（電流の分担率、既定 1）を同じ辞書に指定。current を省くと定電流制御の目標値を使う。
    inlets: dict = field(default_factory=dict)
    # 電位の初期値 [V]
    initial_potential: dict = field(default_factory=dict)
    # 流体の初期値：領域 → {velocity [m/s]（入口の向き）, mass_fractions または mole_fractions}。省略時は速度 0、組成は入口と同じ
    initial_fluid: dict = field(default_factory=dict)
    # 気相の化学種（流体の領域 → 名前の並び。最後の化学種を残り（inert）として 1 − Σ で決める）
    species: dict = field(default_factory=dict)
    # 熱（``FuelCellSolver(thermal=True)`` で使う）：
    #   inlet_temperature：流体の領域 → 入口の温度 [K]（主メッシュの固定値）
    #   solid：ゾーン → {k [W/(m K)], rho [kg/m3], Cp [J/(kg K)]}（電解質・インターコネクト）
    #   porous：流体の領域 → ゾーン → {k, Cp}（多孔質の固体。熱伝導率は k (1 − ε) + κ_gas ε）
    #   secant：上流の thermalSecant（run/SOEC で真）
    #   fixed_temperature：主メッシュのパッチ → 固定の温度 [K]（上流 run/HTPEM* の interconnect0・1）
    #   relax：上流の T の緩和係数 1（対角優位化）を使うか（既定は真。run/HTPEMFC には無い）
    #   fluid_temperature：流体の領域の温度の入力（0.orig/<流体>/T）。``fluid_inlet_temperature="upstream"`` で入口に使う
    thermal: dict = field(default_factory=dict)
    # 重力加速度 [m/s2]（無ければ 0。上流 constant/g）
    gravity: tuple | None = None
    # 定電流の制御で 1 回に動かす集電体の電位の上限 [V]（上流 regionProperties の maxPhiStep。無指定の既定は 0.2）
    max_phi_step: float = 0.2
    # 流体の領域ごとの ``FluidRegion`` の引数（上流 system/<流体>/fvSchemes・fvSolution と境界条件）
    fluid_options: dict = field(default_factory=dict)
    # 面反応（ASR [Ω m²]、電子数、両極の j0 [A/m²]・量論・濃度依存）
    surface: dict = field(default_factory=dict)
    # 膜内の溶存水（hydrogenPump の初期含水量、電気浸透係数、固定イオン濃度、触媒層内の体積率）
    dissolved_water: dict = field(default_factory=dict)


def sofc_properties() -> CellProperties:
    """openFuelCell2 run/SOFC の値。"""
    return copy.deepcopy(CellProperties(
        electron_conductivity={
            "interconnect": (20000.0, 0.0),
            "anode": (8000.0, 0.7), "ampl": (8000.0, 0.4), "acl": (5000.0, 0.3),
            "cathode": (8000.0, 0.7), "cmpl": (8000.0, 0.4), "ccl": (5000.0, 0.3),
        },
        ion_conductivity={"acl": 15.0, "electrolyte": 15.0, "ccl": 15.0},
        porous={
            "fuel": {
                "anode": {"porosity": 0.7, "darcy": 1e11, "tortuosity": 1.15, "pore_diameter": 1.333333e-6},
                "ampl": {"porosity": 0.4, "darcy": 1e12, "tortuosity": 1.6, "pore_diameter": 1.333333e-6},
                "acl": {"porosity": 0.3, "darcy": 1e13, "tortuosity": 1.8, "pore_diameter": 1.333333e-6},
            },
            "air": {
                "cathode": {"porosity": 0.7, "darcy": 1e11, "tortuosity": 1.15, "pore_diameter": 16.5e-6},
                "cmpl": {"porosity": 0.4, "darcy": 1e12, "tortuosity": 1.6, "pore_diameter": 46e-6},
                "ccl": {"porosity": 0.3, "darcy": 1e13, "tortuosity": 1.83, "pore_diameter": 36e-6},
            },
        },
        reactions={
            "anode": {"fluid": "fuel", "electron": "phiEA", "ion": "phiI", "zone": "acl",
                      "stoich": {"H2": -1.0, "H2O": 1.0}, "n_e": 2.0, "reactants": {"H2": (1.0, 26.3)},
                      "j0": 1.0e9, "alpha": 0.5, "gamma": 1.5, "relax": 0.9},
            "cathode": {"fluid": "air", "electron": "phiEC", "ion": "phiI", "zone": "ccl",
                        "stoich": {"O2": -0.5}, "n_e": -2.0, "reactants": {"O2": (1.0, 5.4)},
                        "j0": 1.0e9, "alpha": 0.5, "gamma": 1.5, "relax": 0.9},
        },
        inlets={
            "fuel": {"velocity": 0.34, "mass_fractions": {"H2": 0.9, "H2O": 0.1}},
            "air": {"velocity": 2.0, "mass_fractions": {"O2": 0.23, "N2": 0.77}},
        },
        initial_potential={"phiEA": 0.0, "phiEC": 0.7, "phiI": 1.5},
        initial_fluid={"fuel": {"velocity": 0.0}, "air": {"velocity": 2.0}},
        max_phi_step=0.05,
        fluid_options={"fuel": {"relax_Y": {"H2": 0.9999}}, "air": {"relax_Y": {"O2": 0.999}}},
        species={"fuel": ["H2", "H2O"], "air": ["O2", "N2"]},
        thermal={
            # 上流 run/SOFC の 0.orig/T（入口 873.15 K）、constant/{interconnect,electrolyte}/thermophysicalProperties、
            # constant/{fuel,air}/porousZones の Cp・k
            "inlet_temperature": {"fuel": 873.15, "air": 873.15},
            "solid": {"interconnect": {"k": 20.0, "rho": 2700.0, "Cp": 1980.0},
                      "electrolyte": {"k": 0.95, "rho": 2000.0, "Cp": 833.0}},
            "porous": {
                "fuel": {"anode": {"k": 1.7, "Cp": 568.0}, "ampl": {"k": 1.0, "Cp": 3300.0},
                         "acl": {"k": 1.0, "Cp": 3300.0}},
                "air": {"cathode": {"k": 1.0, "Cp": 568.0}, "cmpl": {"k": 1.0, "Cp": 568.0},
                        "ccl": {"k": 1.0, "Cp": 568.0}},
            },
            "secant": False,
        },
    ))


def sofc_x_properties() -> CellProperties:
    """openFuelCell2 run/SOFC_X の平板 SOFC。初期・入口は同じモル分率で、入口の速度は利用率から決める。

    ``FuelCell.planar(properties=sofc_x_properties())`` で使う。材料・形状は SOFC と共通。
    上流の比較には ``solver(fluid_options={"inlet_species": "fixedValue"})`` を使い、非等温なら
    ``thermal_options={"fluid_inlet_temperature": "upstream", "reaction_entropy": "upstream"}`` も指定する。
    """
    p = sofc_properties()
    p.inlets = {
        "fuel": {"mole_fractions": {"H2": 0.9, "H2O": 0.1}, "species": "H2",
                 "utilization": 0.8, "electron_number": 2},
        "air": {"mole_fractions": {"O2": 0.21, "N2": 0.79}, "species": "O2",
                "utilization": 0.25, "electron_number": 4},
    }
    for reaction in p.reactions.values():
        reaction["relax"] = 1.0
    p.max_phi_step = 0.2
    for options in p.fluid_options.values():
        options.update(relax_U_boundary=True, relax_Y_boundary=True)
    p.fluid_options["air"]["Y_outlet"] = "zeroGradient"
    return p


def sofc_surface_properties() -> CellProperties:
    """上流 run/SOFC_surface。輸送は SOFC と共通。電位降下は面積抵抗と両極の過電圧で表す。"""
    p = sofc_properties()
    p.electron_conductivity.clear()
    p.ion_conductivity.clear()
    p.initial_potential.clear()
    p.reactions.clear()
    p.surface = {
        "asr": 3e-6, "electrons": 2,
        "fuel": {"j0": 20000.0, "electrons": 2, "stoich": {"H2": -1.0, "H2O": 1.0},
                 "reactants": {"H2": (1.0, 26.3)}},
        "air": {"j0": 20000.0, "electrons": 2, "stoich": {"O2": -0.5},
                "reactants": {"O2": (1.0, 5.4)}},
    }
    for options in p.fluid_options.values():
        options.update(relax_U_boundary=True, relax_Y_boundary=True)
    p.fluid_options["air"]["Y_outlet"] = "zeroGradient"
    return p


# SOFC_CO_H2 の燃料の入口速度 [m/s]（D31）。上流の 0.236 m/s では、対流で入る H2 + CO が 3 次元の目標電流 0.64 A の
# 約 53 %（0.338 A 相当）しかなく、上流は固定値の入口からの拡散流入で残りを補っていた（出口の H2・CO はほぼ 0）。
# run/SOFC の 0.34 m/s（0.64 A で H2 の利用率 約 0.8）と上流 SOFC_X の utilization 0.8 にそろえ、3 次元で H2 + CO の
# 利用率が約 0.8（973.15 K、1 bar）になる速度にする。2 次元は集電面積が半分なので約 0.4。
SOFC_CO_H2_FUEL_VELOCITY = 0.56
SOFC_CO_H2_UPSTREAM_FUEL_VELOCITY = 0.236  # 上流 run/SOFC_CO_H2 の 0.orig/fuel/U（比較用）


def sofc_co_h2_properties() -> CellProperties:
    """openFuelCell2 run/SOFC_CO_H2。燃料極の 2 反応は同じ電位を使い、電流・線形化の係数を足す。
    CO2 は残りの質量分率。水性ガスシフトは anode と acl だけ（上流の速度・輸送係数は例示値）。
    主メッシュの入口 873.15 K と流体の入力 973.15 K の扱いは SOFC と同じ。
    """
    p = sofc_properties()
    for zones in p.porous.values():
        for zone in zones.values():
            zone["diffusion"] = "porousFSG"
    p.species["fuel"] = ["H2", "H2O", "CO", "CO2"]
    p.inlets["fuel"] = {
        "velocity": SOFC_CO_H2_FUEL_VELOCITY,
        "mass_fractions": {"H2": 0.049733053099632, "H2O": 0.333326836924388,
                           "CO": 0.345509453940234, "CO2": 0.271430656035746},
    }
    p.inlets["air"]["velocity"] = p.initial_fluid["air"]["velocity"] = 6.0
    anode = p.reactions.pop("anode")
    p.reactions["hydrogenOxidation"] = dict(anode, reactants={"H2": (1.0, 5.0)}, j0=8e8)
    p.reactions["carbonMonoxideOxidation"] = dict(
        anode, stoich={"CO": -1.0, "CO2": 1.0}, reactants={"CO": (1.0, 2.5)}, j0=2e8)
    p.max_phi_step = 0.2
    # 入口の化学種は既定の totalFlux（D26・D31）。上流の比較（upstream_co_h2）だけ上流と同じ fixedValue。
    # fvSolution の "H2.*" は H2O にも適用。CO は緩和なし。
    p.fluid_options = {
        "fuel": {"relax_Y": {"H2": 0.9999, "H2O": 0.9999}, "diffusion_pressure": "p_rgh",
                 "relax_U_boundary": True, "relax_Y_boundary": True, "wgs_zones": ("anode", "acl")},
        "air": {"relax_Y": {"O2": 0.999}, "relax_U_boundary": True, "relax_Y_boundary": True,
                "Y_outlet": "zeroGradient"},
    }
    return p


def soec_properties() -> CellProperties:
    """openFuelCell2 run/SOEC の値（電解。燃料極で H2O + 2e⁻ → H2 + O²⁻、空気極で O²⁻ → 0.5 O2 + 2e⁻）。

    run/SOFC との違い：燃料の入口は水蒸気だけ（H2 0）で 0.5 m/s、空気の入口 0.5 m/s、反応の向きが逆、
    多孔質の拡散は ``porousFSG``（D = ε/τ / (1/D_FSG + 1/D_Knudsen)、Dusty Gas Model の面の補正なし）、
    電流 −8000 A/m2、空気極の電位の初期値 1.2 V、空気の出口の圧力 101325 Pa（燃料は 1e5 Pa）、
    熱は入口 973.15 K と thermalSecant。Butler–Volmer の濃度の項は上流と同じく H2・O2 を使う。
    """
    p = sofc_properties()
    for fluid in ("fuel", "air"):
        for z in p.porous[fluid].values():
            z["diffusion"] = "porousFSG"
    p.reactions["anode"].update(stoich={"H2": 1.0, "H2O": -1.0}, n_e=-2.0)
    p.reactions["cathode"].update(stoich={"O2": 0.5}, n_e=2.0)
    p.inlets = {
        "fuel": {"velocity": 0.5, "mass_fractions": {"H2": 0.0, "H2O": 1.0}},
        "air": {"velocity": 0.5, "mass_fractions": {"O2": 0.23, "N2": 0.77}},
    }
    p.initial_potential = {"phiEA": 0.0, "phiEC": 1.2, "phiI": 1.5}
    p.outlet_pressure = {"fuel": 1.0e5, "air": 101325.0}
    p.thermal["inlet_temperature"] = {"fuel": 973.15, "air": 973.15}
    p.thermal["secant"] = True
    p.initial_fluid = {"fuel": {"velocity": 0.5, "mass_fractions": {"H2": 0.1, "H2O": 0.9}},
                       "air": {"velocity": 0.0}}
    # run/SOEC の regionProperties は maxPhiStep を指定しない（上流の既定 0.2 V）。比較モード（upstream_soec）だけ 0.2 にし、
    # 既定は SOFC と同じ 0.05 のまま
    p.max_phi_step = 0.05
    # v2606 と同じく運動量の式で境界の対角も緩和する。燃料の拡散係数は p_rgh（上流 diffusivityModel の pName）
    p.fluid_options = {"fuel": {"relax_Y": {"H2": 0.9999}, "relax_U_boundary": True, "diffusion_pressure": "p_rgh"},
                       "air": {"relax_Y": {"O2": 0.999}, "relax_U_boundary": True}}
    return p


def htpemec_properties() -> CellProperties:
    """openFuelCell2 run/HTPEMEC の値（高温 PEM の水蒸気電解、443.15 K。酸素極で H2O → 2H⁺ + 0.5 O2 + 2e⁻、
    水素極で 2H⁺ + 2e⁻ → H2）。

    run/SOEC との違い：プロトン伝導（電解質の導電率 5 S/m、空気極で水蒸気を消費）、空気の化学種は O2・H2O、
    入口は燃料 0.1 m/s・H2 0.99、空気 0.5 m/s・H2O 1、反応の j0（燃料 1e8、空気 120）と緩和 1.0、重力 (0, 0, −9.8)、
    運動量の補間 limitedLinearV 1、空気の運動量の緩和 0.9、主メッシュの温度は interconnect0・1 を 443.15 K に固定、
    thermalSecant なし。運動量・化学種の式は v2606 と同じく境界の対角も含めて緩和する（化学種もそうしないと、上流の設定で
    残る周期 2 の振動の振幅が C++ 版と合わない）。多孔質・導電率（電子）・熱物性は run/SOFC と同じ。
    """
    p = soec_properties()
    p.temperature = 443.15
    p.ion_conductivity = {"acl": 5.0, "electrolyte": 5.0, "ccl": 5.0}
    p.reactions["anode"].update(stoich={"H2": 1.0}, n_e=-2.0, j0=1.0e8, relax=1.0)
    p.reactions["cathode"].update(stoich={"O2": 0.5, "H2O": -1.0}, n_e=2.0, j0=120.0, relax=1.0)
    p.species = {"fuel": ["H2", "H2O"], "air": ["O2", "H2O"]}
    p.inlets = {"fuel": {"velocity": 0.1, "mass_fractions": {"H2": 0.99, "H2O": 0.01}},
                "air": {"velocity": 0.5, "mass_fractions": {"O2": 0.0, "H2O": 1.0}}}
    p.initial_fluid = {"fuel": {"velocity": 0.01, "mass_fractions": {"H2": 0.99, "H2O": 0.01}},
                       "air": {"velocity": 0.5, "mass_fractions": {"O2": 0.1, "H2O": 0.9}}}
    p.initial_potential = {"phiEA": 0.0, "phiEC": 1.2, "phiI": 0.1}
    p.outlet_pressure = {"fuel": 1.0e5, "air": 101325.0}
    p.gravity = (0.0, 0.0, -9.8)
    p.max_phi_step = 0.2
    p.fluid_options = {
        "fuel": {"U_scheme": ("limitedLinearV", 1.0), "relax_U": 0.7, "relax_Y": {"H2": 0.9999},
                 "relax_U_boundary": True, "relax_Y_boundary": True, "diffusion_pressure": "p_rgh",
                 "Y_backflow": {"H2": 1.0}},
        "air": {"U_scheme": ("limitedLinearV", 1.0), "relax_U": 0.9, "relax_Y": {"O2": 0.999},
                "relax_U_boundary": True, "relax_Y_boundary": True, "Y_backflow": {"O2": 0.1}},
    }
    p.thermal["inlet_temperature"] = {"fuel": 443.15, "air": 443.15}
    p.thermal["fluid_temperature"] = {"fuel": 443.15, "air": 443.15}
    p.thermal["fixed_temperature"] = {"interconnect0": 443.15, "interconnect1": 443.15}
    p.thermal["secant"] = False
    p.thermal["relax"] = True
    return p


def htpemfc_properties() -> CellProperties:
    """openFuelCell2 run/HTPEMFC の値（高温 PEM の燃料電池、434.15 K）。

    run/HTPEMEC との違い：反応の向き（+8000 A/m2）、空気の化学種は O2・H2O・N2（残りは N2）、入口は燃料 0.5 m/s・
    H2 0.267・H2O 0.733、空気 0.57 m/s・O2 0.23・H2O 0.001（上流の入力は N2 0.77 で合計 1.001。残りの化学種を
    1 − ΣY とする上流の扱いと同じく N2 0.769）、燃料の運動量の補間 GammaV 0.2、燃料の化学種は緩和なし、空気の H2O を
    0.999 で緩和、空気の化学種の出口は勾配 0、主メッシュの温度は 434.15 K（壁と空気の入口）で T の緩和（対角優位化）なし。
    燃料の入口は 80 °C（353.15 K）。上流は流体の入力だけが 353.15 K で主メッシュの燃料の入口は 434.15 K と食い違うので、
    上流の README の「80 °C の燃料」に合わせて主メッシュの燃料の入口も 353.15 K にそろえる（D29）。等温の計算でも
    燃料の入口の面は 353.15 K（入口の密度だけが変わる）。
    """
    p = htpemec_properties()
    p.temperature = 434.15
    p.reactions["anode"].update(stoich={"H2": -1.0}, n_e=2.0)
    p.reactions["cathode"].update(stoich={"O2": -0.5, "H2O": 1.0}, n_e=-2.0)
    p.species = {"fuel": ["H2", "H2O"], "air": ["O2", "H2O", "N2"]}
    p.inlets = {"fuel": {"velocity": 0.5, "mass_fractions": {"H2": 0.267, "H2O": 0.733}},
                "air": {"velocity": 0.57, "mass_fractions": {"O2": 0.23, "H2O": 0.001, "N2": 0.769}}}
    p.initial_fluid = {"fuel": {"velocity": 0.0, "mass_fractions": {"H2": 0.267, "H2O": 0.733}},
                       "air": {"velocity": 0.0, "mass_fractions": {"O2": 0.23, "H2O": 0.001, "N2": 0.769}}}
    p.initial_potential = {"phiEA": 0.0, "phiEC": 0.7, "phiI": -0.3}
    p.outlet_pressure = {"fuel": 1.0e5, "air": 1.0e5}
    p.fluid_options = {
        "fuel": {"U_scheme": ("GammaV", 0.2), "relax_U": 0.7, "relax_Y": {}, "relax_U_boundary": True,
                 "relax_Y_boundary": True, "diffusion_pressure": "p_rgh", "T_inlet": 353.15},
        "air": {"U_scheme": ("limitedLinearV", 1.0), "relax_U": 0.9, "relax_Y": {"H2O": 0.999},
                "relax_U_boundary": True, "relax_Y_boundary": True, "Y_outlet": "zeroGradient"},
    }
    p.thermal["inlet_temperature"] = {"fuel": 353.15, "air": 434.15}
    p.thermal["fluid_temperature"] = {"fuel": 353.15, "air": 434.15}
    p.thermal["fixed_temperature"] = {"interconnect0": 434.15, "interconnect1": 434.15}
    p.thermal["relax"] = False
    return p


def hydrogen_pump_properties() -> CellProperties:
    """上流 run/hydrogenPump。air で H2 を酸化し、入口を閉じた fuel で H2 を発生させる。
    領域名・反応名は既存例題の位置に対応する。fuel の N2 は熱物性の化学種に含まれない。
    """
    p = htpemec_properties()
    p.temperature = 343.15
    p.ion_conductivity.clear()
    p.dissolved_water = {"initial": 1.5, "nd": 0.12, "rho_on_ew": 1964.0, "porosity": 0.3, "por_naf": 0.3}
    p.porous["fuel"]["anode"]["darcy"] = p.porous["air"]["cathode"]["darcy"] = 1e9
    p.reactions["cathode"].update(stoich={"H2": -1.0}, reactants={"H2": (1.0, 26.3)}, j0=1e8, alpha=0.7)
    p.species["air"] = ["H2", "H2O", "N2"]
    p.inlets = {"fuel": {"velocity": 0.0, "mass_fractions": {"H2": 0.1, "H2O": 0.9}},
                "air": {"velocity": 1.0, "mass_fractions": {"H2": 0.2, "H2O": 0.5, "N2": 0.3}}}
    p.initial_fluid = {"fuel": {"velocity": 0.0}, "air": {"velocity": 0.0}}
    p.initial_potential = {"phiEA": 0.0, "phiEC": 0.3, "phiI": -0.1}
    p.outlet_pressure["air"] = 1e5
    # 上流の inletOutlet は初期の体積流束（出口で 0）を見続ける。
    common = {"U_scheme": ("limitedLinearV", 1.0), "relax_U": 0.9, "relax_U_boundary": True,
              "relax_Y_boundary": True, "frozen_outlet": True}
    p.fluid_options = {
        "fuel": dict(common, relax_Y={"H2": 0.999}, inlet_species="zeroGradient",
                     diffusion_pressure="p_rgh", Y_backflow={"H2": 1.0}),
        "air": dict(common, relax_Y={"H2": 0.999, "H2O": 0.999}, inlet_species="fixedValue",
                    Y_outlet="zeroGradient"),
    }
    for key in ("inlet_temperature", "fluid_temperature", "fixed_temperature"):
        p.thermal[key] = dict.fromkeys(p.thermal[key], p.temperature)
    return p


def pemfc_properties() -> CellProperties:
    """上流 run/PEMFC。空気側に液水を生成する低温 PEM。空気の初期値は 3 種を正規化、
    固定入口は O2 と H2O の指定値を保って残りを N2 とする。イオン導電率は毎回 λ と温度から求める。
    """
    p = htpemfc_properties()
    p.temperature = 353.15
    # 初期値 (λ=1)。以降は膜の含水率に合わせて電気連成ごとに上書きする。
    sigma = 0.188 * math.exp(1268 * (1 / 303 - 1 / p.temperature))
    cl = sigma * (0.7 * 0.3) ** 1.5
    p.ion_conductivity = {"acl": cl, "electrolyte": sigma, "ccl": cl}
    p.initial_potential["phiI"] = -0.1
    p.inlets["fuel"]["velocity"] = 0.25
    p.inlets["air"] = {"velocity": 0.8, "mass_fractions": {"O2": 0.158, "H2O": 0.31, "N2": 0.532}}
    p.initial_fluid["air"]["mass_fractions"] = {k: v / 0.998 for k, v in
                                                (("O2", 0.158), ("H2O", 0.31), ("N2", 0.53))}
    p.fluid_options["fuel"].update(relax_U=0.9, relax_Y={"H2": 0.999}, inlet_species="fixedValue",
                                    frozen_outlet=True)
    p.fluid_options["air"].update(relax_U=0.7, relax_Y={"O2": 0.99, "H2O": 0.999}, inlet_species="fixedValue")
    for zone in p.thermal["porous"]["fuel"].values():
        zone.update(k=1.0, Cp=568.0)
    for key in ("inlet_temperature", "fluid_temperature", "fixed_temperature"):
        p.thermal[key] = dict.fromkeys(p.thermal[key], p.temperature)
    # 2 次元は集電板を省くため、流路外壁を同じ温度に保つ。
    p.thermal["fixed_temperature"].update(airWall=p.temperature, fuelWall=p.temperature)
    p.thermal["relax"] = True
    return p


def pemec_properties() -> CellProperties:
    """上流 run/PEMEC。液水を供給して酸素と水素を発生させる。領域名・電極名は燃料電池と共通。"""
    p = htpemec_properties()
    p.temperature = 313.15
    p.initial_potential["phiI"] = -0.1
    sigma = (0.514 * 20 - 0.326) * math.exp(1268 * (1 / 303 - 1 / p.temperature))
    cl = sigma * (0.7 * 0.3) ** 1.5
    p.ion_conductivity = {"acl": cl, "electrolyte": sigma, "ccl": cl}
    # 気相がない状態からも反応する。O2 は H2O の残りで閉じ、生成源は圧力式に渡す。
    p.reactions["anode"].update(gamma=0., reactants={"H2": (0., 26.3)})
    p.reactions["cathode"].update(gamma=0., reactants={"O2": (0., 5.4)})
    p.species["air"] = ["H2O", "O2"]
    p.inlets = {"fuel": {"velocity": 0., "mass_fractions": {"H2": 0.5857, "H2O": 0.4143}},
                "air": {"velocity": 0.01, "mass_fractions": {"H2O": 0.04234, "O2": 0.95766}}}
    p.initial_fluid = {"fuel": {"velocity": 0.}, "air": {"velocity": 0.01}}
    p.fluid_options["fuel"].update(relax_U=0.9, relax_Y={"H2": 0.999}, inlet_species="fixedValue",
                                    frozen_outlet=True, Y_backflow={})
    p.fluid_options["air"].update(relax_U=1., relax_Y={}, inlet_species="fixedValue", Y_backflow={})
    for key in ("inlet_temperature", "fluid_temperature", "fixed_temperature"):
        p.thermal[key] = dict.fromkeys(p.thermal[key], p.temperature)
    p.thermal["fixed_temperature"].update(airWall=p.temperature, fuelWall=p.temperature)
    return p


def pemfc_surface_properties() -> CellProperties:
    """上流 run/PEMFC_surface。触媒層の格子は輸送にだけ使い、生成水は空気側の液相に渡す。"""
    p = pemfc_properties()
    p.electron_conductivity.clear()
    p.ion_conductivity.clear()
    p.initial_potential.clear()
    p.reactions.clear()
    p.thermal["relax"] = False
    p.surface = {
        "asr": 1e-5, "electrons": 2,  # 接触抵抗 [Ω m²]。膜の抵抗は列ごとに加算。
        "fuel": {"j0": 2000., "electrons": 2, "stoich": {"H2": -1.}, "reactants": {"H2": (1., 26.3)}},
        "air": {"j0": 0.0024, "electrons": 2, "stoich": {"O2": -0.5}, "reactants": {"O2": (1., 5.4)}},
        "membrane": {"initial": 8., "relax": True, "rho_on_ew": 1964., "drag": 0.12, "diffusion_scale": 1.,
                     "gas_rate": 2e-6, "liquid_rate": 2e-6, "liquid_lambda": 15.8, "sorption_heat": 0.},
    }
    return p


_PROPERTIES = {"hydrogenPump": hydrogen_pump_properties,
               "SOFC": sofc_properties, "SOFC_surface": sofc_surface_properties, "SOFC_CO_H2": sofc_co_h2_properties,
               "SOEC": soec_properties, "HTPEMEC": htpemec_properties, "HTPEMFC": htpemfc_properties,
               "PEMFC": pemfc_properties, "PEMFC_surface": pemfc_surface_properties, "PEMEC": pemec_properties}


def properties_for(cell_type: str) -> CellProperties:
    """セルの種類（``"SOFC"``・``"SOFC_surface"``・``"SOFC_CO_H2"``・``"SOEC"``・``"HTPEMFC"``・``"HTPEMEC"``・
    ``"PEMFC"``・``"PEMFC_surface"``・``"PEMEC"``・``"hydrogenPump"``）の既定の材料・運転条件。"""
    return _PROPERTIES[cell_type]()
