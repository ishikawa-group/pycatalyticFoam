"""燃料電池ソルバー：電位・電極反応の連成（流れ・化学種は ``flow`` で解く）。

1 回の連成の反復（openFuelCell2 ``volumeCoupling::solve`` と同じ順）：
1. 各電極反応を、いまの電位とガスの状態で評価し（Nernst、Butler–Volmer、Newton 線形化）、電気の領域の
   湧き出し（j'、j_source）を組み立てる。
2. 最初の反復だけ流れと化学種を解き、以降は電気の領域だけを解き直す。
3. 電位の変化が ``coupling_tolerance`` [V] 未満なら打ち切る。

電気の領域の順は phiEA、phiEC、phiI（上流の regionProperties の並び）。各領域は反復の最初に評価した湧き出しで
解く（領域の間は Jacobi 型）。
"""

from __future__ import annotations

from pathlib import Path

import torch

from .electrochemistry import ElectrodeReaction
from .flow import FluidRegion
from .potential import ElectricRegion

__all__ = ["FuelCellSolver"]


class FuelCellSolver:
    """平板の燃料電池・電解セル（SOFC・SOFC_surface・SOFC_CO_H2・SOEC・HTPEMFC・HTPEMEC・PEMFC・PEMFC_surface・PEMEC・
    hydrogenPump）のソルバー。

    - ``voltage`` [V] を与えると定電位、``current_density`` [A/m2]（集電体の面積あたり、燃料電池で正）を与えると定電流。
      どちらも無ければ燃料電池は +8000 A/m2、電解は −8000 A/m2（openFuelCell2 の例題の値と符号）。
    - ``SOFC_surface`` は両極の面反応と面積抵抗から電圧を求める。電位場は作らず、各ステップで
      反応を 1 回更新する（``n_coupling``・``max_phi_step`` は使わない）。``surface.j`` は燃料側の面電流密度 [A/m²]。
    - ``"PEMFC_surface"`` は面反応と空気側二相流を連成する。膜だけの含水率は ``membrane.hydration``。
      比較用には ``upstream_pem`` を指定する。気液の界面熱を主メッシュに返すかは PEMFC と共通で、
      通常は真、上流比較では偽（``interface_heat`` で上書き可能）。
    - ``temperature`` [K]：等温の温度（既定は材料の値 973.15 K）。
    - ``outlet_pressure`` [Pa]：流体の出口の圧力（既定は材料の ``outlet_pressure``、無ければ 1e5 Pa）。
    - ``n_coupling``：1 ステップ（定常では 1 回の外側の反復）あたりの電気の連成の反復の上限（上流の nCouplingIter）。
    - ``max_phi_step``：定電流の制御で 1 回に動かす集電体の電位の上限 [V]（上流の maxPhiStep。既定は材料の値）。
    - ``linear_solver``：電位の線形方程式の解き方（``"auto"``・``"pcg"``・``"direct"``、``potential`` を参照）。
    - ``fluid_options``：``FluidRegion`` への引数（例：上流と同じ入口の扱いは ``{"inlet_species": "fixedValue"}``、
      圧力・化学種の線形方程式の解き方は ``p_solver``・``Y_solver``）。材料の ``fluid_options``（流体ごと）より優先する。
    - ``solve_flow``：偽なら流れと化学種を解かない（ガスの組成を初期値に止めて電気化学だけを解く）。
    - ``thermal``：真なら主メッシュの温度の式を解く（``thermal.ThermalModel``、上流の非等温の計算）。偽（既定）は等温。
      ``thermal_options`` はその引数（``fluid_inlet_temperature``、``secant``、``T_solver``）。
    - ``hydrogenPump``：既定は −8000 A/m²。``dissolved.water.internal`` が膜と触媒層の含水量 λ。
      直交格子の面電流から Joule 熱を求める。``thermal_options={"joule_heat": "upstream"}`` で上流のセル電流を使う。
      ``upstream_hpump`` に上流の分割前のケースを渡すと 4 分割の基準値・初期化・反応熱を再現する。
    - ``"PEMFC"``・``"PEMEC"`` は酸素極の気液二相を解く。``thermal=False`` は主メッシュ等温で、
      分散相（PEMFC は液水、PEMEC は気体）・界面の温度は更新する。
      ``membrane.hydration`` は膜と触媒層の含水率。``anode_sorption=True`` は燃料側の水蒸気も収着させる。
      既定は上流どおり空気極のみ。``upstream_pem`` に分割前の上流ケースを渡すと simple 4 分割の電位基準と
      初回の燃料・主メッシュ対流補間を使う。PEMEC では局所時間刻みの平滑化も 4 分割の順に CPU で行う。
      主メッシュへの相間熱の加算は通常有効、
      上流比較では無効。``interface_heat`` で変更できる。
    - ``upstream_soec``：上流 run/SOEC（simple 4 分割）の比較用。メッシュ生成後のケースのパス。
      初期組成・圧力・流束・逆流判定・電位の基準・初回の補間を上流に合わせる。入力メッシュだけを読む。
      入口の化学種、反応熱、電圧更新の上限も指定が無ければ上流の設定にする。
    - ``upstream_surface``：上流 run/SOFC_surface（simple 4 分割）の比較用。ケースのパスを渡すと
      初回の対流の補間・気体定数と Faraday 定数・初期圧力・入口の組成と温度を上流に合わせる。
    - ``"SOFC_CO_H2"`` の入口は他の例題と同じ ``totalFlux``（拡散で余分に入らない）。燃料は 0.56 m/s（3 次元で H2 + CO の
      利用率 約 0.8。上流の 0.236 m/s では対流の供給が目標電流に足りず、固定値の入口からの拡散で補っていた。D31）。
    - ``upstream_co_h2``：run/SOFC_CO_H2 の比較用。分割前のメッシュを含むケースのパス。
      初期圧力・流束・定数と電位の基準、初回の補間、熱の入口と反応熱を上流に合わせる。入口も上流どおり
      両方とも固定値、燃料は 0.236 m/s。
    - ``device``・``dtype``：計算する装置と精度。セルのメッシュと違えばセルを移す。
    - ``nonorth_correction``：ラプラシアンの非直交補正。``"auto"``（既定）は直交の格子（平板の格子は境界層メッシュも含めて
      すべて直交）では省き、``"always"`` は上流と同じく常に計算する（``regions.laplacian_scheme``。直交の格子の補正は丸め
      誤差だけで、省いても電圧の差は 1e-11 V 程度。1 ステップが 10〜17 % 速くなる）。流体・電位・熱と膜の溶存水のすべてに効く。
      上流の比較用の設定（``upstream_*``）はこれを切り替えないので、上流と同じ計算で比べるときは ``"always"`` も指定する。
    - ``reuse_fluid_properties``・``lazy_electric_flux``：結果を変えずに省く計算（既定は真）。前者は連成の 3 回目以降の
      反復で流体の物性の更新を省き、後者は電位の面の電流を使うとき（ステップの最後）にだけ作る。偽にすると上流と同じく
      毎回計算する（結果は同じ。試験で確かめる）。
    """

    def __init__(self, cell, *, voltage: float | None = None, current_density: float | None = None,
                 temperature: float | None = None, outlet_pressure: float | None = None, n_coupling: int = 12,
                 coupling_tolerance: float = 0.0, max_phi_step: float | None = None, linear_solver: str = "auto",
                 fluid_options: dict | None = None, solve_flow: bool = True, thermal: bool = False,
                 thermal_options: dict | None = None, upstream_soec: str | Path | None = None,
                 upstream_surface: str | Path | None = None, upstream_co_h2: str | Path | None = None,
                 upstream_hpump: str | Path | None = None,
                 device=None, dtype=None, reuse_fluid_properties: bool = True, lazy_electric_flux: bool = True,
                 nonorth_correction: str = "auto", upstream_pem: str | Path | None = None,
                 anode_sorption: bool = False, interface_heat: bool | None = None):
        if voltage is not None and current_density is not None:
            raise ValueError("give either voltage or current_density, not both")
        if (device is not None and torch.device(device) != cell.mesh.device) or (
                dtype is not None and dtype != cell.mesh.dtype):
            cell.to(device=device, dtype=dtype)  # セルのメッシュと部分メッシュを計算するデバイス・精度に移す
        self.cell = cell
        props = cell.properties
        mesh = cell.mesh
        self.device = mesh.device
        self.dtype = mesh.dtype
        pem_surface = cell.cell_type == "PEMFC_surface"
        surface = cell.cell_type == "SOFC_surface" or pem_surface
        pem = cell.cell_type in ("PEMFC", "PEMEC")
        pemec = cell.cell_type == "PEMEC"
        if anode_sorption and not pem:
            raise ValueError("anode_sorption requires PEMFC or PEMEC")
        if not (pem or pem_surface) and (upstream_pem is not None or interface_heat is not None):
            raise ValueError("upstream_pem and interface_heat require PEMFC, PEMEC or PEMFC_surface")
        if pem or pem_surface:
            self.interface_heat = (upstream_pem is None) if interface_heat is None else interface_heat
            from .pem import LiquidCathode, Membrane
            from .pemec import WaterContinuousAir
            from .two_phase import TwoPhaseAir

            air_class = WaterContinuousAir if pemec else TwoPhaseAir

            if upstream_pem is not None and mesh.n_dims != 3:
                raise ValueError("upstream_pem requires a 3D PEMFC, PEMEC or PEMFC_surface")
            thermal_options = {"reaction_entropy": "upstream", **(thermal_options or {})}
        if voltage is None and current_density is None:
            fuel_cells = ("SOFC", "SOFC_surface", "SOFC_CO_H2", "HTPEMFC", "PEMFC", "PEMFC_surface")
            current_density = 8000.0 if cell.cell_type in fuel_cells else -8000.0
        self.voltage = voltage
        self.current_density = current_density
        self.n_coupling = int(n_coupling)
        self.coupling_tolerance = float(coupling_tolerance)
        self.reuse_fluid_properties = bool(reuse_fluid_properties)
        if upstream_soec is not None:
            if cell.cell_type != "SOEC" or mesh.n_dims != 3:
                raise ValueError("upstream_soec requires a 3D SOEC")
            fluid_options = {"inlet_species": "fixedValue", **(fluid_options or {})}
            thermal_options = {"reaction_entropy": "upstream", **(thermal_options or {})}
        if upstream_surface is not None:
            if cell.cell_type != "SOFC_surface" or mesh.n_dims != 3:
                raise ValueError("upstream_surface requires a 3D SOFC_surface")
            fluid_options = {"inlet_species": "fixedValue", **(fluid_options or {})}
            thermal_options = {"fluid_inlet_temperature": "upstream", **(thermal_options or {})}
        if upstream_co_h2 is not None:
            if cell.cell_type != "SOFC_CO_H2" or mesh.n_dims != 3:
                raise ValueError("upstream_co_h2 requires a 3D SOFC_CO_H2")
            thermal_options = {"reaction_entropy": "upstream", "fluid_inlet_temperature": "upstream",
                               **(thermal_options or {})}
        if upstream_hpump is not None:
            if cell.cell_type != "hydrogenPump" or mesh.n_dims != 3:
                raise ValueError("upstream_hpump requires a 3D hydrogenPump")
            thermal_options = {"reaction_entropy": "upstream", **(thermal_options or {})}
        elif props.dissolved_water:
            thermal_options = {"joule_heat": "faces", **(thermal_options or {})}
        cases = (upstream_pem, upstream_co_h2, upstream_soec, upstream_surface, upstream_hpump)
        upstream_case = next((c for c in cases if c is not None), None)
        if max_phi_step is None:
            max_phi_step = 0.2 if upstream_soec is not None else props.max_phi_step
        self.max_phi_step = float(max_phi_step)
        self.T0 = float(temperature if temperature is not None else props.temperature)
        # 出口の圧力 [Pa]：引数を与えれば両方の流体に使い、無ければ材料の値（流体ごと、既定 1e5 Pa）
        self.p_out = {name: float(outlet_pressure if outlet_pressure is not None
                                  else props.outlet_pressure.get(name, 1.0e5)) for name in ("fuel", "air")}
        self.solve_flow = bool(solve_flow)
        regions = cell.regions
        two_d = cell.mesh.n_dims == 2

        # ---- 電気の領域
        self.dissolved = None
        if props.dissolved_water:
            if any("H2O" in rx["stoich"] for rx in props.reactions.values()):
                raise ValueError("membrane water exchange with reacting H2O is not supported")
            from .hpump import DissolvedWater

            self.dissolved = DissolvedWater(regions["phiI"], self.T0, parallel=upstream_hpump is not None,
                                            **props.dissolved_water)
        self.electric: dict[str, ElectricRegion] = {}
        collectors = {"phiEA": "phiEA_to_achannel" if two_d else "interconnect1",
                      "phiEC": "phiEC_to_cchannel" if two_d else "interconnect0"}
        electric_names = () if surface else ("phiEA", "phiEC", "phiI")
        for name in electric_names:
            r = regions[name]
            sigma = self._conductivity(r, ion=(name == "phiI"))
            phi0 = float(props.initial_potential.get(name, 0.0))
            collector = collectors.get(name)
            value = None
            if name == "phiEA":
                value = 0.0
            elif name == "phiEC" and voltage is not None:
                value = float(voltage)
            self.electric[name] = ElectricRegion(r, sigma, phi0, collector, value, solver=linear_solver,
                                                 nonorth_correction=nonorth_correction)
            self.electric[name].lazy_flux = bool(lazy_electric_flux)

        if upstream_case is not None and "phiI" in self.electric:  # 面反応（SOFC_surface）には電位の領域が無い
            from ._soec import reference_cells

            ion = self.electric["phiI"]
            ion.reference_cells = reference_cells(upstream_case, ion.mesh)

        # ---- 流体の領域（上流の regionProperties の順：air、fuel）
        self.fluids: dict[str, FluidRegion] = {}
        two_d_in = {"fuel": ("fuelInlet", "fuelOutlet"), "air": ("airInlet", "airOutlet")}
        for name in ("air", "fuel"):
            if name not in props.species:
                continue
            r = regions[name]
            inlet, outlet = two_d_in[name]
            fl = {**props.fluid_options.get(name, {}), **(fluid_options or {})}
            fl.setdefault("relax_Y", 0.999 if name == "air" else 0.9999)
            fl.setdefault("gravity", props.gravity)
            fl.setdefault("nonorth_correction", nonorth_correction)
            init = props.initial_fluid.get(name, {})
            fl.setdefault("U_init", float(init.get("velocity", 0.0)))
            if upstream_soec is not None:
                fl["upstream_soec"] = upstream_soec
                if name == "fuel":
                    # 0.orig/fuel/{H2,H2O} の 0.1 と 1.0 を multiComponentMixture が正規化する。
                    fl.setdefault("Y_init", {"H2": 0.1 / 1.1, "H2O": 1.0 / 1.1})
            if upstream_hpump is not None:
                fl["upstream_hpump"] = upstream_hpump
            if upstream_surface is not None:
                fl["upstream_surface"] = True
            feed = props.inlets[name]
            if upstream_co_h2 is not None:
                fl["upstream_co_h2"] = upstream_co_h2
                # 上流どおり両入口とも固定値、燃料は 0.236 m/s（通常の計算は totalFlux と 0.56 m/s。D31）
                fl.setdefault("inlet_species", "fixedValue")
                if name == "fuel":
                    from .materials import SOFC_CO_H2_UPSTREAM_FUEL_VELOCITY

                    feed = {**feed, "velocity": SOFC_CO_H2_UPSTREAM_FUEL_VELOCITY}
            if "mass_fractions" in init:
                fl.setdefault("Y_init", init["mass_fractions"])
            if "mole_fractions" in init:
                fl.setdefault("X_init", init["mole_fractions"])
            if "utilization" in props.inlets[name] and current_density is not None:
                fl["collector_current"] = current_density * self.electric["phiEC"].collector_area
            if upstream_pem is not None and name == "air" and not pemec:
                # 上流の固定入口は O2・H2O・N2 が 0.158・0.31・0.53（合計 0.998）。
                # 物性だけは 3 種を正規化する。解く 2 種の固定値はそのまま。
                fl["inlet_nitrogen"] = 0.53
            if pemec and name == "air":
                fl["upstream_pem"] = upstream_pem
            fluid_cls = air_class if (pem or pem_surface) and name == "air" else FluidRegion
            self.fluids[name] = fluid_cls(name, r, props.species[name], props.porous.get(name, {}),
                                          feed, inlet_patch=inlet, outlet_patch=outlet,
                                          p_out=self.p_out[name], T=self.T0, **fl)
        self.gas_state = self.fluids  # 電極反応の評価で使う（Y・p・T・rho を持つ）

        # ---- 電極反応と、触媒セルの対応（流体 → 電子・イオンの部分メッシュ）
        self.reactions: dict[str, ElectrodeReaction] = {}
        self._links = {}
        for name, kw in props.reactions.items():
            reaction_cls = LiquidCathode if pem and name == "cathode" else ElectrodeReaction
            rx = reaction_cls(name=name, **kw)
            fluid = regions[rx.fluid]
            cells = fluid.mesh.cell_zones[rx.zone]
            main = fluid.sub.cell_map[cells]
            e = regions[rx.electron].sub.parent_to_sub[main]
            i = regions[rx.ion].sub.parent_to_sub[main]
            if bool((e < 0).any()) or bool((i < 0).any()):
                raise ValueError(f"catalyst zone {rx.zone} is not covered by regions {rx.electron} and {rx.ion}")
            self.reactions[name] = rx
            self._links[name] = (cells, e, i)
        self.thermal = None
        self.membrane = Membrane(self, upstream_pem, anode_sorption) if pem else None
        self.surface = None
        if pem_surface:
            from .pem_surface import PemSurface

            self.surface = PemSurface(self, upstream_pem, nonorth_correction)
            self.membrane = self.surface.membrane
        elif surface:
            from .surface import SurfaceReaction

            self.surface = SurfaceReaction(self, upstream_surface)
        self.history: list[dict] = []
        if thermal:
            from .thermal import ThermalModel

            self.thermal = ThermalModel(self, **{"nonorth_correction": nonorth_correction, **(thermal_options or {})})
            if upstream_case is not None:
                from ._soec import InitialConvection

                self.thermal.initial_convection = InitialConvection(upstream_case, self.thermal.T)

    # ------------------------------------------------------------------ 材料
    def _conductivity(self, region, ion: bool) -> torch.Tensor:
        if ion and self.dissolved is not None:
            return self.dissolved.conductivity()
        props = self.cell.properties
        mesh = region.mesh
        sigma = torch.zeros(mesh.n_cells, dtype=mesh.dtype, device=mesh.device)
        covered = torch.zeros(mesh.n_cells, dtype=torch.bool, device=mesh.device)
        for zone, cells in mesh.cell_zones.items():
            if ion:
                if zone not in props.ion_conductivity:
                    continue
                value = float(props.ion_conductivity[zone])
            else:
                if zone not in props.electron_conductivity:
                    continue
                s, eps = props.electron_conductivity[zone]
                value = float(s) * (1.0 - float(eps))
            sigma[cells] = value
            covered[cells] = True
        if not bool(covered.all()):
            raise ValueError(f"region {region.name}: conductivity missing for some cell zones")
        return sigma

    # ------------------------------------------------------------------ 電気化学
    def update_reactions(self) -> None:
        """電極反応を評価して、電気の領域の湧き出しを組み立て直す（上流の correct()）。"""
        if self.surface is not None:
            self.surface.correct(self)
            return
        if self.membrane is not None:
            self.membrane.correct(self)
        for er in self.electric.values():
            er.reset_sources()
        for fl in self.fluids.values():
            if fl.wgs_cells is not None:
                fl.update_chemistry()
        for name, rx in self.reactions.items():
            cells, e, i = self._links[name]
            st = self.fluids[rx.fluid]
            phi_e = self.electric[rx.electron].phi.internal[e]
            phi_i = self.electric[rx.ion].phi.internal[i]
            gas_fraction = st.alpha[cells] if self.membrane is not None and rx.fluid == "air" else None
            out = rx.evaluate(st.gas, phi_e, phi_i, st.p_thermo[cells], st.T[cells], st.Y[cells], st.rho[cells],
                              gas_fraction)
            self.electric[rx.electron].add_sources(e, out["S_e"], out["jprime"], out["jsource_e"])
            self.electric[rx.ion].add_sources(i, out["S_i"], out["jprime"], out["jsource_i"])
        if self.membrane is not None:
            self.membrane.update_liquid_source(self)

    def solve_electric(self) -> dict:
        """電気の領域を 1 回ずつ解く。返り値は集電体の値など。"""
        info = {}
        for name, er in self.electric.items():
            if name == "phiEC" and self.current_density is not None:
                info.update(er.solve_galvanostatic(self.current_density * er.collector_area, self.max_phi_step))
            elif name == "phiI" and self.dissolved is not None:
                self.dissolved.correct(er, self.thermal)
                er.solve()
                self.dissolved.solve(er, self.fluids["fuel"].gas.F)
            else:
                er.solve()
        if self.membrane is not None and self.surface is None:
            self.membrane.solve(self.electric["phiI"].last_flux, self.membrane.T, self.fluids["air"].gas.F)
        return info

    def species_sources(self, fluid: str) -> tuple[torch.Tensor, torch.Tensor]:
        """電極・体積反応の化学種の生成と気相の正味の質量源 [kg/(m³ s)]。水性ガスシフトは質量源に含めない。
        PEMFC_surface の生成液水は ``surface.electrodes["air"].liquid`` [kg/s]。
        PEMFC・PEMEC は気相のみを返す。液水の正味の生成は ``air.liquid_source``、相間移動は別に ``air.evaporation``。
        面反応では電極の寄与は 0（境界での生成 [kg/s] は ``surface.electrodes[fluid].production``）。"""
        S, mdot = self._electrode_sources(fluid)
        fl = self.fluids[fluid]
        if fl.wgs_source is not None:
            S[fl.wgs_cells] += fl.wgs_source
        return S, mdot

    def _electrode_sources(self, fluid: str) -> tuple[torch.Tensor, torch.Tensor]:
        """電極反応による化学種の生成 [kg/(m3 s)] (C, n) と気相の質量の増加 ṁ (C,)（最後に評価した j から）。"""
        st = self.fluids[fluid]
        S = torch.zeros(st.mesh.n_cells, st.n, dtype=st.mesh.dtype, device=st.mesh.device)
        for name, rx in self.reactions.items():
            if rx.fluid != fluid or rx.j is None:
                continue
            cells, _, _ = self._links[name]
            S[cells] = S[cells] + rx.species_rates(st.gas) * st.gas.W
        if self.membrane is not None and self.surface is None:
            self.membrane.route(self, fluid, S)
        return S, S.sum(-1)

    def coupling_step(self) -> dict:
        """1 回の擬似時間ステップ（上流の 1 ステップ）：最大 ``n_coupling`` 回の連成の反復。"""
        if self.surface is not None:
            return self.surface.step(self)
        if self.cell.cell_type == "PEMEC" and self.thermal is None:
            # 等温でも各ステップの先頭で主メッシュから液温を写し直す。
            self.fluids["air"].liquid_T.fill_(self.T0)
        change = float("nan")
        for it in range(self.n_coupling):
            before = {k: er.phi.internal.clone() for k, er in self.electric.items()}
            # 流体の物性・拡散係数・DGM の補正は流体の状態（T・Y・p・φ）だけで決まる。流体を解くのは最初の反復だけ
            # なので、更新が要るのは最初（前のステップの熱で T が変わる）と、流体を解いた直後の 2 回目だけ。3 回目
            # 以降は同じ入力で同じ値になるので省く（上流は毎回 correct() を呼ぶが、結果は変わらない）
            if not self.reuse_fluid_properties or it == 0 or (it == 1 and self.solve_flow):
                for fl in self.fluids.values():
                    if self.membrane is not None and fl is self.fluids["air"]:
                        fl.correct(interface_iterations=1)
                    else:
                        fl.correct()
            elif self.membrane is not None:
                # 界面の熱収支は前の界面温度に依存するので、物性を再利用しても反復を進める。
                self.fluids["air"].correct_interface()
            self.update_reactions()
            if it == 0 and self.solve_flow:
                for name, fl in self.fluids.items():
                    S, mdot = self._electrode_sources(name)
                    fl.solve(S, mdot)
            info = self.solve_electric()
            change = max(float((er.phi.internal - before[k]).abs().max()) for k, er in self.electric.items())
            if change < self.coupling_tolerance:
                break
        if self.cell.cell_type == "SOFC_CO_H2":
            # 上流の reactionResolvedCurrent は最後の電位で反応を再評価する。
            # 緩和した過電圧を次のステップへ引き継ぎ、発熱もこの電流で求める。
            if it == 0 and self.solve_flow:
                # 連成 1 回では、更新された組成から密度をまだ求めていない。
                for fl in self.fluids.values():
                    fl.correct()
            self.update_reactions()
        if self.membrane is not None and self.solve_flow:
            # 面運動量の oldTime は、次に主メッシュから温度を写す前の密度。
            air = self.fluids["air"]
            air._previous_rho = air.rho
        if self.thermal is not None:
            info.update(self.thermal.solve())  # 上流と同じく、連成のあとに温度を 1 回解く
        rec = self.report()
        rec.update(info)
        rec["potential_change"] = change
        self.history.append(rec)
        return rec

    def run(self, n_steps: int = 240, log_every: int = 0, callback=None, steady_tol: float | None = None,
            steady_window: int = 10) -> list[dict]:
        """擬似時間ステップを ``n_steps`` 回進める（上流の例題は 240 ステップ）。

        ``steady_tol`` を与えると、直近 ``steady_window`` ステップの電圧・電流密度・出口の質量分率（熱の連成があれば
        主メッシュの温度の最小・平均・最大も）の変化の幅が、それぞれの大きさに対して ``steady_tol`` 以下になった時点で
        止める（上流は止めない）。
        """
        import time

        keys = ("voltage", "current_density", "I_anode", "I_cathode", "Y_H2_out", "Y_O2_out", "T_mean", "T_max")
        t0 = time.perf_counter()
        start = len(self.history)
        for k in range(1, n_steps + 1):
            rec = self.coupling_step()
            rec["step"] = len(self.history)
            rec["wall_s"] = time.perf_counter() - t0
            steady = False
            if steady_tol is not None and len(self.history) - start >= steady_window:
                win = self.history[-steady_window:]
                steady = all(
                    max(r[q] for r in win) - min(r[q] for r in win) <= steady_tol * max(abs(rec[q]), 1e-30)
                    for q in ("voltage", "current_density", *[q for q in rec if q.startswith("Y_")],
                              *[q for q in ("T_min", "T_mean", "T_max") if q in rec]) if q in rec)
                rec["steady"] = steady
            if log_every and (k % log_every == 0 or k == 1 or k == n_steps or steady):
                print(f"step {rec['step']:4d} " + " ".join(f"{q}={rec[q]:.6g}" for q in keys if q in rec)
                      + f" wall={rec['wall_s']:.1f}s", flush=True)
            if callback is not None:
                callback(self, rec)
            if steady:
                break
        return self.history

    # ------------------------------------------------------------------ 結果
    def reaction_currents(self) -> dict[str, float]:
        """各電極の反応電流の積分 [A]（同じゾーンに複数の反応があれば反応ごと）。"""
        if self.surface is not None:
            return self.surface.currents()
        out = {}
        for name, rx in self.reactions.items():
            cells, _, _ = self._links[name]
            V = self.cell.regions[rx.fluid].mesh.V[cells]
            out[name] = float((rx.j * V).sum()) if rx.j is not None else 0.0
        return out

    def reaction_current_density(self, region: str) -> dict[str, torch.Tensor]:
        """各反応に由来する電流密度ベクトル [A/m²] と残り（unassigned）を求める。

        上流 electric::solveReactionCurrents の出力用補助問題。境界だけの応答を引く操作は
        同じ伝導率で集電面を 0 V として解くのと等価。閉じたイオン領域では各反応の体積平均を引く。
        電位と反応速度は更新しない。
        """
        from pyopenfoam import fvm
        from pyopenfoam.fields import make_field

        from .thermal import reconstruct

        er = self.electric[region]
        if er.last_flux is None:
            raise RuntimeError("solve electric potentials before resolving currents")
        mesh = er.mesh
        bcs = {} if er.collector is None else {er.collector: {"type": "fixedValue", "value": 0.0}}
        remaining = reconstruct(mesh, er.last_flux)
        result = {}
        for name, rx in self.reactions.items():
            if region not in (rx.electron, rx.ion):
                continue
            _, e, i = self._links[name]
            source = torch.zeros_like(er.S)
            sign = 1.0 if rx.n_e > 0 else -1.0
            if region == rx.electron:
                source[e] = -sign * rx.j
            else:
                source[i] = sign * rx.j
            if er.collector is None:
                source -= (source * mesh.V).sum() / mesh.V.sum()
            response = make_field("phiReactionResponse", mesh, 0.0, bcs)
            eq = -fvm.laplacian(er.sigma_f, response, er._sn) == source
            if er.collector is None:
                for cell in er.reference_cells.tolist():
                    eq.set_reference(cell, 0.0)
            eq.solve({"solver": "direct"})
            result[name] = reconstruct(mesh, eq.flux())
            remaining = remaining - result[name]
        result["unassigned"] = remaining
        return result

    def report(self) -> dict:
        if self.surface is not None:
            rec = self.surface.report()
        else:
            ec, ea = self.electric["phiEC"], self.electric["phiEA"]
            rec = {"voltage": ec.collector_value - ea.collector_value}
            if ec.last_flux is not None:
                I = ec.collector_current()
                rec["collector_current"] = I
                rec["current_density"] = I / ec.collector_area
        rec.update({f"I_{k}": v for k, v in self.reaction_currents().items()})
        if "I_hydrogenOxidation" in rec and "I_carbonMonoxideOxidation" in rec:
            rec["I_anode"] = rec["I_hydrogenOxidation"] + rec["I_carbonMonoxideOxidation"]
        for name, fl in self.fluids.items():
            Yo = fl.outlet_mean_mass_fractions()
            for k, sp in enumerate(fl.species):
                if self.dissolved is not None:
                    rec[f"Y_{sp}_{name}_out"] = float(Yo[k])
                elif k < fl.n - 1 or sp == "CO2" or (self.cell.cell_type == "PEMEC" and sp == "O2"):
                    rec[f"Y_{sp}_out"] = float(Yo[k])
            rec[f"U_{name}_out"] = fl.outlet_mean_velocity()
        if self.dissolved is not None:
            w = self.dissolved.water.internal
            rec.update(lambda_min=float(w.min()), lambda_max=float(w.max()), lambda_mean=float(w.mean()))
        if self.membrane is not None:
            air = self.fluids["air"]
            rec["lambda_mean"] = float(self.membrane.hydration.mean())
            rec["alpha_water_max"] = float(1 - air.alpha.min())
            rec["alpha_water_mean"] = float(((1 - air.alpha) @ air.mesh.V) / air.mesh.V.sum())
        if self.thermal is not None and self.thermal.last:
            rec.update({k: v for k, v in self.thermal.last.items() if k.startswith("T_") and k != "T_residual"})
        return rec

    def write_vtk(self, directory) -> list:
        """領域ごとに VTK（``<領域>.vtu``）を書く。返り値は書いたファイルのパス。

        - 電気の領域：電位 ``phi`` [V]、導電率 ``sigma`` [S/m]、電流の湧き出し ``S`` [A/m3]、電流密度 ``i`` [A/m2]
          （−σ∇φ）
        - 流体の領域：``U``、``p``、``rho``、質量分率 ``Y_<化学種>``、モル分率 ``X_<化学種>``、拡散係数
          ``D_<化学種>``、触媒層の反応電流 ``j`` [A/m3]・過電圧 ``eta`` [V]・平衡電位 ``E`` [V]
        - 面反応では燃料側の面に ``surfaceCurrent`` [A/m²]、``surfaceNernst`` [V]、``heat`` [W]（``surface.vtp``）
        - 主メッシュ（``main.vtu``）：材料ゾーンの番号 ``zone``（``cell.zone_ids`` の順）。熱の連成があれば温度 ``T`` [K]、
          発熱 ``Qdot`` [W/m3]、熱伝導率 ``k`` [W/(m K)]
        """
        from pathlib import Path

        from pyopenfoam import fvc
        from pyopenfoam.vtk import write_patch_vtp, write_vtu

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np_ = lambda t: t.detach().cpu().numpy()
        paths = []
        for name, er in self.electric.items():
            g = fvc.grad(er.phi, None).internal
            data = {"phi": np_(er.phi.internal), "sigma": np_(er.sigma), "S": np_(er.S),
                    "i": np_(-er.sigma[:, None] * g)}
            if name == "phiI" and self.dissolved is not None:
                data.update({"lambda": np_(self.dissolved.water.internal), "Dwm": np_(self.dissolved.D)})
            if self.membrane is not None and name == "phiI":
                data["lambda"] = np_(self.membrane.hydration)
                data["dmdt"] = np_(self.membrane.source)
            paths.append(write_vtu(d / f"{name}.vtu", er.mesh, data))
        if self.surface is not None and self.membrane is not None:
            data = {"lambda": np_(self.membrane.hydration)}
            if hasattr(self.membrane, "sigma"):
                data.update(membraneConductivity=np_(self.membrane.sigma), Dwm=np_(self.membrane.D))
            paths.append(write_vtu(d / "electrolyte.vtu", self.membrane.mesh, data))
        for name, fl in self.fluids.items():
            X = fl.X
            data = {"U": np_(fl.U.internal), "p": np_(fl.p.internal), "rho": np_(fl.rho)}
            if self.membrane is not None and name == "air":
                if self.cell.cell_type == "PEMEC":
                    data["T_air"] = np_(fl.T)
                data.update(alpha_water=np_(1 - fl.alpha), T_water=np_(fl.liquid_T),
                            T_interface=np_(fl.interface_T), U_water=np_(fl.water_velocity.internal))
            for k, sp in enumerate(fl.species):
                data[f"Y_{sp}"] = np_(fl.Y[:, k])
                data[f"X_{sp}"] = np_(X[:, k])
                if fl.D is not None:
                    data[f"D_{sp}"] = np_(fl.D[:, k])
            reactions = [rx for rx in self.reactions.values() if rx.fluid == name]
            volume_fields = ("j", "eta", "E") if self.surface is None else ()
            for key in volume_fields:
                total = torch.zeros_like(fl.T)
                for rx in reactions:
                    val = getattr(rx, key)
                    if val is None:
                        continue
                    cells = self._links[rx.name][0]
                    if len(reactions) > 1:
                        arr = torch.zeros_like(total)
                        arr[cells] = val
                        data[f"{key}.{rx.name}"] = np_(arr)
                    total[cells] += val
                # 共通の電位に対する反応電流だけが加算できる。
                if len(reactions) <= 1 or key == "j":
                    data[key] = np_(total)
            paths.append(write_vtu(d / f"{name}.vtu", fl.mesh, data))
        if self.surface is not None:
            rx = self.surface
            faces = {"surfaceCurrent": np_(rx.j), "surfaceNernst": np_(rx.E), "heat": np_(rx.heat)}
            paths.append(write_patch_vtp(d / "surface.vtp", self.fluids["fuel"].mesh, [rx.electrodes["fuel"].name],
                                         faces))
        m = self.cell.mesh
        zone = torch.full((m.n_cells,), -1.0, dtype=m.dtype, device=m.device)
        for k, (z, cells) in enumerate(m.cell_zones.items()):
            zone[cells] = float(k)
        main_fields = {"zone": np_(zone)}
        if self.thermal is not None:
            main_fields.update({"T": np_(self.thermal.T.internal), "Qdot": np_(self.thermal.Q), "k": np_(self.thermal.k)})
        paths.append(write_vtu(d / "main.vtu", m, main_fields))
        return paths
