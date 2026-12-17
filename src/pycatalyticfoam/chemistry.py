"""化学ステップ（演算子分割）：触媒壁隣接セルの不均一反応と、その他のセルの均一反応。

上流 ``catalystTopology.H``・``chemistryHeterogeneous_DI.H``・``chemistryHomogeneous_DI.H`` に対応。

- 触媒反応器：触媒パッチの面に接するセル。1 セルに複数の触媒面があれば面積を合計する。
  状態 [Y, 質量 m = ρV, Γ, z, T] を定圧（または定積）バッチ反応器として Δt 積分する。
  被覆率 z の初期値はそのセルの最初の触媒面の値を使い、積分後は全ての触媒面へ書き戻す。
- 均一反応：触媒反応器でないセルを定圧（定積）バッチ反応器として積分する。
  触媒反応器セルの均一反応は、不均一反応器の中で同時に解く（``homogeneousReactions`` が on のとき）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pyopenfoam.mesh import FvMesh

__all__ = ["CatalystGroup", "CatalystTopology", "build_catalyst_topology"]


@dataclass
class CatalystTopology:
    cells: torch.Tensor  # (Nr,) 触媒反応器セル番号（昇順）
    area: torch.Tensor  # (Nr,) 触媒面積の合計 [m²]（幾何面積。α を掛ける前）
    volume: torch.Tensor  # (Nr,) セル体積 [m³]
    first_face: torch.Tensor  # (Nr,) 被覆率の初期値を取る面（全面番号）
    faces: torch.Tensor  # (Nf,) 触媒面（全面番号）
    face_reactor: torch.Tensor  # (Nf,) 各触媒面が属する反応器番号
    face_patch: list[tuple[int, int, int]]  # (パッチ番号, パッチ内開始, 個数)：パッチごとの範囲
    non_catalytic_cells: torch.Tensor  # (Nc - Nr,)

    @property
    def n_reactors(self) -> int:
        return int(self.cells.numel())


def build_catalyst_topology(mesh: FvMesh, catalytic_walls: list[str]) -> CatalystTopology:
    faces = []
    for name in catalytic_walls:
        p = mesh.patch(name)
        faces.append(torch.arange(p.start, p.start + p.size, device=mesh.device))
    if faces:
        faces_t = torch.cat(faces)
    else:
        faces_t = torch.zeros(0, dtype=torch.long, device=mesh.device)
    owners = mesh.owner[faces_t]
    cells, inverse = torch.unique(owners, sorted=True, return_inverse=True)
    area = torch.zeros(cells.numel(), dtype=mesh.dtype, device=mesh.device)
    area = area.index_add(0, inverse, mesh.magSf[faces_t])
    # 各反応器の最初の面（面番号の小さい順）
    first = torch.full((cells.numel(),), mesh.n_faces, dtype=torch.long, device=mesh.device)
    first = first.scatter_reduce(0, inverse, faces_t, reduce="amin")
    mask = torch.ones(mesh.n_cells, dtype=torch.bool, device=mesh.device)
    mask[cells] = False
    non_cat = torch.nonzero(mask).reshape(-1)
    face_patch = []
    for name in catalytic_walls:
        p = mesh.patch(name)
        face_patch.append((p.index, p.start, p.size))
    return CatalystTopology(
        cells=cells,
        area=area,
        volume=mesh.V[cells],
        first_face=first,
        faces=faces_t,
        face_reactor=inverse,
        face_patch=face_patch,
        non_catalytic_cells=non_cat,
    )


@dataclass
class CatalystGroup:
    """同じ機構・同じ α の触媒パッチのまとまり（1 つのバッチ反応器で積分する）。"""

    mechanism: object  # pyopensmoke.Mechanism（主機構の気相＋この触媒の表面相）
    alfa: float
    patches: list
    topology: CatalystTopology
    site_index: torch.Tensor  # (ns_g,) この機構の表面種 → ソルバーの被覆率の場の番号
    reactor: object = None


class _ChemistryMixin:
    # ================================================================== 化学
    def chemistry(self, t0: float, tf: float, *, density_change=None) -> None:
        """``chemistry.H``：均一反応（非触媒セル）と不均一反応（触媒反応器セル）。"""
        if self.pm.homogeneous_reactions:
            self._homogeneous_chemistry(t0, tf)
        if self.pm.heterogeneous_reactions and self.topology.n_reactors > 0:
            self._heterogeneous_chemistry(t0, tf, density_change=density_change)

    def _compile_for(self, phase: str) -> bool:
        """その相の反応器を torch.compile するか。

        ISAT の相では直接積分が数セルずつ・行数もまちまちで、行数ごとの再コンパイルがかえって遅い
        （case_isat で化学 1 ステップ 0.077 s → 0.140 s）。明示的に指定されたときだけ従う。
        """
        if self._use_isat(phase) and not self._compile_explicit:
            return False
        return self.compile_chemistry

    def _use_isat(self, phase: str) -> bool:
        """ISAT を使うか。``auto`` は isatOptions に従い、ただし GPU ではバッチ直接積分（mlip-cfd の docs/pycatalyticfoam/pyisat.md）。"""
        enabled = (self.settings.isat_heterogeneous if phase == "het" else self.settings.isat_homogeneous).enabled
        if self.chemistry_backend == "direct":
            return False
        if self.chemistry_backend == "isat":
            return enabled
        return enabled and self.mesh.device.type == "cpu"

    def _isat_options(self):
        from pyisat.options import read_isat_options

        if not hasattr(self, "_isat_opts"):
            self._isat_opts = read_isat_options(self.settings.solver_options)
        return self._isat_opts

    def _het_reactor_obj(self):
        from pyopensmoke.reactors import HeterogeneousBatchReactor

        if not hasattr(self, "_het_reactor"):
            self._het_reactor = HeterogeneousBatchReactor(
                self.mech,
                constant_pressure=self.pm.const_pressure_batch_reactor,
                energy=self.pm.energy_equation,
                homogeneous_reactions=self.pm.homogeneous_reactions,
                reaction_heat=self.pm.reaction_heat_from_heterogeneous_reactions,
                alfa_catalyst=self.pm.alfa_catalyst,
                compile=self._compile_for("het"),
            )
        return self._het_reactor

    def _build_isat_het(self):
        """``chemistryHeterogeneous_ISAT.H``：組成ベクトル [Y, m=ρV, Γ, z, T] を ISAT で写す。"""
        from pyisat.catalytic import IsatChemistry

        reactor = self._group_reactor(self.catalyst_groups()[0])
        ode = self.settings.ode_heterogeneous
        opts = self._isat_options().heterogeneous
        surface = self.catalyst_groups()[0].mechanism.surface
        n_phases = int(surface.n_phases)
        sF, err = opts.heterogeneous_scaling(self.species, list(surface.site_species_names), n_phases)
        cp = self.pm.const_pressure_batch_reactor

        def direct(dt, y0, prm):
            Y, mass, Gamma, z, T = reactor.unpack(y0)
            out = reactor.integrate(dt, Y, T, prm["p"], z, mass, prm["area"], volume=prm["volume"], Gamma0=Gamma,
                                    rtol=ode.rel_tolerance, atol=ode.abs_tolerance, normalize=False,
                                    return_stats=False, method=ode.method)
            return out.y

        def rhs(y, prm):
            return reactor.rhs(0.0, y, prm["p"] if cp else prm["volume"], prm["area"])

        return IsatChemistry.from_options(opts, sF, err, direct, rhs, mapping_convention=self.isat_mapping)

    def _build_isat_hom(self):
        """``chemistryHomogeneous_ISAT.H``：組成ベクトル [Y, T]。"""
        from pyisat.catalytic import IsatChemistry

        reactor = self._hom_reactor_obj()
        ode = self.settings.ode_homogeneous
        opts = self._isat_options().homogeneous
        sF, err = opts.homogeneous_scaling(self.species)
        cp = self.pm.const_pressure_batch_reactor
        ng = self.n_species

        def direct(dt, y0, prm):
            out = reactor.integrate(dt, y0[:, :ng], y0[:, ng], p=prm["p"], rho=prm["rho"], rtol=ode.rel_tolerance,
                                    atol=ode.abs_tolerance, normalize=False, return_stats=False, method=ode.method)
            return out.y

        def rhs(y, prm):
            return reactor.rhs(0.0, y, prm["p"] if cp else prm["rho"])

        return IsatChemistry.from_options(opts, sF, err, direct, rhs, mapping_convention=self.isat_mapping)

    def _mass_fractions_tol(self) -> float:
        if self.settings.isat_homogeneous.enabled and self._use_isat("hom"):
            return self._isat_options().mass_fractions_tol(self.pm.mass_fractions_tol)
        return self.pm.mass_fractions_tol

    def catalyst_groups(self) -> list:
        """触媒パッチを（機構, α）ごとにまとめたもの。1 グループなら従来どおり全触媒壁で 1 つのバッチ。"""
        if self._groups is None:
            from .chemistry import CatalystGroup  # noqa: PLW0406 - 移動前と同じ時点で CatalystGroup を参照する

            m = self.mesh
            by_key: dict = {}
            for patch in self.pm.catalytic_walls:
                mech = self.catalyst_mechanisms.get(patch, self.mech)
                alfa = self.catalyst_alfa.get(patch, self.pm.alfa_catalyst)
                by_key.setdefault((id(mech), alfa), (mech, alfa, []))[2].append(patch)
            groups = []
            for mech, alfa, patches in by_key.values():
                topo = self.topology if len(by_key) == 1 else build_catalyst_topology(m, patches)
                site_index = torch.tensor([self.site_species.index(n) for n in mech.surface.site_species_names],
                                          dtype=torch.long, device=m.device)
                groups.append(CatalystGroup(mechanism=mech, alfa=alfa, patches=patches, topology=topo,
                                            site_index=site_index))
            if len(groups) > 1:
                count = torch.zeros(m.n_cells, dtype=torch.long, device=m.device)
                for g in groups:
                    count[g.topology.cells] += 1
                n_shared = int((count > 1).sum())
                if n_shared:
                    import warnings

                    warnings.warn(f"{n_shared} cells touch catalytic walls with different catalysts (or α); their "
                                  "reactors are integrated one catalyst after another within each step",
                                  RuntimeWarning, stacklevel=2)
            self._groups = groups
        return self._groups

    def _group_reactor(self, g):
        from pyopensmoke.reactors import HeterogeneousBatchReactor

        if g.mechanism is self.mech and g.alfa == self.pm.alfa_catalyst:
            return self._het_reactor_obj()
        if g.reactor is None:
            g.reactor = HeterogeneousBatchReactor(
                g.mechanism,
                constant_pressure=self.pm.const_pressure_batch_reactor,
                energy=self.pm.energy_equation,
                homogeneous_reactions=self.pm.homogeneous_reactions,
                reaction_heat=self.pm.reaction_heat_from_heterogeneous_reactions,
                alfa_catalyst=g.alfa,
                compile=self._compile_for("het"),
            )
        return g.reactor

    def _heterogeneous_chemistry(self, t0: float, tf: float, *, density_change=None) -> None:
        groups = self.catalyst_groups()
        if len(groups) > 1 and self._use_isat("het"):
            raise NotImplementedError("ISAT with several catalyst mechanisms (or α values) is not supported; "
                                      "use chemistry_backend='direct'")
        for g in groups:
            self._heterogeneous_group(g, t0, tf, density_change=density_change)

    def _heterogeneous_group(self, g, t0: float, tf: float, *, density_change=None) -> None:
        topo = g.topology
        cells = topo.cells
        Y0 = self._Y_matrix()[cells]
        T0 = self.T.internal[cells]
        p0 = self.p.internal[cells]
        mass0 = topo.volume * self.rho.cells[cells]
        z_faces = self._theta_on_faces(topo.first_face)[:, g.site_index]
        reactor = self._group_reactor(g)
        ode = self.settings.ode_heterogeneous
        if self._use_isat("het"):
            from pyopensmoke.reactors import normalize_fractions

            if self._isat_het is None:
                self._isat_het = self._build_isat_het()
            Gamma0 = g.mechanism.surface.site_density.to(Y0)[None].expand(Y0.shape[0], -1)
            y0 = reactor.pack(Y0, mass0, Gamma0, z_faces, T0)
            y1 = self._isat_het.integrate_batch(tf - t0, y0, {"p": p0, "area": topo.area, "volume": topo.volume})
            # 検索時は ODE の上下限を通らない。微小な偽の生成も全種共通の対流制限を変える。
            y1 = reactor._bound_by_elements(y0, y1)
            Yf, _, _, zf, Tf = reactor.unpack(y1)
            Yf = normalize_fractions(Yf, self._mass_fractions_tol(), "mass fractions")
            zf = reactor.normalize_sites(zf, self.pm.site_fractions_tol)

            class _Out:
                pass

            out = _Out()
            out.Y, out.z, out.T = Yf, zf, Tf
        else:
            out = reactor.integrate(tf - t0, Y0, T0, p0, z_faces, mass0, topo.area,
                                    rtol=ode.rel_tolerance, atol=ode.abs_tolerance,
                                    volume=topo.volume, return_stats=False, method=ode.method)
            if density_change is not None:
                density_change.index_copy_(0, cells, (out.mass - mass0) / topo.volume)
        Yf, zf, Tf = out.Y, out.z, out.T
        for i, y in enumerate(self.Y):
            y.internal = y.internal.index_copy(0, cells, Yf[:, i])
        if self.pm.energy_equation:
            self.T.internal = self.T.internal.index_copy(0, cells, Tf)
        self._write_group_faces(g, Yf, zf, Tf)

    def _write_group_faces(self, g, Yf, zf, Tf) -> None:
        """触媒面へ反応器（壁のセル）の値を書き戻す。None の量は書かない。"""
        topo = g.topology
        face_vals_Y = Yf[topo.face_reactor] if Yf is not None else None
        face_vals_z = zf[topo.face_reactor] if zf is not None else None
        offset = 0
        for (pi, start, size) in topo.face_patch:
            sl = slice(offset, offset + size)
            if face_vals_Y is not None:
                for i, y in enumerate(self.Y):
                    y.boundary[pi].value = face_vals_Y[sl, i].clone()
            if face_vals_z is not None:
                for k_local, k in enumerate(g.site_index.tolist()):
                    self.theta[k].boundary[pi].value = face_vals_z[sl, k_local].clone()
            if Tf is not None and self.pm.energy_equation and self.pm.reaction_heat_from_heterogeneous_reactions:
                self.T.boundary[pi].value = Tf[topo.face_reactor][sl].clone()
            offset += size

    def _theta_on_faces(self, faces: torch.Tensor) -> torch.Tensor:
        """全面番号 faces における被覆率 (N, ns)。"""
        m = self.mesh
        cols = []
        for th in self.theta:
            b = th.boundary_face_values()
            cols.append(b[faces - m.n_internal_faces])
        return torch.stack(cols, dim=1)

    def _hom_reactor_obj(self):
        from pyopensmoke.reactors import HomogeneousBatchReactor

        if not hasattr(self, "_hom_reactor"):
            self._hom_reactor = HomogeneousBatchReactor(
                self.mech, constant_pressure=self.pm.const_pressure_batch_reactor, energy=self.pm.energy_equation,
                compile=self._compile_for("hom"),
            )
        return self._hom_reactor

    def _homogeneous_chemistry(self, t0: float, tf: float) -> None:
        cells = self.topology.non_catalytic_cells
        if cells.numel() == 0:
            return
        reactor = self._hom_reactor_obj()
        ode = self.settings.ode_homogeneous
        Y0 = self._Y_matrix()[cells]
        T0 = self.T.internal[cells]
        p0 = self.p.internal[cells]
        rho0 = self.rho.cells[cells]
        if self._use_isat("hom"):
            from pyopensmoke.reactors import normalize_fractions

            if self._isat_hom is None:
                self._isat_hom = self._build_isat_hom()
            y0 = torch.cat([Y0, T0[:, None]], 1)
            y1 = self._isat_hom.integrate_batch(tf - t0, y0, {"p": p0, "rho": rho0})
            y1 = reactor._bound_by_elements(y0, y1)
            Yf = normalize_fractions(y1[:, : self.n_species], self._mass_fractions_tol(), "mass fractions")
            Tf = y1[:, self.n_species]
        else:
            # 定圧なら p、定容なら ρ を一定に保つ（上流 chemistryHomogeneous_DI.H と同じ）
            out = reactor.integrate(tf - t0, Y0, T0, p=p0, rho=rho0, rtol=ode.rel_tolerance,
                                    atol=ode.abs_tolerance, return_stats=False, method=ode.method)
            Yf, Tf = out.Y, out.T
        for i, y in enumerate(self.Y):
            y.internal = y.internal.index_copy(0, cells, Yf[:, i])
        if self.pm.energy_equation:
            self.T.internal = self.T.internal.index_copy(0, cells, Tf)
