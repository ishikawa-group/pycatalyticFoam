"""体積場（volScalarField / volVectorField）と境界条件。

境界条件の係数は OpenFOAM の fvPatchField と同じ定義：
- 値の係数：境界面の値 φ_b = valueInternalCoeffs·φ_P + valueBoundaryCoeffs
- 勾配の係数：境界での法線勾配 ∂φ/∂n = gradientInternalCoeffs·φ_P + gradientBoundaryCoeffs

面の場（surfaceScalarField 等）は、全面（内部面＋境界面）を並べた ``(F,)`` / ``(F,3)`` のテンソルで表す。
``empty`` パッチの面の値は使わない（0 を入れておく）。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from .foamfile import Dimensions, FoamDict, Word, read_foam_file, write_foam_file
from .mesh import FvMesh, Patch

__all__ = [
    "PATCH_FIELD_TYPES",
    "PatchField",
    "VolField",
    "make_field",
    "read_surface_scalar_field",
    "read_vol_field",
    "uniform_field",
    "write_surface_scalar_field",
]


def _value_from_spec(spec, n: int, ncmpt: int, mesh: FvMesh) -> torch.Tensor:
    """``uniform 1`` / ``uniform (1 0 0)`` / ``nonuniform List<...>`` を (n[,3]) テンソルに。"""
    if isinstance(spec, list) and len(spec) >= 2 and str(spec[0]) in ("uniform", "nonuniform"):
        kind, val = str(spec[0]), spec[1]
    elif isinstance(spec, list) and len(spec) == 3 and all(isinstance(x, (int, float)) for x in spec):
        kind, val = "uniform", spec
    else:
        kind, val = "uniform", spec
    arr = np.asarray(val, dtype=np.float64)
    if kind == "uniform":
        if ncmpt == 1:
            out = np.full(n, float(arr.reshape(-1)[0]))
        else:
            out = np.tile(arr.reshape(1, ncmpt), (n, 1))
    else:
        out = arr.reshape(n, ncmpt) if ncmpt > 1 else arr.reshape(n)
        if out.shape[0] != n:
            raise ValueError(f"nonuniform list has {out.shape[0]} values, expected {n}")
    return torch.as_tensor(out, dtype=mesh.dtype, device=mesh.device)


class PatchField:
    """境界条件の基底（値を持つだけの ``calculated``）。"""

    type_name = "calculated"
    fixes_value = False  # 値を固定する条件か（constrainHbyA で使う）
    assignable = True  # 値を外から代入してよいか（fixedValue 系は False）

    def __init__(self, patch: Patch, mesh: FvMesh, ncmpt: int, spec: dict | None = None):
        self.patch = patch
        self.mesh = mesh
        self.ncmpt = ncmpt
        self.spec = FoamDict(spec or {})
        shape = (patch.size,) if ncmpt == 1 else (patch.size, ncmpt)
        if spec is not None and "value" in spec:
            self.value = _value_from_spec(spec["value"], patch.size, ncmpt, mesh)
        else:
            self.value = torch.zeros(shape, dtype=mesh.dtype, device=mesh.device)

    # 係数 ---------------------------------------------------------------
    @property
    def delta_coeffs(self) -> torch.Tensor:
        return self.mesh.delta_coeffs[self.patch.slice]

    def _bc(self, x: torch.Tensor) -> torch.Tensor:
        """スカラー係数をベクトル場の形に合わせる。"""
        if self.ncmpt > 1 and x.dim() == 1:
            return x[:, None].expand(-1, self.ncmpt)
        return x

    def patch_internal(self, internal: torch.Tensor) -> torch.Tensor:
        return internal[self.patch.face_cells]

    def evaluate(self, internal: torch.Tensor) -> None:
        """境界値を更新する（calculated は何もしない）。"""

    def value_internal_coeffs(self, w: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"{self.type_name} patch {self.patch.name} cannot be used in an implicit operator")

    def value_boundary_coeffs(self, w: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"{self.type_name} patch {self.patch.name} cannot be used in an implicit operator")

    def gradient_internal_coeffs(self) -> torch.Tensor:
        raise NotImplementedError(f"{self.type_name} patch {self.patch.name} cannot be used in an implicit operator")

    def gradient_boundary_coeffs(self) -> torch.Tensor:
        raise NotImplementedError(f"{self.type_name} patch {self.patch.name} cannot be used in an implicit operator")

    def sn_grad(self, internal: torch.Tensor) -> torch.Tensor:
        """境界での法線勾配（既定：(φ_b − φ_P)·Δ）。"""
        dc = self.delta_coeffs
        return (self.value - self.patch_internal(internal)) * (dc[:, None] if self.ncmpt > 1 else dc)

    def to_dict(self) -> FoamDict:
        d = FoamDict()
        d["type"] = Word(self.type_name)
        d["value"] = _format_value(self.value)
        return d

    def copy(self) -> PatchField:
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.value = self.value.clone()
        for k, v in list(new.__dict__.items()):
            if isinstance(v, torch.Tensor) and k != "value":
                new.__dict__[k] = v.clone()
        return new


def _format_value(v: torch.Tensor):
    a = v.detach().cpu().numpy()
    if a.size and np.allclose(a, a.reshape(a.shape[0], -1)[0] if a.ndim > 1 else a[0], rtol=0, atol=0):
        first = a[0] if a.ndim > 1 else float(a[0])
        return [Word("uniform"), list(first) if a.ndim > 1 else first]
    typ = "List<vector>" if a.ndim > 1 else "List<scalar>"
    return [Word("nonuniform"), Word(typ), a]


class CalculatedPatchField(PatchField):
    type_name = "calculated"

    def value_internal_coeffs(self, w):
        # OpenFOAM の calculated は陰的演算で使えないが、値が既知の境界として扱う
        return self._bc(torch.zeros_like(w))

    def value_boundary_coeffs(self, w):
        return self.value

    def gradient_internal_coeffs(self):
        return self._bc(-self.delta_coeffs)

    def gradient_boundary_coeffs(self):
        dc = self.delta_coeffs
        return self.value * (dc[:, None] if self.ncmpt > 1 else dc)


class ExtrapolatedCalculatedPatchField(CalculatedPatchField):
    type_name = "extrapolatedCalculated"

    def evaluate(self, internal):
        self.value = self.patch_internal(internal).clone()


class FixedValuePatchField(PatchField):
    type_name = "fixedValue"
    fixes_value = True
    assignable = False

    def value_internal_coeffs(self, w):
        return self._bc(torch.zeros_like(w))

    def value_boundary_coeffs(self, w):
        return self.value

    def gradient_internal_coeffs(self):
        return self._bc(-self.delta_coeffs)

    def gradient_boundary_coeffs(self):
        dc = self.delta_coeffs
        return self.value * (dc[:, None] if self.ncmpt > 1 else dc)


class NoSlipPatchField(FixedValuePatchField):
    type_name = "noSlip"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, None)

    def to_dict(self):
        return FoamDict(type=Word("noSlip"))


class FixedGradientPatchField(PatchField):
    type_name = "fixedGradient"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        if spec is not None and "gradient" in spec:
            self.gradient = _value_from_spec(spec["gradient"], patch.size, ncmpt, mesh)
        else:
            self.gradient = torch.zeros_like(self.value)

    def evaluate(self, internal):
        dc = self.delta_coeffs
        self.value = self.patch_internal(internal) + self.gradient / (dc[:, None] if self.ncmpt > 1 else dc)

    def value_internal_coeffs(self, w):
        return self._bc(torch.ones_like(w))

    def value_boundary_coeffs(self, w):
        dc = self.delta_coeffs
        return self.gradient / (dc[:, None] if self.ncmpt > 1 else dc)

    def gradient_internal_coeffs(self):
        return self._bc(torch.zeros_like(self.delta_coeffs))

    def gradient_boundary_coeffs(self):
        return self.gradient

    def sn_grad(self, internal):
        return self.gradient

    def to_dict(self):
        d = FoamDict(type=Word(self.type_name))
        d["gradient"] = _format_value(self.gradient)
        d["value"] = _format_value(self.value)
        return d


class ZeroGradientPatchField(FixedGradientPatchField):
    type_name = "zeroGradient"

    def to_dict(self):
        return FoamDict(type=Word("zeroGradient"))


class CatalyticWallPatchField(FixedGradientPatchField):
    """catalyticFoam の ``catalyticWall``：勾配 0 の fixedGradient（``catalyticWallFvPatchScalarFields.C``）。

    表面反応は壁隣接セルのバッチ反応器として演算子分割で解くため、輸送方程式の境界は勾配 0 になる。
    化学ステップの後で、境界値はセル値で上書きされる。
    """

    type_name = "catalyticWall"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        self.gradient = torch.zeros_like(self.value)

    def to_dict(self):
        d = FoamDict(type=Word("catalyticWall"))
        d["gradient"] = [Word("uniform"), 0]
        d["value"] = _format_value(self.value)
        return d


class InletOutletPatchField(PatchField):
    """流出では勾配 0、流入では ``inletValue`` を与える混合条件（OpenFOAM ``inletOutlet``）。"""

    type_name = "inletOutlet"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        self.inlet_value = _value_from_spec(spec["inletValue"], patch.size, ncmpt, mesh)
        self.value_fraction = torch.zeros(patch.size, dtype=mesh.dtype, device=mesh.device)

    def update_flux(self, phi_patch: torch.Tensor) -> None:
        """面流束（外向き正）から流入面を判定する。"""
        self.value_fraction = 1.0 - (phi_patch >= 0).to(self.mesh.dtype)

    def _f(self):
        return self.value_fraction[:, None] if self.ncmpt > 1 else self.value_fraction

    def evaluate(self, internal):
        f = self._f()
        self.value = f * self.inlet_value + (1 - f) * self.patch_internal(internal)

    def value_internal_coeffs(self, w):
        return self._bc(1.0 - self.value_fraction)

    def value_boundary_coeffs(self, w):
        return self._f() * self.inlet_value

    def gradient_internal_coeffs(self):
        return self._bc(-self.value_fraction * self.delta_coeffs)

    def gradient_boundary_coeffs(self):
        dc = self.delta_coeffs
        return self._f() * self.inlet_value * (dc[:, None] if self.ncmpt > 1 else dc)

    def to_dict(self):
        d = FoamDict(type=Word("inletOutlet"))
        d["inletValue"] = _format_value(self.inlet_value)
        d["value"] = _format_value(self.value)
        return d


class SymmetryPatchField(PatchField):
    """OpenFOAM basicSymmetry/transformFvPatchField, segregated vector coefficients."""

    type_name = "symmetry"
    assignable = False

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        self._owner_value = torch.zeros_like(self.value)
        self.normal = mesh.nf[patch.slice]
        self.mask = self.normal.abs() if ncmpt == 3 else torch.zeros_like(self.value)

    def _face_value(self, v):
        if self.ncmpt == 1:
            return v
        return v - (self.normal * v).sum(-1, keepdim=True) * self.normal

    def evaluate(self, internal):
        self._owner_value = self.patch_internal(internal)
        self.value = self._face_value(self._owner_value)

    def _gradient(self, v):
        return (self._face_value(v) - v) * self._bc(self.delta_coeffs)

    def sn_grad(self, internal):
        return self._gradient(self.patch_internal(internal))

    def value_internal_coeffs(self, w):
        return 1 - self.mask

    def value_boundary_coeffs(self, w):
        return self.value - self.value_internal_coeffs(w) * self._owner_value

    def gradient_internal_coeffs(self):
        return -self._bc(self.delta_coeffs) * self.mask

    def gradient_boundary_coeffs(self):
        return self._gradient(self._owner_value) - self.gradient_internal_coeffs() * self._owner_value

    def to_dict(self):
        return FoamDict(type=Word(self.type_name))


class SymmetryPlanePatchField(SymmetryPatchField):
    type_name = "symmetryPlane"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        if patch.size and ncmpt == 3:
            normal = self.normal.mean(0)
            if not torch.allclose(self.normal, normal.expand_as(self.normal), atol=1e-6):
                raise ValueError(f"symmetryPlane patch {patch.name} is not planar")
            self.normal = normal / normal.norm()
            self.mask = self.normal.abs().expand_as(self.value)


class WedgePatchField(SymmetryPatchField):
    """Rotate from the coordinate midplane to the face, and twice as far to the image cell."""

    type_name = "wedge"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        super().__init__(patch, mesh, ncmpt, spec)
        eye = torch.eye(3, dtype=mesh.dtype, device=mesh.device)
        self.rotation = eye
        if ncmpt == 3 and patch.size:
            normal = self.normal.mean(0)
            normal = normal / normal.norm()
            if not torch.allclose(self.normal, normal.expand_as(self.normal), atol=1e-6):
                raise ValueError(f"wedge patch {patch.name} is not planar")
            axis = normal.abs().argmax()
            mid = eye[axis] * normal[axis].sign()
            skew = torch.outer(normal, mid) - torch.outer(mid, normal)
            self.rotation = eye + skew + (skew @ skew) / (1 + mid @ normal)
            self.mask = (0.5 * (eye - self.rotation @ self.rotation).diagonal()).expand_as(self.value)

    def _face_value(self, v):
        return v @ self.rotation.T if self.ncmpt == 3 else v

    def _gradient(self, v):
        image = self._face_value(self._face_value(v))
        return (image - v) * (0.5 * self._bc(self.delta_coeffs))


class EmptyPatchField(PatchField):
    type_name = "empty"

    def __init__(self, patch, mesh, ncmpt, spec=None):
        self.patch = patch
        self.mesh = mesh
        self.ncmpt = ncmpt
        self.spec = FoamDict()
        shape = (0,) if ncmpt == 1 else (0, ncmpt)
        self.value = torch.zeros(shape, dtype=mesh.dtype, device=mesh.device)

    def to_dict(self):
        return FoamDict(type=Word("empty"))


PATCH_FIELD_TYPES: dict[str, type[PatchField]] = {
    "calculated": CalculatedPatchField,
    "extrapolatedCalculated": ExtrapolatedCalculatedPatchField,
    "fixedValue": FixedValuePatchField,
    "noSlip": NoSlipPatchField,
    "fixedGradient": FixedGradientPatchField,
    "zeroGradient": ZeroGradientPatchField,
    "catalyticWall": CatalyticWallPatchField,
    "inletOutlet": InletOutletPatchField,
    "empty": EmptyPatchField,
    "symmetry": SymmetryPatchField,
    "symmetryPlane": SymmetryPlanePatchField,
    "wedge": WedgePatchField,
}


def make_patch_field(patch: Patch, mesh: FvMesh, ncmpt: int, spec: dict) -> PatchField:
    if patch.is_empty:
        return EmptyPatchField(patch, mesh, ncmpt)
    typ = str(spec.get("type", "calculated"))
    cls = PATCH_FIELD_TYPES.get(typ)
    if cls is None:
        raise NotImplementedError(f"boundary condition type {typ!r} on patch {patch.name!r} is not supported")
    return cls(patch, mesh, ncmpt, spec)


def _lookup_patch_spec(bf: FoamDict, patch: Patch):
    """boundaryField からパッチの指定を探す（名前→正規表現→グループの順。OpenFOAM と同じ優先順）。"""
    if patch.name in bf:
        return bf[patch.name]
    for k in reversed(list(bf.keys())):
        if k.startswith('"') and k.endswith('"') and re.fullmatch(k[1:-1], patch.name):
            return bf[k]
    for g in patch.in_groups:
        if g in bf:
            return bf[g]
    if patch.is_empty:
        return FoamDict(type="empty")
    raise KeyError(f"no boundary condition for patch {patch.name!r}")


class VolField:
    """セル中心の場と境界条件。

    ``internal``：(C,) または (C,3)。``boundary``：``mesh.patches`` と同じ順の ``PatchField`` のリスト。
    ``old``：前時刻の値（``store_old_time`` で保存）。
    """

    def __init__(self, name: str, mesh: FvMesh, internal: torch.Tensor, boundary: list[PatchField],
                 dimensions: Dimensions | None = None):
        self.name = name
        self.mesh = mesh
        self.internal = internal
        self.boundary = boundary
        self.dimensions = dimensions or Dimensions([0, 0, 0, 0, 0, 0, 0])
        self.old: VolField | None = None
        self.prev_iter: torch.Tensor | None = None

    @property
    def ncmpt(self) -> int:
        return 1 if self.internal.dim() == 1 else self.internal.shape[1]

    def patch_field(self, name: str) -> PatchField:
        return self.boundary[self.mesh.patch_index(name)]

    def correct_boundary_conditions(self) -> None:
        for pf in self.boundary:
            pf.evaluate(self.internal)

    def boundary_face_values(self) -> torch.Tensor:
        """全境界面（n_int 以降の面）の値を並べたもの。empty 面は 0。"""
        m = self.mesh
        n_b = m.n_faces - m.n_internal_faces
        shape = (n_b,) + tuple(self.internal.shape[1:])
        out = torch.zeros(shape, dtype=self.internal.dtype, device=self.internal.device)
        for pf in self.boundary:
            if pf.patch.size and not pf.patch.is_empty:
                s = pf.patch.start - m.n_internal_faces
                out[s : s + pf.patch.size] = pf.value
        return out

    def store_old_time(self) -> None:
        self.old = VolField(self.name + "_0", self.mesh, self.internal.clone(), [pf.copy() for pf in self.boundary],
                            self.dimensions)

    def store_prev_iter(self) -> None:
        self.prev_iter = self.internal.clone()

    def copy(self, name: str | None = None) -> VolField:
        f = VolField(name or self.name, self.mesh, self.internal.clone(), [pf.copy() for pf in self.boundary],
                     self.dimensions)
        return f

    def assign(self, internal: torch.Tensor, correct: bool = True) -> None:
        self.internal = internal
        if correct:
            self.correct_boundary_conditions()

    # 入出力 --------------------------------------------------------------
    def write(self, time_dir: str | Path, location: str | None = None) -> None:
        cls = "volScalarField" if self.ncmpt == 1 else "volVectorField"
        content = FoamDict()
        content["dimensions"] = self.dimensions
        content["internalField"] = _format_value(self.internal)
        bf = FoamDict()
        for pf in self.boundary:
            bf[pf.patch.name] = pf.to_dict()
        content["boundaryField"] = bf
        write_foam_file(Path(time_dir) / self.name, cls, self.name, content, location=location)


def read_vol_field(path: str | Path, mesh: FvMesh, name: str | None = None) -> VolField:
    """OpenFOAM の場ファイルを読む。``name`` を与えると場の名前を差し替える（Ydefault からの生成用）。"""
    header, body = read_foam_file(path)
    cls = str(header.get("class", "")) if header else ""
    ncmpt = 3 if "Vector" in cls else 1
    internal = _value_from_spec(body["internalField"], mesh.n_cells, ncmpt, mesh)
    bf = body.get("boundaryField", FoamDict())
    boundary = [make_patch_field(p, mesh, ncmpt, _lookup_patch_spec(bf, p)) for p in mesh.patches]
    dims = body.get("dimensions")
    field = VolField(name or Path(path).name, mesh, internal, boundary, dims if isinstance(dims, Dimensions) else None)
    field.correct_boundary_conditions()
    return field


def read_surface_scalar_field(path: str | Path, mesh: FvMesh) -> torch.Tensor:
    """surfaceScalarField（phi など）を全面の (F,) テンソルとして読む。empty パッチの面は 0。"""
    _, body = read_foam_file(path)
    out = torch.zeros(mesh.n_faces, dtype=mesh.dtype, device=mesh.device)
    out[: mesh.n_internal_faces] = _value_from_spec(body["internalField"], mesh.n_internal_faces, 1, mesh)
    bf = body.get("boundaryField", FoamDict())
    for p in mesh.patches:
        if p.is_empty or p.size == 0:
            continue
        spec = _lookup_patch_spec(bf, p)
        if spec is None or "value" not in spec:
            raise ValueError(f"{path}: patch {p.name} has no value")
        out[p.start : p.start + p.size] = _value_from_spec(spec["value"], p.size, 1, mesh)
    return out


def write_surface_scalar_field(path: str | Path, mesh: FvMesh, values: torch.Tensor, dimensions: Dimensions,
                               location: str | None = None) -> None:
    """(F,) の面の値を surfaceScalarField として書く（境界は calculated、empty パッチは empty）。"""
    v = values.detach().cpu()
    body = FoamDict()
    body["dimensions"] = dimensions
    body["internalField"] = _format_value(v[: mesh.n_internal_faces])
    bf = FoamDict()
    for p in mesh.patches:
        d = FoamDict()
        if p.is_empty:
            d["type"] = Word("empty")
            d["value"] = [Word("nonuniform"), np.zeros(0)]
        else:
            d["type"] = Word("calculated")
            d["value"] = _format_value(v[p.start : p.start + p.size])
        bf[p.name] = d
    body["boundaryField"] = bf
    write_foam_file(path, "surfaceScalarField", Path(path).name, body, location=location)


def uniform_field(name: str, mesh: FvMesh, value, patch_type: str = "calculated",
                  dimensions: Dimensions | None = None) -> VolField:
    """一様値の場を作る（境界は ``patch_type``、empty パッチは empty）。"""
    v = torch.as_tensor(value, dtype=mesh.dtype, device=mesh.device)
    if v.dim() == 0:
        internal = torch.full((mesh.n_cells,), float(v), dtype=mesh.dtype, device=mesh.device)
        ncmpt = 1
    else:
        internal = v.reshape(1, -1).repeat(mesh.n_cells, 1)
        ncmpt = internal.shape[1]
    boundary = []
    for p in mesh.patches:
        if p.is_empty:
            boundary.append(EmptyPatchField(p, mesh, ncmpt))
        else:
            pf = PATCH_FIELD_TYPES[patch_type](p, mesh, ncmpt, None)
            pf.value = internal[p.face_cells].clone()
            boundary.append(pf)
    return VolField(name, mesh, internal, boundary, dimensions)


def make_field(name: str, mesh: FvMesh, value, boundary: dict | None = None,
               default: dict | None = None, dimensions: Dimensions | None = None) -> VolField:
    """値（スカラー・(C,) の配列・ベクトル）とパッチごとの境界条件の辞書から場を作る。

    boundary はパッチ名 → 境界条件の指定（例 ``{"type": "fixedValue", "value": 0.0}``）。
    指定の無いパッチは default（既定は ``zeroGradient``）。empty パッチは常に empty。
    境界値は、``value`` を持つ指定はその値、他は隣接セルの値で始める。
    """
    v = torch.as_tensor(value, dtype=mesh.dtype, device=mesh.device)
    if v.dim() == 0:
        internal = torch.full((mesh.n_cells,), float(v), dtype=mesh.dtype, device=mesh.device)
    elif v.dim() == 1 and v.shape[0] == mesh.n_cells:
        internal = v.clone()
    elif v.dim() == 1:
        internal = v.reshape(1, -1).repeat(mesh.n_cells, 1)
    else:
        internal = v.clone()
    ncmpt = 1 if internal.dim() == 1 else internal.shape[1]
    boundary = boundary or {}
    unknown = set(boundary) - {p.name for p in mesh.patches}
    if unknown:
        raise KeyError(f"boundary conditions given for unknown patches: {sorted(unknown)}")
    default = default or {"type": "zeroGradient"}
    out = []
    for p in mesh.patches:
        spec = dict(boundary.get(p.name, default))
        pf = make_patch_field(p, mesh, ncmpt, spec)
        if not p.is_empty and "value" not in spec:
            pf.value = internal[p.face_cells].clone()
        out.append(pf)
    field = VolField(name, mesh, internal, out, dimensions)
    field.correct_boundary_conditions()
    return field

