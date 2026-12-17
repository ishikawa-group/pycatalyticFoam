"""fvSchemes の解釈と面補間の重み。

対応する補間：
- ``linear``：``mesh.weights``
- ``upwind``：流束の向きで上流側の値（重み = pos0(flux)）
- ``limitedLinear k`` / ``limitedLinear01 k``：TVD 制限付き線形（OpenFOAM ``LimitedScheme`` + ``NVDTVD`` +
  ``limitedLinearLimiter``、``Limited01`` は値が [0,1] を外れる面で上流化）
- 多変数版（``multivariateScheme``）：全場の limiter の最小値を共通に使う

limiter の計算で使うセル勾配は、OpenFOAM と同じく ``grad(<場の名前>)`` の勾配スキームで求める
（catalyticFoam の例題では ``Gauss upwind phi``）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .foamfile import FoamDict
from .mesh import FvMesh

__all__ = ["InterpolationSpec", "Schemes", "limited_linear_limiter", "upwind_weights"]


@dataclass
class InterpolationSpec:
    name: str  # linear / upwind / limitedLinear / limitedLinear01 / ...
    coeff: float | None = None
    flux_name: str | None = None  # "Gauss upwind phi" の "phi"


def _as_list(v) -> list:
    if isinstance(v, list):
        return v
    return [v]


class Schemes:
    """fvSchemes 辞書から各項のスキームを引く。"""

    def __init__(self, d: FoamDict):
        self.d = d

    def validate(self) -> None:
        # 定数の係数を使う経路も、指定された別の離散化を黙って無視しない。
        for section, read in (("ddtSchemes", self.ddt), ("interpolationSchemes", self.interpolation),
                              ("snGradSchemes", self.sn_grad), ("laplacianSchemes", self.laplacian),
                              ("gradSchemes", self.grad), ("divSchemes", self.div)):
            for key, value in self.d.get(section, {}).items():
                if value == "none":
                    if section in ("ddtSchemes", "interpolationSchemes"):
                        raise NotImplementedError(f"{section} {key} none cannot select a discretization")
                    continue
                spec = read(key)
                if section == "divSchemes" and key in ("div(Ji,hsi)", "div((gas::mu*dev2(grad(U).T())))"):
                    required = "upwind" if key == "div(Ji,hsi)" else "linear"
                    if spec.name != required:
                        raise NotImplementedError(f"{key} requires Gauss {required}")

    def _lookup(self, section: str, key: str):
        sec = self.d.get(section, FoamDict())
        if not isinstance(sec, FoamDict):
            sec = FoamDict(sec)
        try:
            val = sec.lookup(key)
        except KeyError:
            val = sec.get("default", None)
        if val is None or (isinstance(val, str) and val == "none"):
            raise KeyError(f"no {section} entry for {key!r} and no default")
        return _as_list(val)

    def ddt(self, key: str) -> str:
        toks = self._lookup("ddtSchemes", key)
        if toks != ["Euler"]:
            raise NotImplementedError(f"ddt scheme {toks} is not supported (only Euler)")
        return "Euler"

    def grad(self, key: str) -> InterpolationSpec:
        """``Gauss <interp>`` の補間指定を返す。"""
        toks = self._lookup("gradSchemes", key)
        if str(toks[0]) != "Gauss":
            raise NotImplementedError(f"gradient scheme {toks} is not supported (only Gauss)")
        spec = _parse_interp(toks[1:])
        if spec.name not in ("upwind", "linear") or spec.flux_name not in (None, "phi"):
            raise NotImplementedError(f"gradient interpolation {toks} is not supported")
        return spec

    def div(self, key: str) -> InterpolationSpec:
        toks = self._lookup("divSchemes", key)
        if str(toks[0]) != "Gauss":
            raise NotImplementedError(f"div scheme {toks} is not supported (only Gauss)")
        toks = toks[1:]
        if key == "div(phi,Yi_h)" and toks == ["balanced"]:
            # 多成分の BA は主対流専用。一般のスカラー補間には使えない。
            return InterpolationSpec("balanced")
        spec = _parse_interp(toks)
        if spec.flux_name is not None:
            raise NotImplementedError(f"explicit flux in div scheme {toks} is not supported")
        return spec

    def laplacian(self, key: str) -> tuple[InterpolationSpec, str]:
        """(γ の補間, snGrad 方式) を返す。"""
        toks = self._lookup("laplacianSchemes", key)
        if str(toks[0]) != "Gauss":
            raise NotImplementedError(f"laplacian scheme {toks} is not supported")
        interp = _parse_interp(toks[1:2])
        if interp.name != "linear":
            raise NotImplementedError(f"laplacian interpolation {interp.name!r} is not supported")
        return interp, sn_grad_scheme(" ".join(map(str, toks[2:])))

    def interpolation(self, key: str) -> InterpolationSpec:
        if "interpolationSchemes" not in self.d:
            return InterpolationSpec("linear")
        spec = _parse_interp(self._lookup("interpolationSchemes", key))
        if spec.name != "linear":
            raise NotImplementedError(f"interpolation {spec.name!r} is not supported")
        return spec

    def sn_grad(self, key: str) -> str:
        if "snGradSchemes" not in self.d:
            return "corrected"
        return sn_grad_scheme(" ".join(map(str, self._lookup("snGradSchemes", key))))


def sn_grad_scheme(scheme: str) -> str:
    """limited ψ と limited corrected ψ を共通の表現にする。端点は丸めも含めて同じ演算を使う。"""
    if scheme in ("orthogonal", "uncorrected", "corrected"):
        return scheme
    toks = scheme.split()
    if toks[:-1] in (["limited"], ["limited", "corrected"]):
        psi = float(toks[-1])
        if not 0 <= psi <= 1:
            raise ValueError(f"limited snGrad coefficient must be in [0, 1], got {psi}")
        if psi == 0:
            return "uncorrected"
        if psi == 1:
            return "corrected"
        return f"limited {psi}"
    raise NotImplementedError(f"snGrad scheme {scheme!r} is not supported")


def _parse_interp(toks: list) -> InterpolationSpec:
    if not toks:
        raise ValueError("missing interpolation scheme")
    name = str(toks[0])
    if name == "upwind" and len(toks) in (1, 2):
        return InterpolationSpec(name, flux_name=str(toks[1]) if len(toks) > 1 else None)
    if name in ("limitedLinear", "limitedLinear01") and len(toks) == 2:
        k = float(toks[1])
        if not 0 <= k <= 1:
            raise ValueError(f"{name} coefficient must be in [0, 1]")
        return InterpolationSpec(name, coeff=k)
    if toks == ["linear"]:
        return InterpolationSpec("linear")
    raise NotImplementedError(f"interpolation scheme {toks!r} is not supported")


def upwind_weights(mesh: FvMesh, flux: torch.Tensor) -> torch.Tensor:
    """upwind の重み（全面）。内部面は pos0(flux)、境界面は 1。"""
    w = torch.ones(mesh.n_faces, dtype=mesh.dtype, device=mesh.device)
    ni = mesh.n_internal_faces
    w[:ni] = (flux[:ni] >= 0).to(mesh.dtype)
    return w


def _of_sign(x: torch.Tensor) -> torch.Tensor:
    """OpenFOAM の ``sign``：x >= 0 なら 1、それ以外は −1。"""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def limited_linear_limiter(
    mesh: FvMesh,
    flux: torch.Tensor,
    phi_cells: torch.Tensor,
    grad_cells: torch.Tensor,
    k: float,
    bounded01: bool,
) -> torch.Tensor:
    """内部面の limiter (Fi,)。OpenFOAM ``limitedLinearLimiter::limiter`` と ``NVDTVD::r``。

    境界面（非結合）の limiter は 1（呼び出し側で扱う）。
    """
    ni = mesh.n_internal_faces
    own, nei = mesh.own_int, mesh.neighbour
    f = flux[:ni]
    phiP, phiN = phi_cells[own], phi_cells[nei]
    d = mesh.C[nei] - mesh.C[own]
    gradf = phiN - phiP
    gradcf = torch.where(f > 0, (d * grad_cells[own]).sum(-1), (d * grad_cells[nei]).sum(-1))
    big = torch.abs(gradcf) >= 1000.0 * torch.abs(gradf)
    # OpenFOAM の sign は sign(0) = +1（torch.sign(0) = 0 とは違う）。一様な場（全域 0 の微量種など）では
    # r = 1999 → limiter = 1 となり、多変数 limiter の最小値を下げない
    r_big = 2.0 * 1000.0 * _of_sign(gradcf) * _of_sign(gradf) - 1.0
    safe_gradf = torch.where(big, torch.ones_like(gradf), gradf)
    r = torch.where(big, r_big, 2.0 * (gradcf / safe_gradf) - 1.0)
    two_by_k = 2.0 / max(k, 1.0e-15)
    lim = torch.clamp(two_by_k * r, min=0.0, max=1.0)
    if bounded01:
        out_of_bounds = ((f > 0) & ((phiP < 0) | (phiN > 1))) | ((f < 0) & ((phiN < 0) | (phiP > 1)))
        lim = torch.where(out_of_bounds, torch.zeros_like(lim), lim)
    return lim
