"""Python から作るケースと同梱の例題で共通の数値設定。

Gauss balanced は化学種の主対流に使う BA。BA を使わない解法では limitedLinear01 1 を使う。
拡散の補正流束の補間は Gauss linear。整合拡散では全種の面組成の和を 1 に保つ。
非直交補正は直交格子では丸めを除いて 0。sphere は圧力の追加補正も 1 回行う。
"""

from dataclasses import dataclass

from pyopenfoam.foamfile import parse_foam_text


@dataclass(frozen=True)
class _Transport:
    diffusion_damping: float
    squared_steady_ser: bool
    consistent_diffusion: bool


@dataclass(frozen=True)
class _Defaults:
    flow_solver: str
    simple_tol: float
    simple_linear_tol: float | None
    limiter_strategy: str
    transient_limiter_strategy: str | None
    transient_steady_ba_limit: bool
    limit_ba_correction: bool
    gas_jacobian: str
    couple_surface_mass: bool
    conservative_enthalpy: bool
    balanced: _Transport
    other: _Transport
    boundary_layer: bool | None

    def transport(self, strategy: str | None) -> _Transport:
        # None は fvSchemes。定常・非定常の既定は呼び出し側で先に解決する。
        return self.balanced if strategy == "balanced" else self.other


_OFF = _Transport(diffusion_damping=0.0, squared_steady_ser=False, consistent_diffusion=False)
_CURRENT = _Defaults(
    flow_solver="transient", simple_tol=1e-5, simple_linear_tol=None, limiter_strategy="freeze",
    transient_limiter_strategy=None, transient_steady_ba_limit=False, limit_ba_correction=False,
    gas_jacobian="mass_action", couple_surface_mass=False, conservative_enthalpy=False,
    balanced=_OFF, other=_OFF, boundary_layer=False,
)
_TARGET = _Defaults(
    flow_solver="simple", simple_tol=1e-6, simple_linear_tol=1e-9, limiter_strategy="balanced",
    transient_limiter_strategy="balanced", transient_steady_ba_limit=True, limit_ba_correction=True,
    gas_jacobian="analytic", couple_surface_mass=True, conservative_enthalpy=True,
    balanced=_Transport(diffusion_damping=0.5, squared_steady_ser=True, consistent_diffusion=True),
    # 充填層は自動の境界層を試し、層を作れない形状では警告して層なしの格子にする（None）。
    other=_OFF, boundary_layer=None,
)
_ACTIVE = _TARGET


DEFAULT_FV_SCHEMES = parse_foam_text(
    """
ddtSchemes { default Euler; }
gradSchemes
{
    default Gauss upwind phi;
    grad(U) Gauss linear;
    grad(p) Gauss linear;
}
divSchemes
{
    default none;
    div(phi,U) Gauss upwind;
    div(phi,T) Gauss upwind;
    div(Ji,hsi) Gauss upwind;
    div(phi,Yi_h) Gauss balanced;
    div(Jc,Yi) Gauss linear;
    div((gas::mu*dev2(grad(U).T()))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""
)

DEFAULT_FV_SOLUTION = parse_foam_text(
    """
solvers
{
    // PIMPLE の指定。SIMPLE では p と U の tolerance の上限が 1e-9。
    p { solver PCG; preconditioner diagonal; tolerance 1e-9; relTol 0.1; }
    pFinal { $p; relTol 0; }
    U { solver PBiCGStab; preconditioner diagonal; tolerance 1e-7; relTol 0; }
    UFinal { $U; relTol 0; }
    T { solver PBiCGStab; preconditioner diagonal; tolerance 1e-7; relTol 1e-7; }
    TFinal { $T; relTol 0; }
    Yi { solver PBiCGStab; preconditioner diagonal; tolerance 1e-9; relTol 1e-7; }
    YiFinal { $Yi; relTol 0; }
}
PIMPLE
{
    momentumPredictor yes;
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
}
"""
)
