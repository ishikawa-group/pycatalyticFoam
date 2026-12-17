"""`isatOptions`（solverOptions の ``ISAT`` 辞書）の読み込み。

項目名と既定値は上流 `solver/isat/readOptions_ISAT_Homo.H` / `readOptions_ISAT_Hetero.H` の
``lookupOrDefault`` そのもの（チュートリアルの注釈 "[default: …]" ではない。例：maxHeightCoeff は 20）。
必須は ``ISAT``、ISAT on のとき ``scalingFactors``/``scalingErrors`` の ``T`` と ``others``。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

_TRUE = {"on", "yes", "true", "y", "t", "1"}
_FALSE = {"off", "no", "false", "n", "f", "0", "none"}


def _switch(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().strip('"').lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"ISAT: {key} は Switch（on/off）: {value!r}")


def _word(value: Any) -> str:
    return str(value).strip().strip('"')


@dataclass
class IsatPhaseOptions:
    """``ISAT/Homogeneous`` または ``ISAT/Heterogeneous`` の 1 ブロック（上流の名前のまま）。"""

    ISAT: bool = False
    tolerance: float = 1e-4
    numberSubSteps: int = 1
    maxSizeMRU: int = 100
    maxSizeMFU: int = 100
    maxSizeBT: int = 100000
    maxSearchMRU: int = 10
    maxSearchMFU: int = 30
    searchMRU: bool = True
    searchMFU: bool = True
    searchBruteForce: bool = False
    clearingIfFull: bool = False
    cleanAndBalance: bool = True
    maxTimeOldCoeff: float = 0.7
    maxGrowCoeff: float = 0.5
    maxHeightCoeff: float = 20.0
    minUsedCoeff: float = 0.01
    balanceFactorRetrieve: float = 2.0  # 上流でも未使用
    balanceFactorAddition: float = 0.1
    luFactorization: str = "Partial"
    qrFactorization: str = "Full"
    scalingFactors: dict = field(default_factory=dict)
    scalingErrors: dict = field(default_factory=dict)

    # --- 上流の整数コード ---
    @property
    def lu_solver(self) -> int:
        """luFactorization：Full → 0、Partial → 1（`luSolver*_ISAT`）。"""
        return 0 if self.luFactorization == "Full" else 1

    @property
    def qr_type(self) -> int:
        """qrFactorization：Full → 0、Partial → 1、NoPivoting → 2（`qrSolver_ISAT`）。"""
        return {"Full": 0, "Partial": 1, "NoPivoting": 2}[self.qrFactorization]

    # --- スケーリング ---
    def heterogeneous_scaling(self, gas_species: Sequence[str], site_species: Sequence[str],
                              n_site_phases: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """不均一（触媒セル）の (scaling_factors, scaling_errors)。長さ NEQ = NG+1+NP+NS+1。

        並びは [Y_gas(NG), mass, Γ(NP), z_site(NS), T]（`chemistryHeterogeneous_ISAT.H` の y0）。
        scaling_factors は辞書の値の逆数（φ = y·sF）、scaling_errors は値そのもの（誤差の重み B）。
        ``mass``・``gamma`` は省略時 1（他は ``others``）。
        """
        ng, ns, npp = len(gas_species), len(site_species), int(n_site_phases)
        neq = ng + 1 + npp + ns + 1
        sf_d, se_d = self.scalingFactors, self.scalingErrors
        sf = np.ones(neq)
        se = np.ones(neq)
        for i, name in enumerate(gas_species):
            sf[i] = 1.0 / float(sf_d.get(name, _required(sf_d, "others", "scalingFactors")))
            se[i] = float(se_d.get(name, _required(se_d, "others", "scalingErrors")))
        sf[ng] = 1.0 / float(sf_d.get("mass", 1.0))
        se[ng] = float(se_d.get("mass", 1.0))
        for i in range(npp):
            sf[ng + 1 + i] = 1.0 / float(sf_d.get("gamma", 1.0))
            se[ng + 1 + i] = float(se_d.get("gamma", 1.0))
        base = ng + 1 + npp
        for i, name in enumerate(site_species):
            sf[base + i] = 1.0 / float(sf_d.get(name, _required(sf_d, "others", "scalingFactors")))
            se[base + i] = float(se_d.get(name, _required(se_d, "others", "scalingErrors")))
        sf[neq - 1] = 1.0 / float(_required(sf_d, "T", "scalingFactors"))
        se[neq - 1] = float(_required(se_d, "T", "scalingErrors"))
        return sf, se

    def homogeneous_scaling(self, gas_species: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """均一（触媒に接しないセル）の (scaling_factors, scaling_errors)。並びは [Y_gas(NG), T]。"""
        ng = len(gas_species)
        sf_d, se_d = self.scalingFactors, self.scalingErrors
        sf = np.ones(ng + 1)
        se = np.ones(ng + 1)
        for i, name in enumerate(gas_species):
            sf[i] = 1.0 / float(sf_d.get(name, _required(sf_d, "others", "scalingFactors")))
            se[i] = float(se_d.get(name, _required(se_d, "others", "scalingErrors")))
        sf[ng] = 1.0 / float(_required(sf_d, "T", "scalingFactors"))
        se[ng] = float(_required(se_d, "T", "scalingErrors"))
        return sf, se


def _required(d: Mapping, key: str, where: str):
    if key not in d:
        raise KeyError(f"ISAT: {where} に {key} がない（上流でも必須）")
    return d[key]


@dataclass
class IsatOptions:
    """``ISAT { Homogeneous {…} Heterogeneous {…} }`` 全体。"""

    Homogeneous: IsatPhaseOptions = field(default_factory=IsatPhaseOptions)
    Heterogeneous: IsatPhaseOptions = field(default_factory=IsatPhaseOptions)

    @property
    def homogeneous(self) -> IsatPhaseOptions:
        return self.Homogeneous

    @property
    def heterogeneous(self) -> IsatPhaseOptions:
        return self.Heterogeneous

    def mass_fractions_tol(self, default: float = 1e-8) -> float:
        """上流の副作用：均一 ISAT が on だと ``massFractionsTol = tolerance(Homogeneous)`` に書き換わり、
        不均一側の ``normalizeMassAndSiteFractions`` にも効く。"""
        return self.Homogeneous.tolerance if self.Homogeneous.ISAT else default


_INT_KEYS = {"numberSubSteps", "maxSizeMRU", "maxSizeMFU", "maxSizeBT", "maxSearchMRU", "maxSearchMFU"}
_BOOL_KEYS = {"searchMRU", "searchMFU", "searchBruteForce", "clearingIfFull", "cleanAndBalance"}
_WORD_KEYS = {"luFactorization", "qrFactorization"}


def read_phase_options(d: Mapping, name: str = "") -> IsatPhaseOptions:
    if "ISAT" not in d:
        raise KeyError(f"ISAT/{name}: ISAT（on/off）がない（上流でも必須）")
    opts = IsatPhaseOptions(ISAT=_switch(d["ISAT"], "ISAT"))
    if not opts.ISAT:
        return opts  # 上流は off なら他を読まない
    unknown = set(d) - {f.name for f in fields(IsatPhaseOptions)}
    if unknown:
        raise NotImplementedError(f"ISAT/{name}: unsupported settings {sorted(unknown)}")
    for f in fields(IsatPhaseOptions):
        key = f.name
        if key == "ISAT" or key not in d:
            continue
        value = d[key]
        if key in _INT_KEYS:
            value = int(value)
        elif key in _BOOL_KEYS:
            value = _switch(value, key)
        elif key in _WORD_KEYS:
            value = _word(value)
        elif key in ("scalingFactors", "scalingErrors"):
            value = {str(k): float(v) for k, v in dict(value).items()}
        else:
            value = float(value)
        setattr(opts, key, value)
    if opts.luFactorization not in ("Partial", "Full"):
        raise ValueError(f"ISAT/{name}: luFactorization は Partial || Full: {opts.luFactorization}")
    if opts.qrFactorization not in ("NoPivoting", "Partial", "Full"):
        raise ValueError(f"ISAT/{name}: qrFactorization は NoPivoting || Partial || Full: {opts.qrFactorization}")
    for sub in ("scalingFactors", "scalingErrors"):
        if sub not in d:
            raise KeyError(f"ISAT/{name}: {sub} がない（上流でも必須）")
        for key in ("T", "others"):
            _required(getattr(opts, sub), key, f"{name}/{sub}")
    return opts


def read_isat_options(foam_dict: Mapping) -> IsatOptions:
    """``solverOptions``（``ISAT`` を含む）または ``ISAT`` 辞書そのものから読む。"""
    d = foam_dict["ISAT"] if "ISAT" in foam_dict and isinstance(foam_dict["ISAT"], Mapping) else foam_dict
    return IsatOptions(Homogeneous=read_phase_options(d["Homogeneous"], "Homogeneous"),
                       Heterogeneous=read_phase_options(d["Heterogeneous"], "Heterogeneous"))


def read_isat_options_file(path) -> IsatOptions:
    """``constant/solverOptions`` か ``constant/isatOptions`` のファイルから読む。"""
    from pyopenfoam.foamfile import read_foam_file

    _, content = read_foam_file(path)
    return read_isat_options(content)
