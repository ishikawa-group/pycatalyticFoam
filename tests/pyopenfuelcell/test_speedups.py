"""結果を変えない高速化（``reuse_fluid_properties``・``lazy_electric_flux``）は、切っても入れても結果が全く同じ。

別の例題の移植（面の電気化学、利用率からの入口の速度、複数の反応など）で「流体の状態は連成の 2 回目以降は変わらない」
「面の電流はステップの最後まで変わらない」という前提が崩れたら、この試験で分かる。
"""

import pytest

from pyopenfuelcell import Electrolyzer, FuelCell


def _run(cell_type, thermal, properties=None, **kw):
    cls = Electrolyzer if cell_type.endswith("EC") else FuelCell
    props = properties() if properties is not None else None
    s = cls.planar(cell_type=cell_type, dimension=2, cells_length=8, properties=props).solver(thermal=thermal, **kw)
    s.run(15)
    out = [r[k] for r in s.history for k in sorted(r) if isinstance(r[k], float) and k != "wall_s"]
    if "phiI" in s.electric:
        out += s.electric["phiI"].phi.internal.tolist()
    out += s.fluids["air"].Y.flatten().tolist() + s.fluids["fuel"].Y.flatten().tolist()
    if thermal:
        out += s.thermal.T.internal.tolist()
    return out


@pytest.mark.parametrize("cell_type", ["SOFC", "SOEC", "HTPEMFC", "HTPEMEC"])
@pytest.mark.parametrize("thermal", [False, True])
def test_speedups_do_not_change_results(cell_type, thermal):
    on = _run(cell_type, thermal)
    off = _run(cell_type, thermal, reuse_fluid_properties=False, lazy_electric_flux=False)
    assert on == off


@pytest.mark.parametrize("cell_type", ["SOFC_surface", "SOFC_CO_H2", "SOFC_X"])
@pytest.mark.parametrize("thermal", [False, True])
def test_speedups_do_not_change_results_of_other_examples(cell_type, thermal):
    """面反応・CO と H2 の 2 反応と水性ガスシフト・利用率からの入口の速度でも、省略で結果が変わらない。"""
    from pyopenfuelcell import sofc_x_properties

    kw = {"cell_type": "SOFC", "properties": sofc_x_properties} if cell_type == "SOFC_X" else {"cell_type": cell_type}
    on = _run(thermal=thermal, **kw)
    off = _run(thermal=thermal, reuse_fluid_properties=False, lazy_electric_flux=False, **kw)
    assert on == off


@pytest.mark.parametrize("thermal", [False, True])
def test_speedups_do_not_change_potentiostatic_results(thermal):
    on = _run("SOFC", thermal, voltage=0.7)
    off = _run("SOFC", thermal, voltage=0.7, reuse_fluid_properties=False, lazy_electric_flux=False)
    assert on == off


def test_nonorth_correction_auto_only_on_orthogonal_meshes():
    """``nonorth_correction="auto"``：平板の格子（直交）では補正を省き、歪んだ格子では補正を残す。"""
    import torch

    from pyopenfoam.meshgen import block_fv_mesh
    from pyopenfuelcell.regions import laplacian_scheme

    cell = FuelCell.planar(dimension=3, cells_length=4, boundary_layer=True)
    assert laplacian_scheme(cell.mesh, "auto") == "uncorrected"
    assert all(laplacian_scheme(r.mesh, "auto") == "uncorrected" for r in cell.regions.values())
    assert laplacian_scheme(cell.mesh, "always") == "corrected"
    skew = block_fv_mesh({"vertices": [(0, 0, 0), (1, 0, 0), (1.3, 1, 0), (0.3, 1, 0),
                                       (0, 0, 1), (1, 0, 1), (1.3, 1, 1), (0.3, 1, 1)],
                          "blocks": ["hex", [0, 1, 2, 3, 4, 5, 6, 7], (3, 3, 1), "simpleGrading", (1, 1, 1)],
                          "boundary": {}}, dtype=torch.float64)
    assert laplacian_scheme(skew, "auto") == "corrected"
    with pytest.raises(ValueError):
        laplacian_scheme(skew, "never")


def test_nonorth_correction_auto_changes_results_only_at_roundoff_level():
    """直交の格子の補正は丸め誤差だけなので、省いても（既定）SOFC の電圧の差は 40 ステップで相対 1e-7 未満（立ち上がりの途中）。"""
    cls = FuelCell
    a = cls.planar(dimension=2, cells_length=8).solver(nonorth_correction="always")
    b = cls.planar(dimension=2, cells_length=8).solver()
    a.run(40)
    b.run(40)
    assert a.fluids["air"]._sn == "corrected" and a.electric["phiI"]._sn == "corrected"
    assert a.thermal is None or a.thermal._sn == "corrected"
    assert b.fluids["air"]._sn == "uncorrected" and b.electric["phiI"]._sn == "uncorrected"
    assert b.history[-1]["voltage"] == pytest.approx(a.history[-1]["voltage"], rel=1e-7)


def test_nonorth_correction_reaches_heat_exchanger():
    """熱交換器（CHT）の solver も ``nonorth_correction`` を流体と熱の両方に渡す。"""
    from pyopenfuelcell import HeatExchanger

    a = HeatExchanger.planar(dimension=2, cells_length=8).solver(nonorth_correction="always")
    b = HeatExchanger.planar(dimension=2, cells_length=8).solver()
    assert all(fl._sn == "corrected" for fl in a.fluids.values()) and a.thermal._sn == "corrected"
    assert all(fl._sn == "uncorrected" for fl in b.fluids.values()) and b.thermal._sn == "uncorrected"


def test_nonorth_correction_reaches_pem_membrane_water():
    """PEMFC の膜の溶存水の式も電位と同じ非直交補正を使う（上流 phiI/fvSchemes は corrected）。"""
    a = FuelCell.planar(cell_type="PEMFC", dimension=2, cells_length=8).solver(nonorth_correction="always")
    b = FuelCell.planar(cell_type="PEMFC", dimension=2, cells_length=8).solver()
    assert a.membrane.sn == "corrected" and b.membrane.sn == "uncorrected"
