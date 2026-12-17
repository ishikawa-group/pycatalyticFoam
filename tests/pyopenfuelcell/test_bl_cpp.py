"""境界層格子で C++ 版と照合した離散化の小さい 2 次元試験。"""

import pytest
import torch

from pyopenfoam import fvc, fvm
from pyopenfoam.fields import make_field
from pyopenfuelcell import FuelCell
from pyopenfuelcell.flow import limited_linear_weights
from pyopenfuelcell.potential import _harmonic_face_values


@pytest.mark.parametrize("direction", [1, -1])
def test_graded_face_interpolation_and_diffusion(direction):
    """線形な場と部分的に制限された場。上流側と下流側のセル幅が違う面を両向きに調べる。"""
    m = FuelCell.planar(dimension=2, cells_length=3, boundary_layer=True).regions["fuel"].mesh
    ni = m.n_internal_faces
    z = m.C[:, 2]
    faces = m.nf[:ni, 2].abs() > 0.99
    assert (m.weights[:ni][faces] - 0.5).abs().max() > 0.1
    field = make_field("z", m, z)
    torch.testing.assert_close(fvc.interpolate(field)[:ni], m.Cf[:ni, 2], rtol=0, atol=1e-16)
    torch.testing.assert_close(fvc.sn_grad(field, "corrected")[:ni][faces], m.nf[:ni, 2][faces],
                               rtol=0, atol=1e-12)

    # 勾配だけを 5/8 倍すると r = 2 × 5/8 − 1 = 1/4、limitedLinear 1 は線形と風上を半分ずつ使う。
    grad = torch.zeros_like(m.C)
    grad[:, 2] = 5 / 8
    flow = direction * m.Sf[:, 2]
    weights = limited_linear_weights(m, flow, z, grad, 1.0)
    upstream = torch.where(flow[:ni] > 0, z[m.own_int], z[m.neighbour])
    expected = 0.5 * (m.Cf[:ni, 2] + upstream)
    torch.testing.assert_close(fvc.interpolate(field, weights)[:ni][faces], expected[faces], rtol=0, atol=1e-16)


def test_current_through_graded_interface():
    """燃料流路と電極の境を導電率の異なる 2 材料の界面に見立て、厳密解の電流密度を再現する。"""
    cell = FuelCell.planar(dimension=2, cells_length=3, boundary_layer=True)
    m = cell.regions["fuel"].mesh
    channel = m.zone_mask("achannel")
    faces = channel[m.own_int] != channel[m.neighbour]
    assert int(faces.sum()) == cell.spec.cells_length
    z0 = -0.5 * cell.spec.electrolyte_thickness - cell.spec.anode_cl_thickness
    z0 -= cell.spec.anode_mpl_thickness + cell.spec.anode_thickness
    sigma = 1.0 + 19.0 * channel.to(m.dtype)  # S/m
    phi = make_field("phi", m, -8000.0 * (m.C[:, 2] - z0) / sigma)
    flux = (-fvm.laplacian(_harmonic_face_values(m, sigma), phi, "corrected")).flux()
    j = flux[:m.n_internal_faces][faces] / m.Sf[:m.n_internal_faces, 2][faces]
    torch.testing.assert_close(j, torch.full_like(j, 8000.0), rtol=1e-11, atol=0)


def test_thermal_sofc_dgm_mass_and_heat_mapping():
    """上流の熱・入口設定で、各内部面の DGM 補正の和と温度の写像を確認する。"""
    cell = FuelCell.planar(dimension=2, cells_length=6, boundary_layer=True)
    s = cell.solver(current_density=8000.0, thermal=True, fluid_options={"inlet_species": "fixedValue"},
                    thermal_options={"fluid_inlet_temperature": "upstream", "reaction_entropy": "upstream"})
    s.run(8)
    assert s.report()["T_max"] > s.T0
    for fl in s.fluids.values():
        assert torch.equal(fl.T, s.thermal.T.internal[fl.region.sub.cell_map])
        corr = fl.dgm_correction[:fl.mesh.n_internal_faces]
        assert corr.abs().max() > 0
        assert corr.sum(dim=1).abs().max() < 1e-12 * corr.abs().max()
