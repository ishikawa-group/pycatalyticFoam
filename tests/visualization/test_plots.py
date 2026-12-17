from pathlib import Path

import numpy as np
import pytest

from pycatalyticfoam import Reactor
from pycatalyticfoam.solver import StepLog
from pycatalyticfoam.visualization import mesh_to_pyvista

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
pv = pytest.importorskip("pyvista")
pv.OFF_SCREEN = True
Image = pytest.importorskip("PIL.Image")

KINETICS = Path(__file__).resolve().parents[2] / "tutorials/case/kinetic/kinetics"


@pytest.fixture(params=[2, 3], ids=["planar", "3d"])
def case(request, tmp_path):
    r = Reactor.channel(
        dimension=request.param,
        length=0.006,
        height=0.002,
        width=0.002,
        cells=(6, 3) if request.param == 2 else (6, 3, 3),
    )
    r.set_catalysts(regions=[(0, 0.5, KINETICS)])
    s = r.create_solver(inert_species="N2", case_dir=tmp_path, verbose=False)
    s.set_initial_conditions(
        temperature=573.0, velocity=(0.02, 0, 0), mass_fractions={"H2": 0.01, "N2": 0.99}
    )
    s.set_inlet(velocity=0.02, temperature=573.0, mass_fractions={"N2": 1})
    s.set_outlet()
    s.initialize()
    s.history = [
        StepLog(i * 0.01, 0.01, 0.3, residuals={"p": [0.1 / i, 0.01 / i]}, monitors={"conversion": 0.2 * i})
        for i in (1, 2, 3)
    ]
    return r, s.result()


def assert_image(obj, path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
        assert rgb.shape[1] >= 100
        assert np.any(rgb.std(axis=(0, 1)) > 3)
    if isinstance(obj, pv.Plotter):
        obj.close()
    else:
        import matplotlib.pyplot as plt

        plt.close(obj)


@pytest.mark.parametrize("method", ["view", "view_mesh", "view_catalysts", "view_boundaries"])
def test_geometry_images(case, method, tmp_path):
    path = tmp_path / "geometry.png"
    assert_image(getattr(case[0], method)(show=False, save=path), path)


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("plot", ("H2",), {"fraction": "mole"}),
        ("plot", ("velocity",), {}),
        ("plot_coverage", ("CO(s)",), {}),
        ("plot_rate", (0,), {}),
        ("plot_vectors", (), {}),
        ("plot_streamlines", (), {}),
        ("plot_slice", ("temperature",), {"normal": "x"}),
        ("plot_profile", (["pressure", "H2"],), {"average": "mass_flux", "n_samples": 4}),
        ("plot_history", (["p", "conversion"],), {}),
    ],
)
def test_result_images(case, method, args, kwargs, tmp_path):
    path = tmp_path / "field.png"
    fig = getattr(case[1], method)(*args, **kwargs, show=False, save=path)
    if method == "plot_history":
        np.testing.assert_array_equal(fig.axes[0].lines[1].get_ydata(), [0.01, 0.005, 0.01 / 3])
        assert fig.axes[0].get_yscale() == "log"
    assert_image(fig, path)


def test_pyvista_matches_xml_and_profile_integrals(case, tmp_path):
    _, res = case
    m = res.mesh
    if m.empty_directions:
        path = tmp_path / "midplane.png"
        cut = res.plot_slice("temperature", normal="y", show=False, save=path)
        assert cut.axes[0].collections[0].get_array().size == m.n_cells
        assert_image(cut, path)
    vtk = mesh_to_pyvista(m, {"T": res.temperature})
    disk = pv.read(res.write_vtk(tmp_path))
    np.testing.assert_allclose(vtk.cell_data["T"], disk.cell_data["T"])
    np.testing.assert_allclose(vtk.compute_cell_sizes().cell_data["Volume"], m.V, rtol=1e-8)
    np.testing.assert_allclose(disk.compute_cell_sizes().cell_data["Volume"], m.V, rtol=1e-8)
    z = m.C[:, 2]
    res.solver.T.internal = 300 + 1e4 * z
    res.solver.U.internal[:, 0] = z
    res.solver.rho.cells[:] = 1 + 1e3 * z
    for average in ("area", "mass_flux"):
        w = m.V if average == "area" else m.V * z * res.density
        expected = float((w * res.temperature).sum() / w.sum())
        fig = res.plot_profile(fields=["temperature"], average=average, n_samples=5, show=False)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), expected, rtol=1e-8)
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_time_directory_gif(case, tmp_path):
    _, res = case
    s = res.solver
    s.time = 0.02
    s.T.internal[:] = 600
    s.write()
    s.time = 0.003
    s.T.internal[:] = 500
    s.write()
    path = tmp_path / "history.gif"
    fig = res.animate(fps=3, directory=tmp_path, save=path, show=False)
    with Image.open(path) as im:
        assert im.n_frames == 2
    assert s.time == 0.003 and float(res.temperature.mean()) == 500
    fig.reactor_animation._func(0)
    assert "0.003" in fig.axes[0].get_title()
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_foam_reader_and_meridional_views(tmp_path):
    r = Reactor.tube(length=0.006, diameter=0.002, cells=(8, 3))
    r.write(tmp_path)
    g = pv.OpenFOAMReader(tmp_path / "reactor.foam").read()["internalMesh"]
    assert g.n_cells == r.mesh.n_cells
    assert g.triangulate().volume == pytest.approx(float(r.mesh.V.sum()), rel=1e-6)
    path = tmp_path / "meridian.png"
    fig = r.view_mesh(show=False, save=path)
    assert fig.axes[0].get_ylabel() == "z [m]"
    assert_image(fig, path)
