# pycatalyticFoam

A PyTorch-based reimplementation of [catalyticFoam](https://github.com/multiscale-catalysis-polimi/catalyticFoam) for
computational fluid dynamics (CFD) coupled with detailed microkinetic models of heterogeneous catalysis.

- CPU and GPU computing with PyTorch
- Steady-state and transient simulations
- Coupled gas-phase and surface chemistry with heat transfer
- Automated 2D and 3D reactor mesh generation
- Multiple catalysts with independent reaction mechanisms
- Planar fuel cells and electrolyzers (SOFC/SOEC, high- and low-temperature PEM, hydrogen pump) ported from
  openFuelCell2, plus a conjugate heat exchanger and lithium-ion battery models
- OpenFOAM and VTK compatibility

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/ishikawa-group/pycatalyticFoam.git
cd pycatalyticFoam
pip install .
```

For additional mesh generation, visualization, and analysis tools:

```bash
pip install ".[all]"
```

For GPU computing, install a CUDA-compatible version of PyTorch.

## Quick Start

```python
from pycatalyticfoam import CatalyticFoam

solver = CatalyticFoam.from_openfoam(
    "tutorials/case",
    device="cuda",
    mode="steady",
)

result = solver.run()

print(result.conversion("H2"))
result.write_vtk("results/")
```

Use `device="cpu"` for CPU computing or `mode="transient"` for time-dependent simulations.

## Reactor Generation

```python
from pycatalyticfoam import Reactor

reactor = Reactor.channel(
    dimension=2,
    length=0.1,
    height=0.005,
    mesh_size=0.0005,
)

reactor.view_mesh()
```

Supported reactor geometries: channel, tube, sphere, packed bed, and monolith.

Simulation results can also be visualized directly in VS Code using
[CFD Viewer](https://github.com/wakamiya0315/vscode-cfd-viewer).

## Fuel Cells and Electrolyzers

```python
from pycatalyticfoam import FuelCell

cell = FuelCell.planar(dimension=3, length=0.04, flow="co", device="cuda")
solver = cell.solver(current_density=8000.0, thermal=True)  # or voltage=0.7 [V]
solver.run(n_steps=240)
print(solver.report())
```

`FuelCell.planar(...)` and `Electrolyzer.planar(...)` build the planar openFuelCell2 examples. `cell_type` selects
`SOFC`, `SOEC`, `SOFC_surface`, `SOFC_CO_H2`, `HTPEMFC`, `HTPEMEC`, `PEMFC`, `PEMEC`, `PEMFC_surface` or
`hydrogenPump`. `pyopenfuelcell.HeatExchanger.planar(...)` builds `run/CHT`, and
`pyopenfuelcell.battery.LithiumIonBattery("LIB_DFN")` or `("LIB_NP")` the lithium-ion battery examples.
The defaults correct inconsistencies in the upstream inputs, so results can differ from openFuelCell2.
The `upstream_*` solver arguments reproduce the tutorial settings for comparison with openFuelCell2.

## License and Citation

pycatalyticFoam is distributed under the GPL-3.0-or-later License.
This project is derived from catalyticFoam, OpenFOAM, OpenSMOKE++, and openFuelCell2 and is not officially affiliated
with their developers.

If you use this software, please cite the original catalyticFoam publications:

- Maestri, M. and Cuoci, A. Chemical Engineering Science 96, 106–117 (2013). [DOI](https://doi.org/10.1016/j.ces.2013.03.048)
- Micale, D. et al. Chemie Ingenieur Technik 94, 634–651 (2022). [DOI](https://doi.org/10.1002/cite.202100196)
- Bracconi, M. et al. AIChE Journal 63, 95–104 (2017). [DOI](https://doi.org/10.1002/aic.15441) (ISAT)

If you use the fuel cell and electrolyzer models (`pyopenfuelcell`), please also cite openFuelCell2:

- Zhang, S. et al. Computer Physics Communications 298, 109092 (2024). [DOI](https://doi.org/10.1016/j.cpc.2024.109092)
