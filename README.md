# pycatalyticFoam

A PyTorch-based reimplementation of [catalyticFoam](https://github.com/multiscale-catalysis-polimi/catalyticFoam) for
computational fluid dynamics (CFD) coupled with detailed microkinetic models of heterogeneous catalysis.

- CPU and GPU computing with PyTorch
- Steady-state and transient simulations
- Coupled gas-phase and surface chemistry with heat transfer
- Automated 2D and 3D reactor mesh generation
- Multiple catalysts with independent reaction mechanisms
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

## License and Citation

pycatalyticFoam is distributed under the GPL-3.0-or-later License.
This project is derived from catalyticFoam, OpenFOAM, and OpenSMOKE++ and is not officially affiliated with their
developers.

If you use this software, please cite the original catalyticFoam publications:

- Maestri, M. and Cuoci, A. Chemical Engineering Science 96, 106–117 (2013). [DOI](https://doi.org/10.1016/j.ces.2013.03.048)
- Micale, D. et al. Chemie Ingenieur Technik 94, 634–651 (2022). [DOI](https://doi.org/10.1002/cite.202100196)
- Bracconi, M. et al. AIChE Journal 63, 95–104 (2017). [DOI](https://doi.org/10.1002/aic.15441) (ISAT)
