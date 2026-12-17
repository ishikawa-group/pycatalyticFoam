"""上流 example/case と同じ問題を、OpenFOAM のケースを使わず Python だけで組んで解く例。"""

from pathlib import Path

from pycatalyticfoam import CatalyticFoam
from pyopenfoam.meshgen import block_fv_mesh
from pyopensmoke import Mechanism

here = Path(__file__).parent
mesh = block_fv_mesh(here / "../case/system/blockMeshDict")
mech = Mechanism.from_opensmoke(here / "../case/kinetic/kinetics")

solver = CatalyticFoam.create(mesh, mech, inert_species="N2", case_dir=here / "results")
solver.set_initial_conditions(temperature=573.15, pressure=101325.0, velocity=(0, 0, 0), mass_fractions={"N2": 1.0})
solver.set_inlet("inlet", velocity=(1.0, 0, 0), temperature=573.15,
                 mass_fractions={"H2": 0.002985, "O2": 0.011845, "N2": 0.98517})
solver.set_outlet("outlet", pressure=101325.0)
solver.set_wall("inertWall")
solver.set_catalytic_wall("reactingWall", alfa_catalyst=10.0)
solver.set_time(end_time=0.5, delta_t=1e-8, max_co=0.05, write_interval=0.01)

result = solver.run()
print("H2 conversion:", result.conversion("H2"))
print("pressure drop [Pa]:", result.pressure_drop())
result.write_vtk(here / "results/vtk")
