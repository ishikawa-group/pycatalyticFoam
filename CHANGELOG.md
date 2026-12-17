# Changelog

## Unreleased

- Add `pyopenfuelcell`, a PyTorch port of the openFuelCell2 planar examples: SOFC, SOEC, SOFC_surface,
  SOFC_CO_H2, SOFC_X, HTPEMFC, HTPEMEC, PEMFC, PEMEC, PEMFC_surface, hydrogenPump, CHT and the LIB_DFN and LIB_NP
  lithium-ion batteries. `pycatalyticfoam.FuelCell` and `pycatalyticfoam.Electrolyzer` load it on first use.
  The defaults correct inconsistencies in the upstream inputs; the `upstream_*` solver arguments reproduce the
  tutorial settings for comparison with openFuelCell2.
- Add `pyopenfoam.linesolve`: PCG and BiCGStab for LDU matrices with separable and line preconditioners. On CUDA
  the Krylov iterations replay as CUDA graphs (`cuda_graph=False` turns this off).
- Add `pyopenfoam.subset` for region submeshes, cell zones in `FvMesh` and blockMesh, and `make_field`.

## 0.1.0

- Initial release.
- Steady solves conserve total enthalpy by default when energy, mass diffusion
  in the energy equation, consistent diffusion and balanced species transport
  are all enabled. Set `conservative_enthalpy=False` for the temperature equation.
- Transient runs and steps default to balanced species transport with automatic
  consistent diffusion. The positive face increment is bounded by the donor
  mass fraction as in steady solves. The correction outflow is limited by the
  available species mass unless `limit_ba_correction=False` is set.
  Explicit `limiter_strategy=None` selects `fvSchemes`.
  Unsupported combinations such as active ISAT revert to `fvSchemes` with a
  warning. Transient energy transport uses the temperature equation.
- The bundled cases and Python API use linear pressure and velocity gradients,
  corrected Laplacians and a shared linear interpolation for the diffusion
  correction. The sphere tutorial uses one extra pressure correction for mesh
  non-orthogonality. Pressure uses PCG and transport uses PBiCGStab, both with
  diagonal (Jacobi) preconditioning. Both pressure corrections use an absolute
  tolerance of `1e-9`. The relative tolerance is `0.1` for SIMPLE and intermediate
  PIMPLE pressure solves and zero for the final PIMPLE pressure correction.
- SIMPLE and PIMPLE solve for pressure relative to a reference to preserve
  small pressure drops. Thermodynamic density and the transient pressure
  derivative use absolute pressure.
- `Gauss balanced` identifies the species convection scheme in pycatalyticFoam
  dictionaries. When BA is disabled this entry uses `Gauss limitedLinear01 1`.
  Overrides of the case discretization and SIMPLE tolerance caps issue warnings
  even with `verbose=False`.
