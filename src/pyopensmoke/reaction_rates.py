"""Single-state tables of elementary rates and species production, in mechanism order."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from .constants import R_J_KMOL
from .mechanism import reaction_equation

RATE_UNITS = {"gas": "kmol/(m³·s)", "surface": "kmol/(m²·s)"}


def phase_models(mech, phase):
    """Yield the reaction phase, model and species in stoichiometric row order."""
    if phase not in ("gas", "surface", "both"):
        raise ValueError("phase must be 'gas', 'surface' or 'both'")
    if phase in ("gas", "both"):
        yield "gas", mech.gas, mech.gas.species_names
    surface = mech.surface
    if phase in ("surface", "both") and surface is not None:
        yield "surface", surface, surface.gas_species_names + surface.site_species_names


def equations(model, names):
    if model.reaction_equations is not None:
        return model.reaction_equations
    kin = model.kinetics
    st = kin.stoich
    return [reaction_equation(names, st.nu_reactants[:, j], st.nu_products[:, j], rev)
            for j, rev in enumerate(kin.reversible.tolist())]


def _positive_scalar(value, like, field):
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if value.ndim != 0 or not torch.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite scalar")
    return value.reshape(1)


def _vector(value, names, like, field):
    if isinstance(value, Mapping):
        unknown = value.keys() - set(names)
        if unknown:
            raise ValueError(f"Unknown names in {field}: {sorted(unknown)}")
        value = [value.get(name, 0.0) for name in names]
    v = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if v.shape != (len(names),) or not torch.isfinite(v).all() or (v < 0).any():
        raise ValueError(f"{field} must contain {len(names)} finite, nonnegative values")
    return v


def _check_fractions(sums, field):
    if not torch.allclose(sums, torch.ones_like(sums), rtol=0, atol=1e-6):
        raise ValueError(f"{field} fractions must sum to 1 in each phase")


@torch.no_grad()
def reaction_rates(mech, state, *, phase="both"):
    gas = mech.gas
    T = _positive_scalar(state["T"], gas.mw, "T")
    p = _positive_scalar(state["p"], gas.mw, "p")
    X = _vector(state["X"], gas.species_names, gas.mw, "X")
    _check_fractions(X.sum(), "X")
    c = X[None, :] * (p / (R_J_KMOL * T))[:, None]
    rows = []
    for kind, model, names in phase_models(mech, phase):
        if model.kinetics is None or model.kinetics.n_reactions == 0:
            continue
        if kind == "gas":
            rates = gas.directional_reaction_rates(T, p, c)
        else:
            if "z" not in state:
                raise ValueError("Surface reaction rates require site coverages in state['z']")
            z = _vector(state["z"], model.site_species_names, gas.mw, "z")
            totals = torch.zeros_like(model.site_density).index_add(0, model.site_phase, z)
            _check_fractions(totals, "z")
            gamma = _vector(state.get("Gamma", model.site_density), model.phase_names, gas.mw, "Gamma")
            if (gamma <= 0).any():
                raise ValueError("Gamma must be positive in each site phase")
            rates = model.directional_reaction_rates(T, p, c, z[None, :], gamma[None, :])
        values = torch.stack(rates, dim=-1)[0].cpu()
        if not torch.isfinite(values).all():
            raise ValueError(f"Nonfinite {kind} reaction rate at the supplied state and mechanism dtype")
        reactions = zip(equations(model, names), values.tolist(), strict=True)
        for j, (equation, (forward, reverse, net)) in enumerate(reactions):
            rows.append({"phase": kind, "index": j, "equation": equation, "unit": RATE_UNITS[kind],
                         "forward": forward, "reverse": reverse, "net": net})
    return rows


def rop(mech, species, state, *, phase="both"):
    site_names = mech.surface.site_species_names if mech.surface is not None else []
    species_groups = (("gas", mech.gas.species_names), ("surface", site_names))
    matches = [(p, i) for p, names in species_groups for i, name in enumerate(names)
               if species == name or species == (p, name)]
    if not matches:
        raise ValueError(f"Unknown species {species!r}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous species {species!r}. Use ('gas', name) or ('surface', name)")
    species_phase, index = matches[0]

    rows = []
    for kind, model, _ in phase_models(mech, phase):
        if model.kinetics is None or (kind == "gas" and species_phase == "surface"):
            continue
        i = index if species_phase == "gas" else mech.gas.n_species + index
        st = model.kinetics.stoich
        phase_rows = []
        for rate in reaction_rates(mech, state, phase=kind):
            j = rate["index"]
            reactant, product = st.nu_reactants[i, j], st.nu_products[i, j]
            if reactant or product:
                nu = float(product - reactant)
                phase_rows.append({"phase": kind, "index": j, "equation": rate["equation"], "unit": rate["unit"],
                                   "nu": nu, "contribution": nu * rate["net"]})
        production = math.fsum(r["contribution"] for r in phase_rows if r["contribution"] > 0)
        for row in phase_rows:
            row["fraction"] = row["contribution"] / production if production else None
        rows.extend(phase_rows)
    return rows
