"""NetworkX graphs, Matplotlib figures and versioned JSON for reaction mechanisms."""

from __future__ import annotations

import json
import operator
from pathlib import Path

import numpy as np

from .reaction_rates import RATE_UNITS, equations, phase_models


def _networkx():
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError("Reaction networks require pip install 'pycatalyticfoam[network]'") from exc
    return nx


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Reaction plots require pip install 'pycatalyticfoam[network]'") from exc
    return plt


def reaction_network(mech, *, phase="both", element=None, state=None, threshold=0.0):
    nx = _networkx()
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be a fraction between 0 and 1")
    if threshold and state is None:
        raise ValueError("A positive threshold requires a state")
    graph = nx.DiGraph(schema_version=1, rate_units=RATE_UNITS.copy())
    for kind, model, names in phase_models(mech, phase):
        species_ids = {}
        for i, name in enumerate(names):
            is_gas = i < mech.gas.n_species
            species_phase = "gas" if is_gas else "surface"
            source = mech.gas if is_gas else model
            composition = {symbol: float(n) for symbol, n in zip(source.element_names, source.composition[i])
                           if n != 0}
            if element is not None and not any(e.casefold() == element.casefold() for e in composition):
                continue
            node = f"species:{species_phase}:{name}"
            species_ids[i] = node
            graph.add_node(node, kind="species", bipartite=0, phase=species_phase, name=name,
                           composition=composition)
        if model.kinetics is None or not species_ids:
            continue
        st = model.kinetics.stoich
        selected = list(species_ids)
        participates = (st.nu_reactants[selected] != 0) | (st.nu_products[selected] != 0)
        indices = np.flatnonzero(participates.any(axis=0)).tolist()
        if not indices:
            continue
        eqs = equations(model, names)
        reversible = model.kinetics.reversible.tolist()
        rates = mech.reaction_rates(state, phase=kind) if state is not None else None
        peak = max(abs(rates[j]["net"]) for j in indices) if rates is not None else 0
        for j in indices:
            rate_data = {}
            if rates is not None:
                row = rates[j]
                if threshold and (peak == 0 or abs(row["net"]) < threshold * peak):
                    continue
                rate_data = {key: row[key] for key in ("forward", "reverse", "net", "unit")}
            reaction = f"reaction:{kind}:{j}"
            graph.add_node(reaction, kind="reaction", bipartite=1, phase=kind, index=j, equation=eqs[j],
                           reversible=reversible[j], **rate_data)
            for i in np.flatnonzero(st.nu_reactants[:, j] + st.nu_products[:, j]):
                if i not in species_ids:
                    continue
                species = species_ids[i]
                for source, target, direction, coeff in (
                    (species, reaction, "reactant", st.nu_reactants[i, j]),
                    (reaction, species, "product", st.nu_products[i, j]),
                ):
                    if coeff:
                        graph.add_edge(source, target, direction=direction, coefficient=float(coeff), **rate_data)
                        if rates is not None:
                            graph.edges[source, target]["flux"] = float(coeff) * rate_data["net"]
    if threshold:
        graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def write_network_json(graph, path):
    """Write a reaction_network() DiGraph as UTF-8 JSON (schema_version = 1).

    Top-level keys are `schema_version` (integer), `rate_units` (phase -> unit),
    `nodes` and `edges` (arrays). Gas rates use kmol/(m³·s), surface rates
    kmol/(m²·s), including fluxes of gas species in surface reactions.

    Every node has `id`, `kind`, `bipartite` (species 0, reaction 1) and `phase`
    ("gas" or "surface"). Species IDs are "species:<phase>:<name>" and have
    `name` and `composition` (element symbol -> nonzero atom count). Reaction
    IDs are "reaction:<phase>:<index>" and have a zero-based, phase-local
    `index`, the full `equation` and a boolean `reversible`.

    Edges have `source` and `target` node IDs, a positive dimensionless
    `coefficient` and `direction` ("reactant" for species -> reaction,
    "product" for reaction -> species). These endpoints always follow the
    written equation. With a state, reactions and their edges also carry
    `forward`, `reverse`, `net` (signed in the written direction), and `unit`.
    An edge's additional `flux` is coefficient × net along source -> target,
    in the same unit. Without a state the rate and flux fields are omitted.

    Example: `write_network_json(mech.reaction_network(element="O"), "oxygen.json")`.
    """
    data = {
        "schema_version": graph.graph["schema_version"],
        "rate_units": graph.graph["rate_units"],
        "nodes": [dict(id=node, **attrs) for node, attrs in graph.nodes(data=True)],
        "edges": [dict(source=s, target=t, **attrs) for s, t, attrs in graph.edges(data=True)],
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def _reaction_label(data):
    return f"{data['phase'][0].upper()}{data['index'] + 1}"


def _display_equation(row):
    return row["equation"].replace("<=>", "⇌").replace("=>", "→")


def plot_rop(mech, species, state, *, phase="both", top_n=10, save=None):
    plt = _pyplot()
    top_n = operator.index(top_n)
    if top_n < 1:
        raise ValueError("top_n must be a positive integer")
    panels = {}
    for row in mech.rop(species, state, phase=phase):
        panels.setdefault(row["phase"], []).append(row)
    if not panels:
        panels[phase] = []
    for kind, rows in panels.items():
        panels[kind] = sorted((r for r in rows if r["contribution"] != 0),
                              key=lambda r: abs(r["contribution"]), reverse=True)[:top_n]
    height = sum(1.7 + 0.37 * max(len(rows), 1) for rows in panels.values())
    fig, axes = plt.subplots(len(panels), 1, squeeze=False, figsize=(9, height + 0.65), layout="constrained",
                             height_ratios=[1.5 + len(rows) for rows in panels.values()])
    label = f"{species[1]} ({species[0]})" if isinstance(species, tuple) else species
    fig.suptitle(f"{label}  ·  Rate of production\n{float(state['T']):g} K  ·  {float(state['p']):g} Pa",
                 fontweight="bold")
    for ax, (kind, rows) in zip(axes[:, 0], panels.items()):
        ax.set_title(f"{kind.capitalize()} reactions", loc="left")
        if not rows:
            ax.text(0.5, 0.5, "No nonzero contributions", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        values = [r["contribution"] for r in rows]
        ax.barh(range(len(rows)), values, height=0.56, color=["#087d75" if v > 0 else "#bc5336" for v in values])
        ax.set_yticks(range(len(rows)), [f"{_reaction_label(r)}   {_display_equation(r)}" for r in rows])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.axvline(0, color="#394957", linewidth=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"Net contribution [{RATE_UNITS[kind]}]")
    if save is not None:
        fig.savefig(save, dpi=160)
    return fig


def plot_network(mech, *, phase="both", element=None, state=None, threshold=0.0, save=None):
    nx, plt = _networkx(), _pyplot()
    graph = mech.reaction_network(phase=phase, element=element, state=state, threshold=threshold)
    # Keep layout independent of kinetics. Shell layout also works without SciPy for large mechanisms.
    if len(graph) < 500:
        pos = nx.spring_layout(graph.to_undirected(as_view=True), seed=12, weight=None)
    else:
        shells = [[n for n, d in graph.nodes(data=True) if d["bipartite"] == part] for part in (0, 1)]
        pos = nx.shell_layout(graph, nlist=[s for s in shells if s])
    reactions = [d for _, d in graph.nodes(data=True) if d["kind"] == "reaction"]
    if 0 < len(reactions) <= 12:
        fig, (ax, key) = plt.subplots(1, 2, width_ratios=(1.65, 1), figsize=(12, 6.5), layout="constrained")
        key.set_axis_off()
        key.text(0, 0.96, "Reactions", va="top", fontsize=11, fontweight="bold")
        entries = [f"{_reaction_label(r)}    {_display_equation(r)}" for r in reactions]
        key.text(0, 0.88, "\n\n".join(entries), va="top", fontsize=9, linespacing=1.15)
    else:
        fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
    title = f"{element} reaction network" if element is not None else "Reaction network"
    fig.suptitle(title, fontweight="bold")
    colors = {"gas": "#26648a", "surface": "#9b542b"}
    sizes = {n: max(1100, (8 + 5.3 * len(d["name"])) ** 2) if d["kind"] == "species" else 580
             for n, d in graph.nodes(data=True)}
    peaks = {}
    for node in reactions:
        if "net" in node:
            kind = node["phase"]
            peaks[kind] = max(peaks.get(kind, 0), abs(node["net"]))
    edges, widths = [], []
    for s, t, data in graph.edges(data=True):
        net = data.get("net", 0)
        reaction = t if data["direction"] == "reactant" else s
        peak = peaks.get(graph.nodes[reaction]["phase"], 0)
        edges.append((t, s) if net < 0 else (s, t))
        relative = abs(net) / peak if peak else 0
        widths.append(0.65 + 4 * relative if state is not None else 1.0)
    nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=edges, width=widths, edge_color="#667884",
                           node_size=list(sizes.values()), nodelist=list(graph), arrowsize=15,
                           connectionstyle="arc3,rad=0.08")
    for kind, color in colors.items():
        for category, shape in (("species", "o"), ("reaction", "s")):
            nodes = [n for n, d in graph.nodes(data=True) if d["kind"] == category and d["phase"] == kind]
            if not nodes:
                continue
            species = category == "species"
            nx.draw_networkx_nodes(graph, pos, ax=ax, nodelist=nodes, node_color="white" if species else color,
                                   edgecolors=color, linewidths=1.5, node_shape=shape,
                                   node_size=[sizes[n] for n in nodes], label=f"{kind.capitalize()} {category}")
            labels = {n: graph.nodes[n]["name"] if species else _reaction_label(graph.nodes[n]) for n in nodes}
            nx.draw_networkx_labels(graph, pos, ax=ax, labels=labels, font_size=9,
                                    font_color=color if species else "white")
    if graph:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=4, frameon=False,
                  markerscale=0.4, fontsize=9)
    else:
        ax.text(0.5, 0.5, "No matching species or reactions", transform=ax.transAxes, ha="center")
    if state is not None:
        caption = f"{float(state['T']):g} K  ·  {float(state['p']):g} Pa  ·  threshold {threshold:g}"
        if peaks:
            scales = "   |   ".join(f"{p} {v:.3g} {RATE_UNITS[p]}" for p, v in peaks.items())
            caption += f"\nMaximum |net rate| by phase: {scales}"
        ax.set_title(caption, fontsize=10)
    ax.margins(0.15)
    ax.set_axis_off()
    if save is not None:
        fig.savefig(save, dpi=160)
    return fig, graph
