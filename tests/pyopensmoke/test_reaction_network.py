"""Single-state rates, production analysis, graph topology and the viewer interchange format."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pyopensmoke import Mechanism, write_network_json
from pyopensmoke.constants import R_J_KMOL

from ._surface_reference import reference_progress_rates

ROOT = Path(__file__).resolve().parents[2]
REFS = json.loads((Path(__file__).parent / "data/opensmoke_reference.json").read_text())


@pytest.fixture(scope="module")
def mechanisms():
    return {f: Mechanism.from_opensmoke(ROOT / f) for f in {r["folder"] for r in REFS.values()}}


def example(mechanisms, name):
    ref = REFS[name]
    return mechanisms[ref["folder"]], {"T": ref["T"], "p": ref["P"], "X": ref["x"], "z": ref["z"]}


def production(mech, state):
    T, p, X, z = (torch.tensor([state[k]], dtype=torch.float64) for k in ("T", "p", "X", "z"))
    c = X * (p / (R_J_KMOL * T))[:, None]
    gamma = torch.as_tensor(state.get("Gamma", mech.surface.site_density), dtype=T.dtype)[None]
    gas, site, _ = mech.surface.production_rates(T, p, c, z, gamma)
    return mech.gas.production_rates(T, p, c)[0].numpy(), torch.cat((gas, site), dim=1)[0].numpy()


@pytest.mark.parametrize("name", sorted(REFS))
def test_rates_reconstruct_species_production(mechanisms, name):
    mech, state = example(mechanisms, name)
    gas_R, surface_R = production(mech, state)
    rows = mech.reaction_rates(state)
    for kind, model, expected in (("gas", mech.gas, gas_R), ("surface", mech.surface, surface_R)):
        selected = [r for r in rows if r["phase"] == kind]
        assert [r["index"] for r in selected] == list(range(model.kinetics.n_reactions))
        assert [r["equation"] for r in selected] == model.reaction_equations
        forward, reverse, net = (np.array([r[k] for r in selected]) for k in ("forward", "reverse", "net"))
        np.testing.assert_array_equal(reverse[~model.kinetics.reversible.numpy()], 0)
        assert np.all(np.abs(forward - reverse - net) <= 5e-16 * (np.abs(forward) + np.abs(reverse)))
        # Sum species by reaction independently of the tensor matrix product used in production_rates.
        rebuilt = (model.kinetics.stoich.nu_net * net).sum(axis=1)
        np.testing.assert_allclose(rebuilt, expected, rtol=1e-12, atol=1e-28)
        if kind == "surface":
            np.testing.assert_allclose(net, reference_progress_rates(REFS[name], model), rtol=2e-12, atol=1e-28)


def test_one_way_rates_and_site_density(mechanisms):
    mech, state = example(mechanisms, "features_1000K")
    # Explicit reverse Arrhenius for H2 + O <=> H + OH. Isolate each direction by moving one
    # species to inert N2 while holding the other side's concentrations and temperature fixed.
    state["X"] = {"H2": 0.1, "O": 0.1, "H": 0.2, "OH": 0.1, "N2": 0.5}
    both = mech.reaction_rates(state, phase="gas")[1]
    assert mech.gas.kinetics.explicit_reversible[1]
    for remove, direction, sign in (("H", "forward", 1), ("H2", "reverse", -1)):
        X = state["X"].copy()
        X["N2"] += X.pop(remove)
        isolated = mech.reaction_rates({**state, "X": X}, phase="gas")[1]
        assert both[direction] == pytest.approx(sign * isolated["net"], rel=1e-14)
        assert both[direction] > 0

    mech, state = example(mechanisms, "sphere_850K")
    state["Gamma"] = (2 * mech.surface.site_density).tolist()
    _, expected = production(mech, state)
    rows = mech.reaction_rates(state, phase="surface")
    assert len(rows) == 2 * mech.surface.kinetics.ubiqep.n_pairs
    assert all(r["forward"] == r["net"] and r["reverse"] == 0 for r in rows)
    np.testing.assert_allclose(mech.surface.kinetics.stoich.nu_net @ [r["net"] for r in rows], expected)


def test_yaml_directional_rates_against_cantera(tmp_path, mechanisms):
    ct = pytest.importorskip("cantera")
    mech, state = example(mechanisms, "gri30_pt_1200K")
    path = tmp_path / "gri-pt.yaml"
    # This comparison needs kinetics and thermo. Keep the 53-species transport tables out of both readers.
    replace(mech, gas=replace(mech.gas, transport=None)).to_yaml(path)
    loaded = Mechanism.from_yaml(path)
    gas = ct.Solution(str(path), "gas")
    surface = ct.Interface(str(path), mech.surface.material_name, [gas])
    gas.TPX = state["T"], state["p"], state["X"]
    surface.TP = state["T"], state["p"]
    surface.coverages = state["z"]
    for kind, model in (("gas", gas), ("surface", surface)):
        rows = loaded.reaction_rates(state, phase=kind)
        # Cantera and OpenSMOKE use slightly different gas constants.
        for key, expected in (("forward", model.forward_rates_of_progress),
                              ("reverse", model.reverse_rates_of_progress)):
            np.testing.assert_allclose([r[key] for r in rows], expected, rtol=2e-6, atol=1e-40)


def test_yaml_ubiqep_without_gas_reactions(tmp_path, mechanisms):
    mech, state = example(mechanisms, "sphere_850K")
    surface_only = replace(mech, gas=replace(mech.gas, kinetics=None, reaction_equations=None))
    path = tmp_path / "surface-only.yaml"
    surface_only.to_yaml(path)
    loaded = Mechanism.from_yaml(path)
    rows = loaded.reaction_rates(state)
    expected = mech.reaction_rates(state, phase="surface")
    assert loaded.gas.kinetics is None and len(rows) == len(expected)
    assert all(r["phase"] == "surface" and r["reverse"] == 0 for r in rows)
    np.testing.assert_allclose([r["net"] for r in rows], [r["net"] for r in expected], rtol=1e-12)


def test_rop_uses_signed_net_stoichiometry_and_production_by_phase(mechanisms):
    mech, state = example(mechanisms, "homohet_1200K")
    gas, surface = production(mech, state)
    for species in ("H2O", "O2", "OH(s)"):
        rows = mech.rop(species, state)
        for kind, expected, names, unit in (
            ("gas", gas, mech.gas.species_names, "kmol/(m³·s)"),
            ("surface", surface, mech.surface.gas_species_names + mech.surface.site_species_names, "kmol/(m²·s)"),
        ):
            selected = [r for r in rows if r["phase"] == kind]
            if species not in names:
                assert selected == []
                continue
            assert {r["unit"] for r in selected} == {unit}
            values = np.array([r["contribution"] for r in selected])
            assert values.sum() == pytest.approx(expected[names.index(species)], rel=1e-12, abs=1e-26)
            total = values[values > 0].sum()
            if total:
                np.testing.assert_allclose([r["fraction"] for r in selected], values / total)
            else:
                assert all(r["fraction"] is None for r in selected)
    only_consumed = mech.rop("O2", state, phase="gas")[0]
    assert only_consumed["nu"] == -0.5 and only_consumed["fraction"] is None


def test_same_species_name_in_gas_and_surface(mechanisms):
    mech, state = example(mechanisms, "features_1000K")
    site_names = ["H" if name == "H(S)" else name for name in mech.surface.site_species_names]
    same_name = replace(mech, surface=replace(mech.surface, site_species_names=site_names))
    with pytest.raises(ValueError, match="Ambiguous"):
        same_name.rop("H", state)
    for kind, original in (("gas", "H"), ("surface", "H(S)")):
        assert same_name.rop((kind, "H"), state) == mech.rop(original, state)


def test_phase_without_reactions_and_state_validation(mechanisms):
    mech, state = example(mechanisms, "homohet_1200K")
    no_z = {k: v for k, v in state.items() if k != "z"}
    assert mech.reaction_rates(no_z, phase="gas") == [mech.reaction_rates(state)[0]]
    inert = Mechanism(replace(mech.gas, kinetics=None, reaction_equations=None))
    assert inert.reaction_rates(no_z) == inert.rop("H2", no_z) == []
    with pytest.raises(ValueError, match="z"):
        mech.reaction_rates(no_z)
    with pytest.raises(ValueError, match="Unknown species"):
        mech.rop("missing", state)
    for changes, field in (({"p": 0}, "p"), ({"T": float("nan")}, "T"), ({"X": {"Q": 1}}, "X"),
                           ({"X": {"H2": -1}}, "X"), ({"X": {"H2": 0.1}}, "sum"), ({"z": [0]}, "z"),
                           ({"Gamma": [0]}, "Gamma")):
        with pytest.raises(ValueError, match=field):
            mech.reaction_rates({**state, **changes})


def test_bipartite_stoichiometry_and_filters(mechanisms):
    nx = pytest.importorskip("networkx")
    mech, state = example(mechanisms, "homohet_1200K")
    g = mech.reaction_network(phase="gas", element="o")
    assert isinstance(g, nx.DiGraph) and nx.is_bipartite(g)
    assert g.nodes["species:gas:O2"]["composition"] == {"O": 2}
    assert set(g.edges) == {("species:gas:O2", "reaction:gas:0"), ("reaction:gas:0", "species:gas:H2O")}
    assert g.edges["species:gas:O2", "reaction:gas:0"] == {"direction": "reactant", "coefficient": 0.5}
    assert g.nodes["reaction:gas:0"]["equation"] == mech.gas.reaction_equations[0]
    surf = mech.reaction_network(phase="surface", element="Rh")
    for _, node in surf.nodes(data=True):
        assert node["phase"] == "surface"
        if node["kind"] == "species":
            assert "RH" in node["composition"]
    full = mech.reaction_network(element="O", state=state)
    oxygen = full.edges["species:gas:O2", "reaction:gas:0"]
    assert oxygen["flux"] == 0.5 * oxygen["net"] and oxygen["unit"] == "kmol/(m³·s)"
    assert full.edges["species:gas:H2O", "reaction:surface:12"]["unit"] == "kmol/(m²·s)"
    for _, node in full.nodes(data=True):
        if node["kind"] == "species":
            assert "O" in node["composition"]
    peak_only = mech.reaction_network(element="O", state=state, threshold=1)
    for kind in ("gas", "surface"):
        candidates = [d for _, d in full.nodes(data=True) if d["kind"] == "reaction" and d["phase"] == kind]
        maximum = max(abs(d["net"]) for d in candidates)
        expected = {d["index"] for d in candidates if abs(d["net"]) == maximum}
        assert {d["index"] for _, d in peak_only.nodes(data=True)
                if d["kind"] == "reaction" and d["phase"] == kind} == expected
    assert not list(nx.isolates(peak_only))
    with pytest.raises(ValueError, match="state"):
        mech.reaction_network(threshold=0.1)
    with pytest.raises(ValueError, match="threshold"):
        mech.reaction_network(state=state, threshold=1.1)
    with pytest.raises(ValueError, match="phase"):
        mech.reaction_network(phase="liquid")
    frozen = {"T": 800.0, "p": 101325.0, "X": {"N2": 1.0}}
    assert not mech.reaction_network(phase="gas", state=frozen, threshold=0.1)


@pytest.mark.parametrize("with_state", [False, True])
def test_json_and_two_sided_species(mechanisms, tmp_path, with_state):
    pytest.importorskip("networkx")
    mech, state = example(mechanisms, "case_573K")
    g = mech.reaction_network(state=state if with_state else None, phase="gas")
    reaction, species = "reaction:gas:0", "species:gas:H2"
    assert set(g.edges) == {(reaction, species), (species, reaction)}
    assert mech.rop("H2", state, phase="gas")[0]["contribution"] == 0
    path = tmp_path / "network.json"
    write_network_json(g, path)
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert data["rate_units"] == {"gas": "kmol/(m³·s)", "surface": "kmol/(m²·s)"}
    assert {d["id"] for d in data["nodes"]} == set(g)
    assert {(e["source"], e["target"]) for e in data["edges"]} == set(g.edges)
    rx = next(d for d in data["nodes"] if d["id"] == reaction)
    assert (rx["index"], rx["equation"], rx["reversible"]) == (0, "H2 => H2", False)
    for edge in data["edges"]:
        assert edge["coefficient"] == 1
        assert edge["direction"] == ("product" if edge["source"] == reaction else "reactant")
        for key in ("forward", "reverse", "net", "flux", "unit"):
            assert (key in edge) == with_state
        if with_state:
            assert edge["unit"] == data["rate_units"]["gas"]
            assert edge["flux"] == edge["coefficient"] * rx["net"]
            assert edge["net"] == edge["forward"] > 0 and edge["reverse"] == 0


def test_plots_show_signed_rop_and_net_flux(tmp_path, mechanisms, monkeypatch):
    nx = pytest.importorskip("networkx")
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    mech, state = example(mechanisms, "features_1000K")
    rows = mech.rop("H2O", state)
    path = tmp_path / "rates.png"
    fig = mech.plot_rop("H2O", state, top_n=3, save=path)
    assert path.read_bytes().startswith(b"\x89PNG")
    for ax, kind in zip(fig.axes, ("gas", "surface"), strict=True):
        selected = sorted((r for r in rows if r["phase"] == kind and r["contribution"]),
                          key=lambda r: abs(r["contribution"]), reverse=True)[:3]
        assert selected[0]["unit"] in ax.get_xlabel()
        np.testing.assert_allclose([p.get_width() for p in ax.patches], [r["contribution"] for r in selected])
    assert any(p.get_width() < 0 for ax in fig.axes for p in ax.patches)
    assert any(p.get_width() > 0 for ax in fig.axes for p in ax.patches)
    plt.close(fig)

    drawn = {}
    draw = nx.draw_networkx_edges

    def capture(*args, **kwargs):
        drawn.update(zip(kwargs["edgelist"], kwargs["width"]))
        return draw(*args, **kwargs)

    monkeypatch.setattr(nx, "draw_networkx_edges", capture)
    for suffix in ("svg", "png"):
        path = tmp_path / f"network.{suffix}"
        fig, graph = mech.plot_network(phase="gas", element="O", state=state, threshold=1e-4, save=path)
        content = path.read_bytes()
        assert b"<svg" in content if suffix == "svg" else content.startswith(b"\x89PNG")
        by_rate = []
        for s, t, edge in graph.edges(data=True):
            net = edge["net"]
            assert edge["flux"] == edge["coefficient"] * net
            by_rate.append((abs(net), drawn[(t, s) if net < 0 else (s, t)]))
        assert any(e["net"] < 0 for _, _, e in graph.edges(data=True))
        assert min(by_rate)[1] < max(by_rate)[1]
        plt.close(fig)


def test_missing_optional_dependencies(mechanisms, monkeypatch):
    mech, state = example(mechanisms, "homohet_1200K")
    monkeypatch.setitem(sys.modules, "networkx", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    assert mech.reaction_rates(state) and mech.rop("H2O", state)
    with pytest.raises(ImportError, match=r"pycatalyticfoam\[network\]"):
        mech.reaction_network()
    with pytest.raises(ImportError, match=r"pycatalyticfoam\[network\]"):
        mech.plot_rop("H2O", state)
