"""Views of reactor geometry, mesh and boundary roles."""

from .mesh import canvas, finish, mesh_to_pyvista, patch_surface, plane, plotter, polygons, pyplot, segments


def view(reactor, mode, show_mesh, *, save, show):
    mesh = reactor.mesh
    layer = plane(mesh)
    colors = {
        "inlet": "#2878ad",
        "outlet": "#70469c",
        "inert_wall": "#667783",
        "empty": "#b2bebf",
        "wedge": "#7897a9",
        "symmetry": "#41a6a0",
    }
    palette = pyplot().get_cmap("tab10")
    catalyst_colors = {p: palette((i + 1) % 10) for i, p in enumerate(reactor.catalysts)}
    coating = mode == "catalysts"
    legend = mode == "boundaries" or (coating and bool(reactor.catalysts))

    def style(p):
        role = reactor.patch_roles[p.name]
        if coating and role != "catalyst":
            return "#a0a9ae", None
        return catalyst_colors.get(p.name, colors.get(role)), p.name

    if layer:
        from matplotlib.collections import LineCollection, PolyCollection

        obj, ax = canvas(mesh)
        poly = PolyCollection(
            polygons(mesh, layer),
            facecolors="#e6edf2",
            edgecolors="#566572" if show_mesh else "none",
            linewidths=0.4,
            label=", ".join(p.name for p in mesh.patches if p.is_empty or p.type == "wedge")
            if mode == "boundaries"
            else None,
        )
        ax.add_collection(poly)
        for p in mesh.patches:
            if p.is_empty or p.type == "wedge":
                continue
            color, name = style(p)
            lines = LineCollection(
                segments(mesh, p, layer[0]),
                colors=[color],
                linewidths=3 if p.name in catalyst_colors else 1.5,
                label=name,
            )
            ax.add_collection(lines)
        if legend:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, fontsize="small")
    else:
        obj = plotter(show)
        if show_mesh:
            obj.add_mesh(mesh_to_pyvista(mesh).extract_all_edges(), color="#536571", line_width=1)
        for p in mesh.patches:
            opacity = 0.15 if show_mesh or (reactor.catalysts and p.name not in catalyst_colors) else 1.0
            color, name = style(p)
            obj.add_mesh(
                patch_surface(mesh, p),
                color=color,
                opacity=opacity,
                show_edges=show_mesh,
                label=name,
                lighting=True,
            )
        if legend:
            obj.add_legend()
        obj.view_isometric()
    return finish(obj, show, save)
