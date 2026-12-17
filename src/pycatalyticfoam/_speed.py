"""定常解法の内部切替。solver._steady_speed の項目で個別に上書きできる。"""

import torch

_DEFAULTS = frozenset({
    "radau_graph", "poll_eight", "fuse_update", "reuse_transport", "reuse_isothermal",
    "skip_zero_species", "screen_eigenvalues", "gas_species_jvp", "screen_gas_eigenvalues",
})


def enabled(solver, name: str) -> bool:
    if solver.mesh.device.type != "cuda" or torch.version.cuda is None:
        return False
    return getattr(solver, "_steady_speed", {}).get(name, name in _DEFAULTS)
