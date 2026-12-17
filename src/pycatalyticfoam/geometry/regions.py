"""Selection in the original boundary-face numbering, independent of later patch ordering."""

from itertools import pairwise

import numpy as np


def bounds(pair, normalized=False):
    a, b = map(float, pair)
    if not np.isfinite([a, b]).all() or a > b or (normalized and (a < 0 or b > 1)):
        raise ValueError(f"invalid range {pair}")
    return a, b


class CatalystRegions:
    def set_catalysts(self, *, axis="x", normalized=True, regions):
        """Replace the coating by disjoint axial intervals, including the final upper endpoint."""
        j = ("x", "y", "z").index(axis)
        source = self._source
        x = source.Cf[self._offset :, j].detach().cpu().numpy()
        if normalized:
            low, high = source.points_np[:, j].min(), source.points_np[:, j].max()
            x = (x - low) / (high - low)
        spans = [(bounds((lo, hi), normalized), mech) for lo, hi, mech in regions]
        ordered = sorted(span for span, _ in spans)
        if any(a == b for a, b in ordered) or any(b > c for (_, b), (c, _) in pairwise(ordered)):
            raise ValueError("axial catalyst intervals overlap or have zero length")
        updates = []
        for (lo, hi), mech in spans:
            upper = x <= hi if hi == ordered[-1][1] else x < hi
            updates.append((self._eligible & (lo <= x) & upper, mech, None))
        return self._assign(updates, reset=True)

    def set_catalyst_region(self, mechanism, *, x_range=None, y_range=None, z_range=None):
        """Coat eligible face centres in a closed box in metres; retain other assignments."""
        centres = self._source.Cf[self._offset :].detach().cpu().numpy()
        mask = self._eligible.copy()
        for j, pair in enumerate((x_range, y_range, z_range)):
            if pair is not None:
                lo, hi = bounds(pair)
                tol = 8 * np.finfo(centres.dtype).eps * np.abs(self._source.points_np[:, j]).max()
                mask &= (lo - tol <= centres[:, j]) & (centres[:, j] <= hi + tol)
        return self._assign([(mask, mechanism, None)], reset=False)

    def _group_catalysts(self, groups, assignments):
        if not groups:
            raise ValueError("this reactor does not contain the requested particles or channels")
        slices = {
            p.name: slice(p.start - self._offset, p.start + p.size - self._offset)
            for p in self._source.patches
        }
        return self._assign(((slices[groups[key]], m, None) for key, m in assignments.items()), reset=True)

    def set_particle_catalysts(self, assignments):
        """Replace particle assignments, indexed from zero. Unlisted particles become inert."""
        return self._group_catalysts(self._particles, assignments)

    def set_channel_catalysts(self, assignments):
        """Replace monolith wall assignments, keyed by (iy, iz)."""
        return self._group_catalysts(self.channels, assignments)

    def mix_catalysts(self, *, fractions, mechanisms, basis="particle_count", seed=None):
        """Randomized whole-particle count or area allocation, reproducible with a seed."""
        names = list(fractions)
        f = np.array([fractions[n] for n in names], dtype=float)
        if (
            set(names) != set(mechanisms)
            or not np.isfinite(f).all()
            or np.any(f < 0)
            or not np.isclose(f.sum(), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("fractions must be nonnegative, sum to one and match mechanism names")
        if basis not in ("particle_count", "surface_area") or (
            basis == "particle_count" and not self._particles
        ):
            raise ValueError("particle_count requires particles; surface_area is available for all reactors")
        ids = np.flatnonzero(self._eligible)
        groups = self._source_ids[ids] if self._particles or self.channels else np.arange(len(ids))
        _, inverse = np.unique(groups, return_inverse=True)
        n = inverse.max() + 1
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        assigned = np.empty(n, dtype=int)
        if basis == "particle_count":
            counts = np.floor(f * n).astype(int)
            counts[np.argsort(-(f * n - counts), kind="stable")[: n - counts.sum()]] += 1
            assigned[order] = np.repeat(np.arange(len(f)), counts)
        else:
            area = self._source.magSf[self._offset :].detach().cpu().numpy()
            weights = np.bincount(inverse, weights=area[ids])
            deficit = f * weights.sum()
            for group in order:
                idx = np.argmax(np.where(f > 0, deficit, -np.inf))
                assigned[group] = idx
                deficit[idx] -= weights[group]
        updates = []
        for i, name in enumerate(names):
            mask = np.zeros_like(self._eligible)
            mask[ids] = assigned[inverse] == i
            if mask.any():
                updates.append((mask, mechanisms[name], name))
        return self._assign(updates, reset=True)
