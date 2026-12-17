"""流れ部分の試験用の簡易反応機構（一定物性・反応なし）。pyopensmoke の API 契約（mlip-cfd の docs/pycatalyticfoam/design.md §3）と同じ形。"""

from __future__ import annotations

import torch


class MockGas:
    def __init__(self, species, mw, mu=2.0e-5, D=3.0e-5, lam=0.03, cp=1100.0):
        self.species_names = list(species)
        self.mw = torch.tensor(mw, dtype=torch.float64)
        self._mu, self._D, self._lam, self._cp = mu, D, lam, cp

    def to(self, device=None, dtype=None):
        self.mw = self.mw.to(device=device, dtype=dtype)
        return self

    def mole_fractions_from_mass(self, Y):
        n = Y / self.mw
        s = n.sum(-1, keepdim=True)
        return n / s, 1.0 / s.squeeze(-1)

    def viscosity(self, T, X):
        return torch.full_like(T, self._mu)

    def conductivity(self, T, X):
        return torch.full_like(T, self._lam)

    def cp_mass(self, T, X):
        return torch.full_like(T, self._cp)

    def h_species_mass(self, T):
        return torch.zeros(T.shape[0], len(self.species_names), dtype=T.dtype, device=T.device)

    def mixture_diffusion(self, T, p, X):
        return torch.full((T.shape[0], len(self.species_names)), self._D, dtype=T.dtype, device=T.device)


class MockSurface:
    def __init__(self, names):
        self.site_species_names = list(names)


class MockMechanism:
    def __init__(self, gas, surface=None):
        self.gas = gas
        self.surface = surface

    def to(self, device=None, dtype=None):
        self.gas.to(device, dtype)
        return self


def h2o2_mock():
    species = ["H2", "O2", "H2O", "O", "H", "OH", "CO", "CO2", "CH4", "CH", "CH2", "CH3", "C", "N2", "COOH", "HCOO"]
    mw = [2.016, 31.998, 18.015, 15.999, 1.008, 17.007, 28.01, 44.01, 16.043, 13.019, 14.027, 15.035, 12.011,
          28.014, 45.018, 45.018]
    sites = ["Rh(s)", "H2O(s)", "H(s)", "OH(s)", "CO(s)", "C(s)", "CH3(s)", "CH2(s)", "CH(s)", "O(s)", "CO2(s)",
             "COOH(s)", "HCOO(s)"]
    return MockMechanism(MockGas(species, mw), MockSurface(sites))
