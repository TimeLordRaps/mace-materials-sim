"""Executable MACE simulator: energy/forces/stress + relaxation dynamics.

The compiled-block side of the extraction contract. The independent
NumPy specification (spec.py) is the next step; until it lands, the
checkpoint forward is the reference and trace_gate.py verifies this
wrapper against ASE's calculator bit-for-bit on the energy path.
"""

from __future__ import annotations

import numpy as np


class MaceSimulator:
    """Energy landscape simulator over atomic configurations (ASE Atoms)."""

    def __init__(self, model: str = "small", device: str = "cpu", dtype: str = "float32"):
        from mace.calculators import mace_mp

        self._calc = mace_mp(model=model, device=device, default_dtype=dtype)
        self.model_name = model

    @property
    def calculator(self):
        return self._calc

    def energy(self, atoms) -> float:
        atoms.calc = self._calc
        return float(atoms.get_potential_energy())

    def forces(self, atoms) -> np.ndarray:
        atoms.calc = self._calc
        return np.asarray(atoms.get_forces(), dtype=np.float64)

    def stress(self, atoms) -> np.ndarray:
        atoms.calc = self._calc
        return np.asarray(atoms.get_stress(), dtype=np.float64)

    def relax(self, atoms, max_steps: int = 500, fmax: float = 1e-3):
        """FIRE relaxation to a local minimum. Returns (atoms, n_steps, fmax_final)."""
        from ase.optimize import FIRE

        atoms.calc = self._calc
        opt = FIRE(atoms, maxstep=0.1)
        n = opt.run(steps=max_steps, fmax=fmax)
        f = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        return atoms, n, f

    def basin_hopping(self, atoms, n_hops: int = 20, kick: float = 0.5, seed: int = 0):
        """Random-kick + relax basin hopping (crystal prediction search).

        Returns (best_atoms, best_energy, history). Accept-if-lower.
        """
        import copy

        rng = np.random.default_rng(seed)
        best = atoms.copy()
        best.calc = self._calc
        self.relax(best)
        e_best = self.energy(best)
        history = [e_best]
        for _ in range(n_hops):
            trial = best.copy()
            trial.calc = self._calc
            trial.positions = trial.positions + rng.normal(0, kick, size=trial.positions.shape)
            self.relax(trial)
            e = self.energy(trial)
            if e < e_best:
                best, e_best = trial, e
            history.append(e_best)
        return best, e_best, history
