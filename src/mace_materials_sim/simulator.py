"""Executable MACE simulator: energy/forces/stress + relaxation dynamics.

The compiled-block side of the extraction contract. Paired with the
independent pure-NumPy specification (``spec.py``) and fail-closed trace
gates (``trace_gate.py``).
"""

from __future__ import annotations

import numpy as np


class MaceSimulator:
    """Energy landscape simulator over atomic configurations (ASE Atoms)."""

    def __init__(
        self,
        model: str = "small",
        device: str = "cpu",
        dtype: str = "float32",
        calculator=None,
    ):
        if calculator is None:
            from mace.calculators import mace_mp

            self._calc = mace_mp(model=model, device=device, default_dtype=dtype)
        else:
            self._calc = calculator
        self.model_name = model
        self.device = device
        self.dtype = dtype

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

    def relax(
        self,
        atoms,
        max_steps: int = 500,
        fmax: float = 1e-3,
        relax_cell: bool = False,
    ):
        """FIRE relaxation to a local minimum.

        Returns ``(atoms, n_steps, fmax_final)``.
        """
        from ase.optimize import FIRE

        atoms.calc = self._calc
        target = atoms
        if relax_cell:
            from ase.filters import FrechetCellFilter

            target = FrechetCellFilter(atoms)
        opt = FIRE(target, maxstep=0.1, logfile=None)
        opt.run(steps=max_steps, fmax=fmax)
        f = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1))) if len(atoms) else 0.0
        return atoms, int(opt.nsteps), f

    def basin_hopping(
        self,
        atoms,
        n_hops: int = 20,
        kick: float = 0.5,
        seed: int = 0,
        min_dist: float = 0.8,
        temperature: float = 0.0,
    ):
        """Random-kick + relax basin hopping (crystal prediction search).

        Returns ``(best_atoms, best_energy, history)``.
        """
        rng = np.random.default_rng(seed)
        best = atoms.copy()
        best.calc = self._calc
        self.relax(best)
        e_best = self.energy(best)
        current = best.copy()
        e_current = e_best
        history = [e_best]
        has_pbc = bool(np.any(atoms.pbc))

        for _ in range(n_hops):
            trial = current.copy()
            trial.calc = self._calc
            base_pos = trial.positions.copy()
            for _attempt in range(16):
                cand = trial.copy()
                cand.positions = base_pos + rng.normal(0.0, kick, size=base_pos.shape)
                if has_pbc:
                    cand.wrap()
                if len(cand) < 2 or min_dist <= 0.0:
                    trial = cand
                    break
                dists = cand.get_all_distances(mic=has_pbc)
                np.fill_diagonal(dists, np.inf)
                if float(np.min(dists)) >= min_dist:
                    trial = cand
                    break
            else:
                trial.positions = base_pos + rng.normal(0.0, kick, size=base_pos.shape)
                if has_pbc:
                    trial.wrap()

            self.relax(trial)
            e = self.energy(trial)
            if e < e_current or (
                temperature > 0.0 and rng.random() < np.exp(-(e - e_current) / temperature)
            ):
                current, e_current = trial, e
            if e < e_best:
                best, e_best = trial, e
            history.append(e_best)
        return best, e_best, history
