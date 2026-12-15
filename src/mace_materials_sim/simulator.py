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
        relax_steps: int = 500,
        relax_fmax: float = 1e-3,
    ):
        """Random-kick + relax basin hopping (crystal prediction search).

        Returns ``(best_atoms, best_energy, history)``.
        """
        rng = np.random.default_rng(seed)
        best = atoms.copy()
        best.calc = self._calc
        self.relax(best, max_steps=relax_steps, fmax=relax_fmax)
        e_best = self.energy(best)
        current = best.copy()
        e_current = e_best
        history = [e_best]
        has_pbc = bool(np.any(atoms.pbc))
        # Overlap-collapse guard: kicks that drive atoms together can reach
        # the potential's singularity (E ~ -1e8 eV/atom measured), and
        # accept-if-lower then selects the collapse. Reject kicks below
        # 60% of the starting structure's minimum pair distance, and reject
        # relaxed trials with unphysical energies (< initial - 10 eV/atom).
        if len(atoms) >= 2:
            d0 = atoms.get_all_distances(mic=has_pbc)
            np.fill_diagonal(d0, np.inf)
            kick_min_dist = max(min_dist, 0.6 * float(np.min(d0)))
        else:
            kick_min_dist = min_dist
        e_floor = e_best - 10.0 * max(1, len(atoms))

        for _ in range(n_hops):
            trial = current.copy()
            trial.calc = self._calc
            base_pos = trial.positions.copy()
            for _attempt in range(16):
                cand = trial.copy()
                cand.positions = base_pos + rng.normal(0.0, kick, size=base_pos.shape)
                if has_pbc:
                    cand.wrap()
                if len(cand) < 2 or kick_min_dist <= 0.0:
                    trial = cand
                    break
                dists = cand.get_all_distances(mic=has_pbc)
                np.fill_diagonal(dists, np.inf)
                if float(np.min(dists)) >= kick_min_dist:
                    trial = cand
                    break
            else:
                # All attempts rejected: skip this hop (keep current) rather
                # than accepting an unchecked kick that may collapse.
                history.append(e_best)
                continue

            self.relax(trial, max_steps=relax_steps, fmax=relax_fmax)
            e = self.energy(trial)
            if e < e_floor:
                history.append(e_best)
                continue
            if e < e_current or (
                temperature > 0.0 and rng.random() < np.exp(-(e - e_current) / temperature)
            ):
                current, e_current = trial, e
            if e < e_best:
                best, e_best = trial, e
            history.append(e_best)
        return best, e_best, history
