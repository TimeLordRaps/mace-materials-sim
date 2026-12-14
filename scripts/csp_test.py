"""Crystal structure prediction test: basin hopping from perturbed Si.

Start from diamond Si displaced by random kicks (0.5 Å), basin-hop with
the MACE simulator, check recovery of the diamond ground-state energy
and structure (per-atom energy + RMSD to reference after alignment-free
distance-matrix comparison).
"""

import sys
from pathlib import Path

import numpy as np
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mace_materials_sim.simulator import MaceSimulator


def distmat(atoms):
    p = atoms.positions
    return np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)


def main():
    sim = MaceSimulator(model="small", device="cpu", dtype="float64")
    print("MACE simulator loaded", flush=True)
    ref = bulk("Si", "diamond", a=5.431, cubic=True)
    e_ref = sim.energy(ref)
    d_ref = distmat(ref)
    print(f"reference diamond: E={e_ref:.3f} eV ({e_ref/len(ref):.4f} eV/atom)", flush=True)

    rng = np.random.default_rng(0)
    start = ref.copy()
    start.positions = start.positions + rng.normal(0, 0.5, size=start.positions.shape)
    e_start = sim.energy(start)
    print(f"perturbed start: E={e_start:.3f} eV", flush=True)

    best, e_best, hist = sim.basin_hopping(start, n_hops=10, kick=0.3, seed=1)
    d_best = distmat(best)
    # distance-matrix RMSD (permutation-free-ish: same atom ordering)
    drms = float(np.sqrt(np.mean((d_best - d_ref) ** 2)))
    print(f"basin hopping: E_best={e_best:.3f} eV (ref {e_ref:.3f}) distmat RMSD={drms:.3f} Å", flush=True)
    print(f"history: {[round(h, 2) for h in hist]}", flush=True)
    print("CSP TEST DONE", flush=True)


if __name__ == "__main__":
    main()
