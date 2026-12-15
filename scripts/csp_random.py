"""Random-start CSP with minimum-distance-aware placement.

Previous attempts (csp_hard.py) placed atoms uniformly at random, which
creates overlapping pairs -> extreme forces -> FIRE crawls for 30+ min
per trial. This version places atoms by rejection sampling with a
minimum interatomic distance (2.0 A for Si-Si), so starts are physical
and relaxations converge quickly. Basin hopping with loose tolerance,
tight-relax the winner, score vs diamond reference.

Pre-registered success: >=3/6 trials reach within 0.05 eV/atom of the
diamond ground state with distance-matrix RMSD < 0.5 A.
"""

import sys
import time
from pathlib import Path

import numpy as np
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mace_materials_sim.simulator import MaceSimulator


def distmat_rmsd(a, b):
    pa, pb = a.positions, b.positions
    da = np.linalg.norm(pa[:, None, :] - pa[None, :, :], axis=-1)
    db = np.linalg.norm(pb[:, None, :] - pb[None, :, :], axis=-1)
    return float(np.sqrt(np.mean((da - db) ** 2)))


def place_min_dist(n, cell, min_dist, rng, max_tries=10000):
    """Rejection-sample n points in the cell with pairwise dist >= min_dist
    (non-periodic distance; cell is a box)."""
    pts = []
    tries = 0
    while len(pts) < n and tries < max_tries:
        tries += 1
        cand = rng.random(3) @ cell
        if all(np.linalg.norm(cand - p) >= min_dist for p in pts):
            pts.append(cand)
    if len(pts) < n:
        raise RuntimeError(f"placed only {len(pts)}/{n} with min_dist={min_dist}")
    return np.array(pts)


def main():
    sim = MaceSimulator(model="small", device="cpu", dtype="float64")
    print("MACE simulator loaded", flush=True)
    rng = np.random.default_rng(7)

    ref = bulk("Si", "diamond", a=5.431, cubic=True)
    ref_r, _, _ = sim.relax(ref.copy())
    e_ref = sim.energy(ref_r) / len(ref)
    print(f"reference diamond: {e_ref:.4f} eV/atom", flush=True)

    n_success = 0
    n_trials = 6
    for t in range(n_trials):
        t0 = time.time()
        start = ref.copy()
        start.positions = place_min_dist(len(ref), ref.cell.array, 2.0, rng)
        best, _, _ = sim.basin_hopping(
            start, n_hops=12, kick=0.5, seed=300 + t,
            relax_fmax=0.05, relax_steps=200,
        )
        best, _, _ = sim.relax(best)
        epa = sim.energy(best) / len(ref)
        drms = distmat_rmsd(best, ref)
        ok = (epa - e_ref < 0.05) and (drms < 0.5)
        n_success += int(ok)
        print(f"trial {t}: E={epa:.4f} eV/atom (dE={epa-e_ref:+.4f}) "
              f"distmatRMSD={drms:.3f} A {'OK' if ok else 'miss'} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"random-start success: {n_success}/{n_trials}", flush=True)
    print("CSP RANDOM DONE", flush=True)


if __name__ == "__main__":
    main()
