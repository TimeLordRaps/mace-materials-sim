"""Hard crystal-structure-prediction benchmark for the MACE simulator.

Replaces the weak 0.5 A-kick recovery test with:
1. Random starts: atoms placed uniformly at random in the experimental
   cell volume (no reference proximity), relaxed + basin-hopped.
2. Large kicks: 1.5 A Gaussian displacement from the reference.
3. Polymorph competition: diamond vs beta-Sn Si; rocksalt vs zincblende
   NaCl -- does the simulator rank the experimental ground state lowest?

Success criterion (pre-registered): from random starts, basin hopping
reaches within 0.05 eV/atom of the reference ground-state energy with
distance-matrix RMSD < 0.5 A in at least half the trials; polymorph
ranking must place the experimental structure lowest.
"""

import sys
from pathlib import Path

import numpy as np
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mace_materials_sim.simulator import MaceSimulator


def periodic_sorted_dist_rmsd(a, b) -> float:
    """PBC minimum-image, permutation-invariant pairwise distance RMSD."""
    ha = bool(np.any(a.pbc))
    hb = bool(np.any(b.pbc))
    da = a.get_all_distances(mic=ha)
    db = b.get_all_distances(mic=hb)
    iu = np.triu_indices(len(a), k=1)
    va = np.sort(da[iu])
    vb = np.sort(db[iu])
    return float(np.sqrt(np.mean((va - vb) ** 2)))


def random_start(ref, rng):
    """Uniform random positions in the reference cell (no PBC in simulator
    cluster mode: use the cell vectors as a box)."""
    cell = ref.cell.array
    frac = rng.random((len(ref), 3))
    pos = frac @ cell
    atoms = ref.copy()
    atoms.positions = pos
    return atoms


def main():
    sim = MaceSimulator(model="small", device="cpu", dtype="float64")
    print("MACE simulator loaded", flush=True)
    rng = np.random.default_rng(42)

    # --- Polymorph competition (energy ranking at experimental cells) ---
    print("\n=== Polymorph ranking (relaxed energies) ===", flush=True)
    from ase import Atoms as ASEAtoms

    def beta_sn_si(a=4.68, c=2.585):
        # beta-Sn (I41/amd): conventional tetragonal cell, Si at (0,0,0),(0,1/2,1/4)
        # plus body-centering translations.
        frac = [(0, 0, 0), (0, 0.5, 0.25), (0.5, 0.5, 0.5), (0.5, 0, 0.75)]
        cell = np.diag([a, a, c])
        pos = np.array(frac) @ cell
        return ASEAtoms("Si4", positions=pos, cell=cell, pbc=True)

    polymorphs = {
        "Si diamond (exp)": bulk("Si", "diamond", a=5.431, cubic=True),
        "Si beta-Sn": beta_sn_si(),
        "NaCl rocksalt (exp)": bulk("NaCl", "rocksalt", a=5.640),
        "NaCl zincblende": bulk("NaCl", "zincblende", a=5.640),
    }
    relaxed_e = {}
    for name, atoms in polymorphs.items():
        r, _, _ = sim.relax(atoms.copy())
        relaxed_e[name] = sim.energy(r) / len(r)
        print(f"  {name}: {relaxed_e[name]:.4f} eV/atom (relaxed)", flush=True)
    si_ok = relaxed_e["Si diamond (exp)"] < relaxed_e["Si beta-Sn"]
    nacl_ok = relaxed_e["NaCl rocksalt (exp)"] < relaxed_e["NaCl zincblende"]
    print(f"  Si ranking correct: {si_ok}; NaCl ranking correct: {nacl_ok}", flush=True)

    # --- Random-start CSP on Si diamond ---
    print("\n=== Random-start CSP: Si diamond (8 atoms) ===", flush=True)
    ref = bulk("Si", "diamond", a=5.431, cubic=True)
    e_ref = sim.energy(sim.relax(ref.copy())[0]) / len(ref)
    print(f"  reference: {e_ref:.4f} eV/atom", flush=True)
    n_success = 0
    n_trials = 6
    for t in range(n_trials):
        start = random_start(ref, rng)
        # Loose hopping tolerance (tight fmax from random starts times out);
        # tight-relax the winner before scoring against the reference.
        best, _, _ = sim.basin_hopping(start, n_hops=12, kick=0.5, seed=100 + t,
                                       relax_fmax=0.05, relax_steps=200)
        best, _, _ = sim.relax(best)
        e_best = sim.energy(best)
        epa = e_best / len(ref)
        drms = periodic_sorted_dist_rmsd(best, ref)
        ok = (epa - e_ref < 0.05) and (drms < 0.5)
        n_success += int(ok)
        print(f"  trial {t}: E={epa:.4f} eV/atom (dE={epa-e_ref:+.4f}) distmatRMSD={drms:.3f} A {'OK' if ok else 'miss'}", flush=True)
    print(f"  random-start success: {n_success}/{n_trials}", flush=True)

    # --- Large-kick recovery ---
    print("\n=== Large-kick (1.5 A) recovery: Si diamond ===", flush=True)
    for t in range(3):
        start = ref.copy()
        start.positions = start.positions + rng.normal(0, 1.5, size=start.positions.shape)
        best, _, _ = sim.basin_hopping(start, n_hops=10, kick=0.5, seed=200 + t,
                                       relax_fmax=0.05, relax_steps=200)
        best, _, _ = sim.relax(best)
        e_best = sim.energy(best)
        epa = e_best / len(ref)
        drms = periodic_sorted_dist_rmsd(best, ref)
        print(f"  trial {t}: E={epa:.4f} eV/atom (dE={epa-e_ref:+.4f}) distmatRMSD={drms:.3f} A", flush=True)

    print("\nCSP HARD DONE", flush=True)


if __name__ == "__main__":
    main()
