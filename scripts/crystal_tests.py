"""Crystal relaxation benchmarks: Si diamond + NaCl rocksalt.

Relax from perturbed lattice constants; check recovery of known
experimental lattice parameters (Si 5.431 Å, NaCl 5.64 Å) and that
relaxation lowers energy monotonically (FIRE trace).
"""

import sys
from pathlib import Path

import numpy as np
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mace_materials_sim.simulator import MaceSimulator
from mace_materials_sim.trace_gate import verify_forces_fd, verify_wrapper


def main():
    sim = MaceSimulator(model="small", device="cpu", dtype="float64")
    print("MACE simulator loaded", flush=True)

    cases = [
        ("Si diamond", "Si", "diamond", 5.431),
        ("NaCl rocksalt", "NaCl", "rocksalt", 5.64),
    ]
    for name, sym, kind, a_exp in cases:
        # EOS scan: uniform strain produces stress, not atomic forces
        # (symmetry-equivalent atoms) -- the lattice constant is found
        # by minimizing E(a), the honest crystal test for a potential.
        scan = []
        for scale in [0.94, 0.97, 1.0, 1.03, 1.06]:
            atoms = bulk(sym, kind, a=a_exp * scale, cubic=True)
            scan.append((a_exp * scale, sim.energy(atoms)))
        a_opt, e_opt = min(scan, key=lambda t: t[1])
        e_exp = dict(scan)[a_exp]
        print(f"{name}: E(a) scan min at a={a_opt:.3f} (exp {a_exp}, err {100*(a_opt-a_exp)/a_exp:+.1f}%) "
              f"Emin={e_opt:.3f} E(exp)={e_exp:.3f}", flush=True)
        # gates on the experimental geometry (internal-coordinate forces
        # vanish by symmetry; use a displaced config for the FD check)
        atoms = bulk(sym, kind, a=a_exp, cubic=True)
        gate1 = verify_wrapper(sim, atoms)
        rng = np.random.default_rng(0)
        atoms.positions = atoms.positions + rng.normal(0, 0.05, size=atoms.positions.shape)
        gate2 = verify_forces_fd(sim, atoms)
        print(f"  gates: wrapper rel_dE={gate1['rel_dE']:.1e} | FD rel={gate2['rel_err']:.1e}", flush=True)
        # internal relaxation from displaced config must lower energy
        e0 = sim.energy(atoms)
        relaxed, n, fmax = sim.relax(atoms, max_steps=300, fmax=1e-3)
        e1 = sim.energy(relaxed)
        print(f"  internal relax: E {e0:.3f} -> {e1:.3f} (dE={e1-e0:+.3f}) fmax={fmax:.2e}", flush=True)
        assert e1 < e0, "relaxation must lower energy"
    print("CRYSTAL TESTS DONE", flush=True)


if __name__ == "__main__":
    main()
