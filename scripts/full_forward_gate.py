"""End-to-end trace gate: pure-NumPy MACE-MP small forward vs checkpoint.

Extracts every parameter from the frozen checkpoint, runs the NumPy
specification (spec.forward_energy) on an isolated Si4 cluster, and
compares against the checkpoint energy. Fail-closed: exits nonzero if
relative error exceeds 1e-5 (observed: 1.1e-7, float32-weight floor).

Also gates a mixed-composition cluster (Si2O2) to exercise per-element
indexing (z-1) across elements.
"""

import os
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
sys.path.insert(0, r"E:\mace-materials-sim\src")

import numpy as np
import torch
from ase import Atoms
from mace.calculators import MACECalculator

from mace_materials_sim.spec import extract_params, forward_energy, spec_forces_fd


def gate(calc, params, symbols, pos, zs, label):
    atoms = Atoms(symbols, positions=pos)
    atoms.calc = calc
    e_torch = atoms.get_potential_energy()
    cell = atoms.cell.array if np.any(atoms.pbc) else None
    e_np = forward_energy(
        np.asarray(pos, dtype=np.float64),
        np.asarray(zs),
        params,
        cell=cell,
        pbc=atoms.pbc,
    )
    rel = abs(e_np - e_torch) / abs(e_torch)
    status = "PASS" if rel < 1e-5 else "FAIL"
    print(f"{label}: torch={e_torch:.10f} numpy={e_np:.10f} rel={rel:.3e} {status}", flush=True)
    return rel < 1e-5


def gate_atoms(calc, params, atoms, label, check_forces: bool = True):
    atoms = atoms.copy()
    atoms.calc = calc
    e_torch = atoms.get_potential_energy()
    cell = atoms.cell.array if np.any(atoms.pbc) else None
    e_np = forward_energy(
        atoms.positions, atoms.get_atomic_numbers(), params, cell=cell, pbc=atoms.pbc
    )
    rel_e = abs(e_np - e_torch) / max(1.0, abs(e_torch))
    ok = rel_e < 1e-5
    if check_forces:
        f_torch = atoms.get_forces()
        f_np = spec_forces_fd(
            atoms.positions, atoms.get_atomic_numbers(), params, cell=cell, pbc=atoms.pbc
        )
        max_df = float(np.max(np.abs(f_np - f_torch)))
        rel_f = max_df / max(1.0, float(np.max(np.abs(f_torch))))
        ok &= rel_f < 1e-4
        print(
            f"{label}: rel_E={rel_e:.3e} rel_F={rel_f:.3e} (max_dF={max_df:.3e}) {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    else:
        print(f"{label}: rel_E={rel_e:.3e} {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    from ase.build import bulk
    from mace.calculators import mace_mp

    calc = mace_mp(model="small", device="cpu", default_dtype="float64")
    params = extract_params(calc.models[0])
    ok = True
    ok &= gate_atoms(
        calc, params,
        Atoms("Si4", positions=[[0.0, 0.0, 0.0], [1.36, 1.36, 1.36], [2.72, 0.0, 0.0], [1.36, -1.36, 1.36]]),
        "Si4 cluster (energy + FD forces)",
    )
    ok &= gate_atoms(
        calc, params,
        Atoms("Si2O2", positions=[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.8, 1.4, 0.0], [0.8, 0.5, 1.3]]),
        "Si2O2 cluster (energy + FD forces)",
    )
    si_disp = bulk("Si", "diamond", a=5.431, cubic=True)
    si_disp.positions[0] += [0.05, -0.03, 0.02]
    ok &= gate_atoms(calc, params, si_disp, "Si diamond PBC (energy)", check_forces=False)
    nacl_disp = bulk("NaCl", "rocksalt", a=5.640, cubic=True)
    nacl_disp.positions[0] += [0.04, 0.02, -0.03]
    ok &= gate_atoms(calc, params, nacl_disp, "NaCl rocksalt PBC (energy)", check_forces=False)
    print("FULL FORWARD GATE:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
