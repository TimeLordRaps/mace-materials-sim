"""Fail-closed trace gate for the MACE simulator wrapper.

Verifies (a) wrapper energy/forces match a fresh ASE calculator instance
exactly (same checkpoint, independent load path), and (b) forces equal
the negative gradient of energy by central finite differences.
Any failure raises — no biological/materials output on an uncertified path.
"""

from __future__ import annotations

import numpy as np


def verify_wrapper(sim, atoms, tol: float = 1e-6) -> dict:
    """Wrapper vs fresh calculator: energies and forces must match."""
    from mace.calculators import mace_mp

    fresh = mace_mp(model=sim.model_name, device="cpu", default_dtype="float32")
    a1 = atoms.copy(); a1.calc = sim.calculator
    a2 = atoms.copy(); a2.calc = fresh
    e1, e2 = float(a1.get_potential_energy()), float(a2.get_potential_energy())
    f1 = np.asarray(a1.get_forces(), dtype=np.float64)
    f2 = np.asarray(a2.get_forces(), dtype=np.float64)
    de = abs(e1 - e2) / max(1.0, abs(e1))
    df = float(np.max(np.abs(f1 - f2))) if f1.size else 0.0
    ok = de < tol and df < 1e-5
    if not ok:
        raise RuntimeError(f"trace gate FAILED: rel dE={de:.2e}, max dF={df:.2e}")
    return {"rel_dE": de, "max_dF": df, "passed": True}


def verify_forces_fd(sim, atoms, eps: float = 1e-3, tol: float = 5e-3) -> dict:
    """Forces vs central finite differences of the energy.

    eps=1e-3 (not 1e-4): with float32 energies (~1e-7 relative noise on
    ~10 eV), eps=1e-4 amplifies cancellation error to ~1e-2 eV/Å.
    """
    atoms = atoms.copy()
    atoms.calc = sim.calculator
    f_analytic = np.asarray(atoms.get_forces(), dtype=np.float64)
    pos0 = atoms.positions.copy()
    f_fd = np.zeros_like(f_analytic)
    for i in range(len(atoms)):
        for c in range(3):
            p = pos0.copy(); p[i, c] += eps
            atoms.positions = p
            e_plus = float(atoms.get_potential_energy())
            p = pos0.copy(); p[i, c] -= eps
            atoms.positions = p
            e_minus = float(atoms.get_potential_energy())
            f_fd[i, c] = -(e_plus - e_minus) / (2 * eps)
    atoms.positions = pos0
    err = float(np.max(np.abs(f_analytic - f_fd)))
    scale = max(1.0, float(np.max(np.abs(f_analytic))))
    if err / scale > tol:
        raise RuntimeError(f"force FD gate FAILED: max err {err:.2e} (rel {err/scale:.2e})")
    return {"max_fd_err": err, "rel_err": err / scale, "passed": True}
