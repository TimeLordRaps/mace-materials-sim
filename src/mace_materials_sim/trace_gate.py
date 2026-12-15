"""Fail-closed trace gate for the MACE simulator wrapper and NumPy spec.

Verifies:
  (a) wrapper energy/forces match a fresh ASE calculator instance
      (same checkpoint, independent load path, matched dtype),
  (b) analytic forces equal the negative gradient of energy by central finite
      differences, and
  (c) the independent pure-NumPy specification (``spec.forward_energy``)
      matches the checkpoint energy within tolerance.

Any failure raises ``RuntimeError`` — no output on an uncertified path.
"""

from __future__ import annotations

import numpy as np


def verify_wrapper(sim, atoms, tol: float = 1e-6, fresh_calculator=None) -> dict:
    """Wrapper vs fresh calculator: energies and forces must match."""
    if fresh_calculator is None:
        from mace.calculators import mace_mp

        fresh_calculator = mace_mp(
            model=sim.model_name,
            device=getattr(sim, "device", "cpu"),
            default_dtype=getattr(sim, "dtype", "float32"),
        )
    a1 = atoms.copy()
    a1.calc = sim.calculator
    a2 = atoms.copy()
    a2.calc = fresh_calculator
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
    ~10 eV), eps=1e-4 amplifies cancellation error to ~1e-2 eV/A.
    """
    atoms = atoms.copy()
    atoms.calc = sim.calculator
    f_analytic = np.asarray(atoms.get_forces(), dtype=np.float64)
    pos0 = atoms.positions.copy()
    f_fd = np.zeros_like(f_analytic)
    for i in range(len(atoms)):
        for c in range(3):
            p = pos0.copy()
            p[i, c] += eps
            atoms.positions = p
            e_plus = float(atoms.get_potential_energy())
            p = pos0.copy()
            p[i, c] -= eps
            atoms.positions = p
            e_minus = float(atoms.get_potential_energy())
            f_fd[i, c] = -(e_plus - e_minus) / (2 * eps)
    atoms.positions = pos0
    err = float(np.max(np.abs(f_analytic - f_fd))) if f_analytic.size else 0.0
    scale = max(1.0, float(np.max(np.abs(f_analytic)))) if f_analytic.size else 1.0
    if err / scale > tol:
        raise RuntimeError(f"force FD gate FAILED: max err {err:.2e} (rel {err/scale:.2e})")
    return {"max_fd_err": err, "rel_err": err / scale, "passed": True}


def verify_spec_vs_checkpoint(sim, atoms, tol: float = 1e-5) -> dict:
    """Fail-closed trace gate: pure-NumPy spec.forward_energy vs checkpoint."""
    from .spec import extract_params, forward_energy

    models = getattr(sim.calculator, "models", None)
    if not models:
        raise RuntimeError("calculator does not expose .models for spec extraction")
    params = extract_params(models[0])
    e_ckpt = sim.energy(atoms.copy())
    cell = atoms.cell.array if np.any(atoms.pbc) else None
    e_spec = forward_energy(
        atoms.positions,
        atoms.get_atomic_numbers(),
        params,
        cell=cell,
        pbc=atoms.pbc,
    )
    rel = abs(e_spec - e_ckpt) / max(1.0, abs(e_ckpt))
    if rel >= tol:
        raise RuntimeError(
            f"spec trace gate FAILED: spec={e_spec:.8f} ckpt={e_ckpt:.8f} rel={rel:.2e} >= {tol:.2e}"
        )
    return {"e_spec": e_spec, "e_ckpt": e_ckpt, "rel_err": rel, "passed": True}
