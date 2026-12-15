"""Unit tests for MaceSimulator, fail-closed trace gates, PBC edges, and E(3) invariance."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes

from mace_materials_sim.simulator import MaceSimulator
from mace_materials_sim.spec import (
    build_neighbor_edges,
    forward_energy,
    spherical_harmonics_e3nn,
)
from mace_materials_sim.trace_gate import verify_forces_fd, verify_wrapper


class _HarmonicDimerCalc(Calculator):
    """Exact analytical pair spring calculator (V = 0.5*k*(r-r0)^2) for CPU tests."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, r0: float = 2.0, k: float = 4.0, energy_bias: float = 0.0):
        super().__init__()
        self.r0 = r0
        self.k = k
        self.energy_bias = energy_bias

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.positions
        n = len(pos)
        energy = self.energy_bias
        forces = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dvec = atoms.get_distance(i, j, mic=bool(np.any(atoms.pbc)), vector=True)
                r = float(np.linalg.norm(dvec))
                if r > 1e-12:
                    energy += 0.5 * self.k * (r - self.r0) ** 2
                    f_mag = self.k * (r - self.r0) / r
                    forces[i] += f_mag * dvec
                    forces[j] -= f_mag * dvec
        self.results = {
            "energy": float(energy),
            "forces": forces,
            "stress": np.zeros(6, dtype=np.float64),
        }


def test_relax_returns_integer_step_count_and_lowers_energy() -> None:
    atoms = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    sim = MaceSimulator(calculator=_HarmonicDimerCalc(r0=2.0, k=4.0))
    e0 = sim.energy(atoms)
    relaxed, n_steps, fmax = sim.relax(atoms.copy(), max_steps=100, fmax=1e-4)
    e1 = sim.energy(relaxed)
    assert type(n_steps) is int
    assert n_steps >= 1
    assert fmax < 1e-4
    assert e1 < e0


def test_basin_hopping_recovers_dimer_ground_state() -> None:
    atoms = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [3.2, 0.0, 0.0]])
    sim = MaceSimulator(calculator=_HarmonicDimerCalc(r0=2.0, k=4.0))
    best, e_best, hist = sim.basin_hopping(atoms, n_hops=4, kick=0.3, seed=0)
    assert e_best == pytest.approx(0.0, abs=1e-6)
    assert len(hist) == 5
    assert best.get_distance(0, 1) == pytest.approx(2.0, abs=1e-3)


def test_trace_gates_pass_and_fail_closed() -> None:
    atoms = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]])
    sim = MaceSimulator(calculator=_HarmonicDimerCalc(r0=2.0, k=4.0))
    res_w = verify_wrapper(sim, atoms, fresh_calculator=_HarmonicDimerCalc(r0=2.0, k=4.0))
    assert res_w["passed"] is True
    res_f = verify_forces_fd(sim, atoms)
    assert res_f["passed"] is True

    with pytest.raises(RuntimeError, match="trace gate FAILED"):
        verify_wrapper(sim, atoms, fresh_calculator=_HarmonicDimerCalc(r0=2.0, k=4.0, energy_bias=0.5))

    class _BadForceCalc(_HarmonicDimerCalc):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["forces"] = self.results["forces"] * 0.5

    bad_sim = MaceSimulator(calculator=_BadForceCalc(r0=2.0, k=4.0))
    with pytest.raises(RuntimeError, match="force FD gate FAILED"):
        verify_forces_fd(bad_sim, atoms)


def test_build_neighbor_edges_pbc_matches_ase_diamond() -> None:
    from ase.neighborlist import neighbor_list

    si = bulk("Si", "diamond", a=5.431, cubic=True)
    # Shift all atoms by an arbitrary vector and wrap
    si_shifted = si.copy()
    si_shifted.positions += np.array([1.7, -2.3, 4.1])
    si_shifted.wrap()

    src_np, dst_np, r_np, _ = build_neighbor_edges(
        si_shifted.positions, r_max=6.0, cell=si_shifted.cell.array, pbc=si_shifted.pbc
    )
    i_ase, j_ase, d_ase = neighbor_list("ijd", si, 6.0)
    assert len(r_np) == len(d_ase)
    assert np.allclose(np.sort(r_np), np.sort(d_ase), atol=1e-11)
    assert len(src_np) == len(dst_np)


def test_forward_energy_e3_translation_and_rotation_invariance() -> None:
    rng = np.random.default_rng(7)
    params = {
        "node_embedding.linear.weight": rng.normal(scale=0.1, size=89 * 128),
        "node_embedding.path_weight": np.array(0.105999788000636),
        "scale_shift.scale": np.array(1.0),
        "scale_shift.shift": np.array(0.0),
        "atomic_energies_fn.atomic_energies": rng.normal(size=89),
        "readouts.0.linear.weight": rng.normal(scale=0.1, size=128),
        "readouts.1.linear_1.weight": rng.normal(scale=0.1, size=128 * 16),
        "readouts.1.linear_2.weight": rng.normal(scale=0.1, size=16),
    }
    for layer in range(2):
        p = f"interactions.{layer}."
        params[p + "skip_tp.weight"] = rng.normal(scale=0.05, size=128 * 89 * 128)
        params[p + "skip_tp.path_weight"] = 0.009369146112448268
        params[p + "linear_up.weight"] = rng.normal(scale=0.05, size=128 * 128)
        params[p + "linear_up.path_weight"] = 0.08838834764831845
        params[p + "linear.weight"] = rng.normal(scale=0.05, size=4 * 128 * 128)
        params[p + "linear.path_weight"] = 0.08838834764831845
        params[p + "conv_tp_weights.layer0.weight"] = rng.normal(scale=0.1, size=(10, 64))
        params[p + "conv_tp_weights.layer1.weight"] = rng.normal(scale=0.1, size=(64, 64))
        params[p + "conv_tp_weights.layer2.weight"] = rng.normal(scale=0.1, size=(64, 64))
        params[p + "conv_tp_weights.layer3.weight"] = rng.normal(scale=0.1, size=(64, 512))
        pp = f"products.{layer}."
        params[pp + "linear.weight"] = rng.normal(scale=0.05, size=128 * 128)
        params[pp + "linear.path_weight"] = 0.08838834764831845
        params[pp + "symmetric_contractions.contractions.0"] = {
            "U_matrix_1": rng.normal(scale=0.1, size=(16, 1)),
            "U_matrix_2": np.zeros((16, 16, 4)),
            "U_matrix_3": np.zeros((16, 16, 16, 23)),
            "weights.0": rng.normal(scale=0.1, size=(89, 4, 128)),
            "weights.1": rng.normal(scale=0.1, size=(89, 1, 128)),
            "weights_max": rng.normal(scale=0.1, size=(89, 23, 128)),
        }

    pos = np.array([[0.0, 0.0, 0.0], [1.4, 1.2, 0.5], [2.5, -0.4, 1.1], [0.8, 1.9, -1.2]])
    zs = np.array([14, 14, 8, 8])
    e0 = forward_energy(pos, zs, params)

    # Random orthogonal rotation R (det=+1) + translation
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    pos_rot = pos @ q.T + np.array([12.3, -4.5, 7.8])
    e_rot = forward_energy(pos_rot, zs, params)
    assert e_rot == pytest.approx(e0, rel=1e-11, abs=1e-11)

    # Check spherical harmonics norm is rotation-invariant per L-block
    dirs = np.array([[0.3, -0.7, 0.64]])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    sh0 = spherical_harmonics_e3nn(dirs, lmax=3)[0]
    sh1 = spherical_harmonics_e3nn(dirs @ q.T, lmax=3)[0]
    for sl in (slice(0, 1), slice(1, 4), slice(4, 9), slice(9, 16)):
        assert np.linalg.norm(sh0[sl]) == pytest.approx(np.linalg.norm(sh1[sl]), rel=1e-12)
