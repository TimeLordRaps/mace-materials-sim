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

from mace_materials_sim.spec import forward_energy

CKPT = r"C:\Users\tyler\.cache\mace\20231210mace128L0_energy_epoch249model"
PW_LINEAR = 0.08838834764831845
PW_SKIP = 0.009369146112448268


def extract_params(model) -> dict:
    params = {
        k: v.detach().cpu().numpy().astype(np.float64)
        for k, v in model.state_dict().items()
    }
    for layer in range(2):
        params[f"interactions.{layer}.linear_up.path_weight"] = np.array(PW_LINEAR)
        params[f"interactions.{layer}.linear.path_weight"] = np.array(PW_LINEAR)
        params[f"interactions.{layer}.skip_tp.path_weight"] = np.array(PW_SKIP)
        params[f"products.{layer}.linear.path_weight"] = np.array(PW_LINEAR)
        sc = model.products[layer].symmetric_contractions.contractions[0]
        params[f"products.{layer}.symmetric_contractions.contractions.0"] = {
            "U_matrix_1": sc.U_matrix_1.detach().cpu().numpy().astype(np.float64),
            "U_matrix_2": sc.U_matrix_2.detach().cpu().numpy().astype(np.float64),
            "U_matrix_3": sc.U_matrix_3.detach().cpu().numpy().astype(np.float64),
            "weights.0": sc.weights[0].detach().cpu().numpy().astype(np.float64),
            "weights.1": sc.weights[1].detach().cpu().numpy().astype(np.float64),
            "weights_max": sc.weights_max.detach().cpu().numpy().astype(np.float64),
        }
    return params


def gate(calc, params, symbols, pos, zs, label):
    atoms = Atoms(symbols, positions=pos)
    atoms.calc = calc
    e_torch = atoms.get_potential_energy()
    e_np = forward_energy(np.asarray(pos, dtype=np.float64), np.asarray(zs), params)
    rel = abs(e_np - e_torch) / abs(e_torch)
    status = "PASS" if rel < 1e-5 else "FAIL"
    print(f"{label}: torch={e_torch:.10f} numpy={e_np:.10f} rel={rel:.3e} {status}", flush=True)
    return rel < 1e-5


def main():
    calc = MACECalculator(model_paths=CKPT, device="cpu", default_dtype="float64")
    params = extract_params(calc.models[0])
    ok = True
    ok &= gate(
        calc, params, "Si4",
        [[0.0, 0.0, 0.0], [1.36, 1.36, 1.36], [2.72, 0.0, 0.0], [1.36, -1.36, 1.36]],
        [14, 14, 14, 14], "Si4 cluster",
    )
    ok &= gate(
        calc, params, "Si2O2",
        [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.8, 1.4, 0.0], [0.8, 0.5, 1.3]],
        [14, 14, 8, 8], "Si2O2 cluster",
    )
    print("FULL FORWARD GATE:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
