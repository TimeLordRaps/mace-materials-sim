<div align="center">

<h3>MACE-Materials-Sim: Executable Energy-Landscape Simulator Extracted from MACE-MP</h3>

<p><strong>Zero-SGD simulator extraction for atomistic materials:</strong> specify the MACE-MP universal potential forward pass exactly in pure NumPy (radial Bessel/cutoff basis, real spherical harmonics, equivariant tensor products, symmetric contractions, readouts, and periodic boundary conditions), verify it fail-closed against the checkpoint, and execute relaxation and crystal structure prediction dynamics.</p>

[![CI](https://github.com/TimeLordRaps/mace-materials-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/TimeLordRaps/mace-materials-sim/actions/workflows/ci.yml)
[![Paper (PDF)](https://img.shields.io/badge/Paper%20(PDF)-MACE--Materials--Sim-2563eb?logo=readthedocs&logoColor=white)](paper/mace_materials_sim.pdf)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-TimeLordRaps%2Fmace--materials--sim-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/TimeLordRaps/mace-materials-sim)
[![HF Space](https://img.shields.io/badge/Space-MACE%20EOS%20Explorer-0ea5e9?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/TimeLordRaps/mace-materials-sim-demo)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)

</div>

---

> **Disclaimer:** `mace-materials-sim` is an independent open-source research project. It is not affiliated with or endorsed by ACEsuit / MACE authors. MACE-MP is used under its released terms and is not redistributed here.

## Why this exists

Universal machine-learned interatomic potentials (`mace_mp`, small: `ScaleShiftMACE`, 2 interaction layers, 3.85M parameters) are normally treated as black-box oracles. Following the Program-As-Weights contract established in [CellSim](https://github.com/TimeLordRaps/cellgemma-plus), [ESMFold2 Simulator](https://github.com/TimeLordRaps/esmfold2-simulator), and [Universal Brain Sim](https://github.com/TimeLordRaps/universal-brain-sim), this repository:

1. **Specifies the full MACE-MP forward pass in pure NumPy** (`src/mace_materials_sim/spec.py`): Bessel basis + $p=5$ polynomial cutoff, component-normalized $L \le 3$ real spherical harmonics, scalar-by-SH tensor product, $L$-block linear mixing, body-order $\nu=3$ symmetric contractions, linear/MLP readouts, scale/shift, per-element reference energies, and minimum-image PBC edge enumeration.
2. **Verifies fail-closed** (`src/mace_materials_sim/trace_gate.py`): wrapper vs independent calculator instance, analytic forces vs central finite differences, and pure-NumPy spec vs checkpoint.
3. **Executes simulation dynamics** (`src/mace_materials_sim/simulator.py`): FIRE geometry/cell relaxation (`FrechetCellFilter` optional) and clash-guarded basin hopping.

## Measured Gates & Benchmarks (MACE-MP small, float64)

| Verification / Benchmark | Result | Gate / Reference |
|---|---|---|
| **NumPy spec vs checkpoint (`Si4` cluster)** | rel. energy `1.10e-7`, FD force rel. `1.19e-6` | `< 1e-5` / `< 1e-4` |
| **NumPy spec vs checkpoint (`Si2O2` cluster)** | rel. energy `1.24e-6`, FD force rel. `3.71e-7` | `< 1e-5` / `< 1e-4` |
| **NumPy spec vs checkpoint (`Si` diamond PBC)** | rel. energy **`6.21e-8`** | `< 1e-5` |
| **NumPy spec vs checkpoint (`NaCl` rocksalt PBC)** | rel. energy **`8.22e-8`** | `< 1e-5` |
| **EOS scan minimum (`Si` diamond / `NaCl` rocksalt)** | `5.431 Å` / `5.640 Å` | exact exp. at scan step |
| **Internal relaxation (0.05 Å displaced)** | Si `-42.735 → -42.955 eV`; NaCl `-26.987 → -27.035 eV` | $f_{\max} < 10^{-3}$ eV/Å |
| **Conjoint protein Cα coarse check (ubiquitin)** | crystal `-141.4 eV` vs 3 Å decoy `-122.0 eV` | coarse verifier only |

### Out-of-Distribution General-Chemistry & Materials Physics Suite (`scripts/ood_materials_benchmark.py`, `ood_materials_results.json`)

To verify that `MaceSimulator` preserves `mace_mp`'s full periodic-table generality without retraining or curve-fitting:

- **Cross-chemistry PBC pure-NumPy spec gates & cell-relaxed lattice constants (`float64`, `FrechetCellFilter` from `+3%` strain):**

| Material | Prototype | Spec Rel. Energy Err | Cell-Relaxed $a_0$ (Å) | Exp. $a_0$ (Å) | Error |
|---|---|---:|---:|---:|---:|
| **Cu** | FCC (`4` atoms) | `7.87e-8` | `3.6129` | `3.615` | **`-0.06%`** |
| **Al** | FCC (`4` atoms) | `1.78e-8` | `4.0537` | `4.050` | **`+0.09%`** |
| **MgO** | Rocksalt (`8` atoms) | `4.40e-8` (2-at PBC FD `5.00e-7` eV/Å) | `4.2536` | `4.212` | **`+0.99%`** |
| **GaAs** | Zincblende (`8` atoms) | `3.19e-8` | `5.7372` | `5.653` | **`+1.49%`** |

- **Polymorph ranking (cell-relaxed eV/atom):** `Si`: `diamond (exp) -5.37089` < `beta-Sn -5.13203` < `fcc -4.94661`; `NaCl`: `rocksalt (exp) -3.38079` < `zincblende -3.29492` < `cesiumchloride -3.23259`.
- **Bounded hard CSP (`1.5 Å` kick & `min_dist >= 1.4 Å` random start + 3-hop BH):** ionic `NaCl` recovers the exact rocksalt ground state from random coordinates (`ΔE = 0.0000 eV/at`, `pbc_dist_rmsd = 0.0004 Å`), whereas directional covalent `Si` stays trapped in higher-energy disordered basins under short hops (`+0.3016` / `+0.3202 eV/at`, `RMSD = 0.356` / `0.438 Å`) — an honest ionic-vs-covalent global-search boundary.
- **OOD defect & surface physics (`Si`, equilibrium $a = 5.4648\text{ Å}$):** 64→63 atom monovacancy formation energy `E_f = 2.0705 eV` (`2.1359 eV` unrelaxed; softer than PBE DFT `~3.2–3.6 eV` due to Materials Project-trained uMLIP bond-breaking softening); 32-atom `Si(100)` slab surface energy `γ = 1.636 J/m²` (`0.1021 eV/Å²`).
- **All-atom organic / peptide C/N/O/H validation (`CH3CONHCH3`, 12 atoms):** pure-NumPy trace gate `rel_E = 1.16e-8`, `FD_F = 1.09e-4` (PASS); relaxes tightly to planar trans-amide (`-68.0405 → -68.0785 eV`, `RMSD = 0.0252 Å`) and penalizes distorted decoys (`+11.57 eV` for `1.25×` stretch, `+22.68 eV` for `0.80×` compression, `+1066.47 eV` for `0.4 Å` noise).

Full details and honest boundaries (in-distribution crystal training, covalent CSP basin trapping, uMLIP vacancy softening) are in [`paper/mace_materials_sim.pdf`](paper/mace_materials_sim.pdf) and [`ood_materials_results.json`](ood_materials_results.json).

## Zero-SGD Simulator Extraction Family

| Domain | Base Model | GitHub Repo | Hugging Face Model | Live Space |
|---|---|---|---|---|
| **Single-Cell GRN (CellSim / CellGemma+)** | `google/cellgemma-e4b` | [`cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus) | [`TimeLordRaps/cellsim`](https://huggingface.co/TimeLordRaps/cellsim) · [`cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) | [CellGemma+ Studio](https://huggingface.co/spaces/TimeLordRaps/cellgemma-plus) |
| **Protein Structure (ESM-Sim)** | `biohub/ESMFold2.1-Cutoff2025` | [`esmfold2-simulator`](https://github.com/TimeLordRaps/esmfold2-simulator) | [`TimeLordRaps/esm-sim`](https://huggingface.co/TimeLordRaps/esm-sim) | [ESM-Sim v2 Demo](https://huggingface.co/spaces/TimeLordRaps/esm-sim-demo) |
| **Materials (MACE-Materials-Sim)** | `mace_mp` (small) | [`mace-materials-sim`](https://github.com/TimeLordRaps/mace-materials-sim) | [`TimeLordRaps/mace-materials-sim`](https://huggingface.co/TimeLordRaps/mace-materials-sim) | [MACE EOS Explorer](https://huggingface.co/spaces/TimeLordRaps/mace-materials-sim-demo) |
| **Human Connectome (Universal Brain Sim)** | `facebook/universal-brain-*` | [`universal-brain-sim`](https://github.com/TimeLordRaps/universal-brain-sim) | [`TimeLordRaps/universal-brain-sim`](https://huggingface.co/TimeLordRaps/universal-brain-sim) | [3D Connectome Lab](https://huggingface.co/spaces/TimeLordRaps/universal-brain-sim) |

## Quickstart

```bash
pip install -e ".[dev]"
pip install ase
python -m pytest tests -v          # 18 CPU tests (spec, PBC edges, E(3) invariance, trace gates)

# Full checkpoint integration (requires mace-torch)
pip install -e ".[mace,dev]"
python scripts/full_forward_gate.py
python scripts/crystal_tests.py
```

## Layout

```text
mace-materials-sim/
├── paper/mace_materials_sim.tex / .pdf  # Technical paper
├── space/                               # Static HF Space (EOS + 3D crystal viewer + spec gates)
├── src/mace_materials_sim/
│   ├── spec.py                          # Complete pure-NumPy MACE-MP spec (cluster + PBC + FD forces)
│   ├── simulator.py                     # MaceSimulator (energy/forces/stress, FIRE, basin hopping)
│   └── trace_gate.py                    # Fail-closed wrapper, FD force, and spec verification gates
├── scripts/                             # full_forward_gate.py, crystal_tests.py, csp_hard.py, ood_materials_benchmark.py
├── ood_materials_results.json           # Machine-readable cross-chemistry & OOD benchmark metrics
└── tests/                               # Pytest suite (spec + simulator + trace gates)
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Base model: MACE-MP (ACEsuit, used under its released terms).
