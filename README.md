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

Full details and honest boundaries (in-distribution crystal training, coarse Cα ranking) are in [`paper/mace_materials_sim.pdf`](paper/mace_materials_sim.pdf).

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
├── scripts/                             # full_forward_gate.py, crystal_tests.py, csp_test.py, csp_hard.py
└── tests/                               # Pytest suite (spec + simulator + trace gates)
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Base model: MACE-MP (ACEsuit, used under its released terms).
