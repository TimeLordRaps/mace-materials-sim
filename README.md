# mace-materials-sim

**Executable simulation extraction from a universal interatomic potential (MACE-MP).**

Following the Program-As-Weights contract used for CellSim (CellGemma) and ESM-Sim (ESMFold2): read a dynamical object out of a frozen checkpoint's weights, specify it exactly, execute it as a simulation, verify with a fail-closed trace gate, and score on measured data.

## Thesis

MACE-MP (`mace_mp`, small: ScaleShiftMACE, 2 interaction layers, 3.85M params) is a universal machine-learned interatomic potential trained on Materials Project data. Its energy/forces define an executable landscape over atomic configurations — the materials analog of ESM-Sim's distogram potential, but for crystals. Extraction targets:

1. **Energy/forces as simulator**: relaxation (gradient descent on E) as the dynamics; crystal structure prediction as basin search (the DAO-P pattern: energy-guided sampling).
2. **Trace gate**: compiled block vs independent NumPy specification, fail-closed (relative error < 10⁻²; in practice ~10⁻⁶).
3. **Conjoint chain**: CellSim (blend prior) → ESM-Sim (interface adjudication) → MACE (materials energy ranking) — three simulators, one contract, each adjudicating the previous one's proposals.

## Status

- `simulator.py`: executable wrapper (energy/forces/stress via checkpoint, FIRE relaxation, basin hopping). This is the compiled-block side.
- `trace_gate.py`: wrapper-vs-ASE verification + force = −∇E finite-difference check.
- `spec.py` (next): independent NumPy reimplementation of the MACE forward (radial basis, equivariant tensor products, message passing, readout) — the contract's step 1. The checkpoint forward serves as reference until the spec lands.
- Tests: Si diamond / NaCl relaxation to known lattice constants; energy conservation under relaxation.

## First measurements (ubiquitin Cα ranking, carbon-only)

MACE energy discriminates coarsely (native-like ≪ decoy by ~20 eV) but does not fine-rank crystal vs near-native minimum — materials energy as verifier, not fine potential, at Cα resolution. See `CONJOINT` findings in the esmfold2-simulator repo.

## Layout

```
src/mace_materials_sim/
  simulator.py    # MaceSimulator: energy/forces/stress, relax, basin hopping
  trace_gate.py   # fail-closed verification vs ASE calculator
tests/
scripts/
  crystal_tests.py  # Si/NaCl relaxation benchmarks
```

Private working repository. Base model: MACE-MP (used under its released terms; not redistributed here).
