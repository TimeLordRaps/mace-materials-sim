"""Out-of-distribution general-chemistry & materials physics benchmark for MACE-Materials-Sim.

Tests generality across the periodic table and atomic modalities without fitting:
  1. Cross-chemistry PBC pure-NumPy spec trace gates + 5-point EOS & cell relaxation:
     - Cu (FCC, a_exp=3.615 A), Al (FCC, a_exp=4.050 A),
       MgO (rocksalt, a_exp=4.212 A), GaAs (zincblende, a_exp=5.653 A).
  2. Polymorph energy ranking + bounded hard Crystal Structure Prediction (CSP):
     - Si polymorphs (diamond vs beta-Sn vs fcc) and NaCl (rocksalt vs zincblende vs CsCl);
     - Bounded random starts and 1.5 A Gaussian kicks scored via periodic_sorted_dist_rmsd.
  3. OOD defect & surface thermochemistry on diamond Si:
     - Relaxed 64->63 atom monovacancy formation energy E_f (eV);
     - Si(100) slab surface energy gamma (eV/A^2 and J/m^2).
  4. All-atom organic/peptide C/N/O/H molecule check (CH3CONHCH3):
     - Pure-NumPy C/N/O/H trace gate + minimum vs distorted decoys + relaxation check.

Saves `ood_materials_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk, diamond100

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from csp_hard import periodic_sorted_dist_rmsd, random_start
from mace_materials_sim.simulator import MaceSimulator
from mace_materials_sim.spec import extract_params, forward_energy, spec_forces_fd
from mace_materials_sim.trace_gate import verify_forces_fd, verify_spec_vs_checkpoint

EV_PER_A2_TO_J_PER_M2 = 16.02176634


def build_nma_molecule() -> Atoms:
    """Construct N-methylacetamide (CH3-C(=O)-NH-CH3, 12 atoms: C, N, O, H) equilibrium-like geometry."""
    # Trans-peptide planar amide backbone in z=0 plane with tetrahedral methyls
    symbols = ["C", "C", "O", "N", "H", "C", "H", "H", "H", "H", "H", "H"]
    pos = np.array(
        [
            [-1.30, 0.90, 0.00],   # C_alpha (acetyl CH3)
            [0.00, 0.15, 0.00],    # C=O carbonyl carbon
            [0.05, -1.08, 0.00],   # O carbonyl oxygen
            [1.15, 0.86, 0.00],    # N amide nitrogen
            [1.10, 1.87, 0.00],    # H_N amide proton
            [2.44, 0.20, 0.00],    # C_methyl (N-CH3)
            [-1.35, 1.53, 0.89],   # H1 on acetyl CH3
            [-1.35, 1.53, -0.89],  # H2 on acetyl CH3
            [-2.14, 0.21, 0.00],   # H3 on acetyl CH3
            [3.22, 0.96, 0.00],    # H4 on N-CH3
            [2.56, -0.43, 0.89],   # H5 on N-CH3
            [2.56, -0.43, -0.89],  # H6 on N-CH3
        ],
        dtype=np.float64,
    )
    return Atoms(symbols=symbols, positions=pos, pbc=False)


def bounded_random_start(ref: Atoms, rng: np.random.Generator, min_dist: float = 1.3) -> Atoms:
    """Uniform random fractional coordinates with minimum-distance rejection sampling."""
    cell = ref.cell.array
    has_pbc = bool(np.any(ref.pbc))
    for _ in range(500):
        cand = ref.copy()
        cand.positions = rng.random((len(ref), 3)) @ cell
        dists = cand.get_all_distances(mic=has_pbc)
        np.fill_diagonal(dists, np.inf)
        if float(np.min(dists)) >= min_dist:
            return cand
    return random_start(ref, rng)


def main() -> None:
    t_start = time.perf_counter()
    device = "cpu"
    print("Loading MACE-MP (small) on cpu (float64)...", flush=True)
    sim = MaceSimulator(model="small", device=device, dtype="float64")
    params = extract_params(sim.calculator.models[0])

    out: dict = {
        "model": "mace_mp (small)",
        "device": device,
        "dtype": "float64",
        "cross_chemistry_eos": [],
        "spec_mgo_prim_max_dF_eV_A": None,
        "polymorph_ranking": {},
        "hard_csp": [],
        "si_vacancy_and_surface": {},
        "organic_peptide_nma": {},
    }

    # --- 1. Cross-Chemistry PBC Spec Gates & 5-point EOS + Cell Relaxation ---
    print("=== 1. Cross-chemistry PBC spec gates & EOS ===", flush=True)
    mgo_prim = bulk("MgO", "rocksalt", a=4.212, cubic=False)
    mgo_prim.positions = mgo_prim.positions + np.random.default_rng(1).normal(
        0.0, 0.03, size=mgo_prim.positions.shape
    )
    out["spec_mgo_prim_max_dF_eV_A"] = round(
        float(
            np.max(
                np.abs(
                    spec_forces_fd(
                        mgo_prim.positions,
                        mgo_prim.get_atomic_numbers(),
                        params,
                        cell=mgo_prim.cell.array,
                        pbc=mgo_prim.pbc,
                    )
                    - sim.forces(mgo_prim)
                )
            )
        ),
        7,
    )
    print(f"  MgO 2-atom PBC spec FD force max |dF|={out['spec_mgo_prim_max_dF_eV_A']:.2e} eV/A", flush=True)

    chem_specs = [
        ("Cu", "Cu", "fcc", 3.615),
        ("Al", "Al", "fcc", 4.050),
        ("MgO", "MgO", "rocksalt", 4.212),
        ("GaAs", "GaAs", "zincblende", 5.653),
    ]
    for label, sym, proto, a_exp in chem_specs:
        atoms0 = bulk(sym, proto, a=a_exp, cubic=True)
        rng = np.random.default_rng(1)
        atoms_d = atoms0.copy()
        atoms_d.positions = atoms_d.positions + rng.normal(0.0, 0.03, size=atoms_d.positions.shape)
        gate_e = verify_spec_vs_checkpoint(sim, atoms_d, tol=1e-5)

        scan = []
        for s in [0.94, 0.97, 1.00, 1.03, 1.06]:
            a_test = a_exp * s
            at = bulk(sym, proto, a=a_test, cubic=True)
            scan.append({"a": round(a_test, 4), "energy_eV": round(sim.energy(at), 6)})
        best_scan = min(scan, key=lambda r: r["energy_eV"])

        # Continuous FrechetCellFilter relaxation from +3% strained cell
        strained = bulk(sym, proto, a=a_exp * 1.03, cubic=True)
        rel_at, n_steps, fmax = sim.relax(strained, max_steps=35, fmax=5e-3, relax_cell=True)
        a_relaxed = float(np.cbrt(rel_at.get_volume()))
        err_pct = 100.0 * (a_relaxed - a_exp) / a_exp

        row = {
            "material": label,
            "prototype": proto,
            "a_exp_A": a_exp,
            "spec_rel_E": gate_e["rel_err"],
            "eos_scan": scan,
            "eos_grid_min_a_A": best_scan["a"],
            "a_relaxed_A": round(a_relaxed, 4),
            "a_error_pct": round(err_pct, 2),
            "relax_steps": n_steps,
            "fmax": fmax,
            "e_relaxed_per_atom_eV": round(sim.energy(rel_at) / len(rel_at), 5),
        }
        out["cross_chemistry_eos"].append(row)
        print(
            f"  {label:4s} ({proto:10s}): spec relE={row['spec_rel_E']:.2e} | "
            f"a_rel={a_relaxed:.3f} A vs exp {a_exp:.3f} A ({err_pct:+.2f}%, {n_steps} steps)",
            flush=True,
        )

    # --- 2. Polymorph Competition & Bounded Hard CSP ---
    print("\n=== 2. Polymorph Ranking & Bounded Hard CSP ===", flush=True)

    def beta_sn_si(a=4.68, c=2.585):
        frac = [(0, 0, 0), (0, 0.5, 0.25), (0.5, 0.5, 0.5), (0.5, 0, 0.75)]
        cell = np.diag([a, a, c])
        return Atoms("Si4", positions=np.array(frac) @ cell, cell=cell, pbc=True)

    si_poly = {}
    for pname, pat in [
        ("diamond (exp)", bulk("Si", "diamond", a=5.431, cubic=True)),
        ("beta-Sn", beta_sn_si()),
        ("fcc", bulk("Si", "fcc", a=3.85, cubic=True)),
    ]:
        rat, _, _ = sim.relax(pat.copy(), max_steps=35, fmax=5e-3, relax_cell=True)
        si_poly[pname] = round(sim.energy(rat) / len(rat), 5)

    nacl_poly = {}
    for pname, pat in [
        ("rocksalt (exp)", bulk("NaCl", "rocksalt", a=5.640)),
        ("zincblende", bulk("NaCl", "zincblende", a=6.10)),
        ("cesiumchloride", bulk("NaCl", "cesiumchloride", a=3.50)),
    ]:
        rat, _, _ = sim.relax(pat.copy(), max_steps=35, fmax=5e-3, relax_cell=True)
        nacl_poly[pname] = round(sim.energy(rat) / len(rat), 5)

    out["polymorph_ranking"] = {"Si_eV_per_atom": si_poly, "NaCl_eV_per_atom": nacl_poly}
    print(f"  Si polymorphs (eV/atom): {si_poly}", flush=True)
    print(f"  NaCl polymorphs (eV/atom): {nacl_poly}", flush=True)

    rng_csp = np.random.default_rng(42)
    for cname, ref in [
        ("Si_diamond_8atom", bulk("Si", "diamond", a=5.431, cubic=True)),
        ("NaCl_rocksalt_8atom", bulk("NaCl", "rocksalt", a=5.640)),
    ]:
        e_ref = sim.energy(ref) / len(ref)
        # 1.5 A Gaussian kick + relax
        kicked = ref.copy()
        kicked.positions = kicked.positions + rng_csp.normal(0.0, 1.5, size=kicked.positions.shape)
        rel_kick, _, _ = sim.relax(kicked, max_steps=80, fmax=1e-2)
        de_kick = (sim.energy(rel_kick) / len(rel_kick)) - e_ref
        rmsd_kick = periodic_sorted_dist_rmsd(rel_kick, ref)
        print(
            f"  CSP {cname} 1.5A kick: dE={de_kick:+.4f} eV/at RMSD={rmsd_kick:.3f} A",
            flush=True,
        )

        # Bounded random start (min_dist >= 1.4 A) + basin hopping (3 hops, 50 FIRE steps max/hop)
        rs = bounded_random_start(ref, rng_csp, min_dist=1.4)
        bh_best, bh_e, _ = sim.basin_hopping(
            rs, n_hops=3, kick=0.8, seed=42, min_dist=0.9, relax_steps=50, relax_fmax=2e-2
        )
        de_bh = (bh_e / len(bh_best)) - e_ref
        rmsd_bh = periodic_sorted_dist_rmsd(bh_best, ref)

        csp_row = {
            "system": cname,
            "ref_eV_per_atom": round(e_ref, 5),
            "kick_1.5A_dE_per_atom": round(de_kick, 4),
            "kick_1.5A_pbc_dist_rmsd": round(rmsd_kick, 4),
            "random_bh3_dE_per_atom": round(de_bh, 4),
            "random_bh3_pbc_dist_rmsd": round(rmsd_bh, 4),
        }
        out["hard_csp"].append(csp_row)
        print(
            f"  CSP {cname} rand+BH3: dE={de_bh:+.4f} eV/at RMSD={rmsd_bh:.3f} A",
            flush=True,
        )

    # --- 3. OOD Si Monovacancy & Si(100) Surface Energy ---
    print("\n=== 3. OOD Si Monovacancy & Si(100) Surface Energy ===", flush=True)
    # Use relaxed bulk diamond Si lattice parameter for thermodynamic consistency
    si_unit = bulk("Si", "diamond", a=5.431, cubic=True)
    si_unit, _, _ = sim.relax(si_unit, max_steps=35, fmax=1e-3, relax_cell=True)
    a_si = float(np.cbrt(si_unit.get_volume()))
    mu_si = sim.energy(si_unit) / len(si_unit)

    sc64 = bulk("Si", "diamond", a=a_si, cubic=True).repeat((2, 2, 2))
    e_64 = sim.energy(sc64)
    sc63 = sc64.copy()
    del sc63[0]
    e_vac_unrel = sim.energy(sc63) - (63.0 / 64.0) * e_64
    sc63_rel, n_vac, f_vac = sim.relax(sc63, max_steps=60, fmax=1e-2)
    e_vac_rel = sim.energy(sc63_rel) - (63.0 / 64.0) * e_64
    print(f"  Si monovacancy: unrel={e_vac_unrel:.3f} eV -> rel={e_vac_rel:.3f} eV ({n_vac} steps)", flush=True)

    slab = diamond100("Si", size=(2, 2, 8), a=a_si, vacuum=10.0)
    slab.info.clear()  # diamond100 stores ndarray in .info which breaks MACECalculator._infos_equal
    slab.pbc = [True, True, True]
    cell_area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
    e_slab_unrel = sim.energy(slab)
    gamma_unrel = (e_slab_unrel - len(slab) * mu_si) / (2.0 * cell_area)
    slab_rel, n_slab, f_slab = sim.relax(slab, max_steps=60, fmax=1e-2)
    e_slab_rel = sim.energy(slab_rel)
    gamma_rel = (e_slab_rel - len(slab_rel) * mu_si) / (2.0 * cell_area)
    print(
        f"  Si(100) surface gamma: unrel={gamma_unrel * EV_PER_A2_TO_J_PER_M2:.3f} J/m^2 -> "
        f"rel={gamma_rel * EV_PER_A2_TO_J_PER_M2:.3f} J/m^2 ({n_slab} steps)",
        flush=True,
    )

    out["si_vacancy_and_surface"] = {
        "a_si_eq_A": round(a_si, 4),
        "mu_si_eV_per_atom": round(mu_si, 5),
        "vacancy_unrelaxed_eV": round(e_vac_unrel, 4),
        "vacancy_relaxed_eV": round(e_vac_rel, 4),
        "vacancy_relax_steps": n_vac,
        "slab_atoms": len(slab),
        "slab_area_A2": round(cell_area, 3),
        "si100_unrelaxed_J_m2": round(gamma_unrel * EV_PER_A2_TO_J_PER_M2, 3),
        "si100_relaxed_J_m2": round(gamma_rel * EV_PER_A2_TO_J_PER_M2, 3),
        "si100_relaxed_eV_A2": round(gamma_rel, 5),
        "slab_relax_steps": n_slab,
    }
    print(
        f"  Si monovacancy: E_f(unrel)={e_vac_unrel:.3f} eV -> E_f(rel)={e_vac_rel:.3f} eV "
        f"(lit ~3.2-3.6 eV) | Si(100) gamma={out['si_vacancy_and_surface']['si100_relaxed_J_m2']:.3f} J/m^2",
        flush=True,
    )

    # --- 4. All-atom Organic / Peptide C/N/O/H Molecule (CH3CONHCH3) ---
    print("\n=== 4. All-atom Organic/Peptide C/N/O/H Check (CH3CONHCH3) ===", flush=True)
    nma0 = build_nma_molecule()
    gate_nma = verify_spec_vs_checkpoint(sim, nma0, tol=1e-5)
    gate_nma_f = verify_forces_fd(sim, nma0, tol=5e-3)
    e_init = sim.energy(nma0)
    nma_rel, n_nma, f_nma = sim.relax(nma0.copy(), max_steps=80, fmax=5e-3)
    e_rel = sim.energy(nma_rel)
    rmsd_rel = float(np.sqrt(np.mean(np.sum((nma_rel.positions - nma0.positions) ** 2, axis=1))))

    # Compare relaxed NMA vs distorted decoys (stretched 1.25x, compressed 0.80x, 0.4 A Gaussian noise)
    nma_stretch = nma_rel.copy()
    nma_stretch.positions *= 1.25
    nma_comp = nma_rel.copy()
    nma_comp.positions *= 0.80
    nma_noisy = nma_rel.copy()
    nma_noisy.positions += np.random.default_rng(3).normal(0.0, 0.4, size=nma_noisy.positions.shape)

    de_stretch = sim.energy(nma_stretch) - e_rel
    de_comp = sim.energy(nma_comp) - e_rel
    de_noisy = sim.energy(nma_noisy) - e_rel

    out["organic_peptide_nma"] = {
        "formula": "CH3CONHCH3 (12 atoms: C, N, O, H)",
        "spec_rel_E": gate_nma["rel_err"],
        "force_fd_rel_err": gate_nma_f["rel_err"],
        "e_init_eV": round(e_init, 5),
        "e_relaxed_eV": round(e_rel, 5),
        "relax_steps": n_nma,
        "rmsd_init_vs_relaxed_A": round(rmsd_rel, 4),
        "decoy_stretch_1.25x_dE_eV": round(de_stretch, 4),
        "decoy_compress_0.80x_dE_eV": round(de_comp, 4),
        "decoy_noise_0.4A_dE_eV": round(de_noisy, 4),
        "beats_all_decoys": bool(de_stretch > 0 and de_comp > 0 and de_noisy > 0),
    }
    print(
        f"  NMA spec relE={gate_nma['rel_err']:.2e}, FD_F={gate_nma_f['rel_err']:.2e} | "
        f"relax RMSD={rmsd_rel:.3f} A | decoys dE=({de_stretch:+.2f}, {de_comp:+.2f}, {de_noisy:+.2f}) eV",
        flush=True,
    )

    out["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    out_path = ROOT / "ood_materials_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
