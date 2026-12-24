#!/usr/bin/env python
"""Symmetry-constrained relaxation of verified candidates with a universal machine-learning potential.

Run AFTER evaluation/02 (whose snapped structures have exact symmetry) and BEFORE spending DFT time:

    python evaluation/02b_mlip_relax.py --passed-dir results/run_001/verified/passed --out-dir results/run_001/relaxed --model mace

What it does per structure
  * ASE ``FixSymmetry`` keeps the space-group symmetry fixed during the relaxation (forces and stress are symmetrised, so a = b,
    gamma = 120 deg, atoms on their Wyckoff positions stay exact) while ``FrechetCellFilter`` relaxes the cell, i.e. only the free
    parameters (e.g. a and c of a hexagonal cell) move to their local energy minimum.
  * The spin labels travel with the atoms (same atom order); the parent group relates the up and down sublattices, so the
    relaxed structure keeps its altermagnetic symmetry by construction. findspingroup re-verifies it afterwards.
  * Rejected: not converged (unless --keep-unconverged), |volume change| above --max-volume-change, symmetry (space group) changed,
    no longer an altermagnet.

IMPORTANT limitation: MACE-MP-0 and MatterSim are not spin-polarised potentials. They know nothing about the up/down moments; the
relaxation finds the geometry the potential prefers for these atoms. It removes generation noise and gives sensible lattice
constants; it does not tell you whether the assigned magnetic order is the ground state (that needs DFT).

Models: --model mace      MACE-MP-0 (pip install mace-torch; weights are downloaded automatically on first use; tested)
        --model mattersim MatterSim (pip install mattersim; NOT tested by the author)
        --model test-lj   Lennard-Jones, for the unit tests only (physically meaningless)
Writes <out-dir>/relaxed/*.mcif, <out-dir>/passed/*.mcif (relaxed, converged, symmetry kept, still an altermagnet) and relaxation.csv.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, LBFGS
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import analyze_spin_group, discretize_spins, magmom_vectors, neel_axis_projection, parse_mcif, write_mcif  # noqa: E402
from symmetry_snap import canonicalize  # noqa: E402


def load_calculator(args):
    if args.model == "mace":
        from mace.calculators import mace_mp

        return mace_mp(model=args.mace_model, device=args.device, default_dtype="float64")
    if args.model == "mattersim":
        from mattersim.forcefield import MatterSimCalculator

        return MatterSimCalculator(load_path=args.mattersim_model, device=args.device)
    if args.model == "test-lj":
        from ase.calculators.lj import LennardJones

        return LennardJones(sigma=2.2, epsilon=0.2, rc=6.0)
    raise ValueError(args.model)


def spacegroup(s: Structure, symprec: float) -> int:
    try:
        return SpacegroupAnalyzer(s, symprec=symprec, angle_tolerance=1.0).get_space_group_number()
    except Exception:  # noqa: BLE001
        return -1


def relax_one(path: Path, calc, args) -> tuple[dict, Structure | None, np.ndarray | None]:
    row = {"sample": path.stem, "formula": "", "n_atoms": 0, "converged": False, "steps": 0, "energy_per_atom_eV": "", "volume_change_pct": "",
           "max_force_final": "", "spacegroup_before": "", "spacegroup_after": "", "symmetry_kept": False, "abc_before": "", "angles_before": "",
           "abc_after": "", "angles_after": "", "is_altermagnet": False, "wave_type": "", "spin_space_group": "", "passed": False, "seconds": "", "error": ""}
    t0 = time.time()
    try:
        s = parse_mcif(path)
        spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
        row["formula"], row["n_atoms"] = s.composition.reduced_formula, len(s)
        bare = Structure(s.lattice, s.species, s.frac_coords)  # the potential is spin-agnostic: no magmom properties
        row["spacegroup_before"] = spacegroup(bare, args.symprec)
        row["abc_before"], row["angles_before"] = [round(x, 4) for x in bare.lattice.abc], [round(x, 3) for x in bare.lattice.angles]
        atoms = AseAtomsAdaptor.get_atoms(bare)
        atoms.calc = calc
        atoms.set_constraint(FixSymmetry(atoms, symprec=args.symprec))
        v0 = atoms.get_volume()
        opt_cls = {"fire": FIRE, "lbfgs": LBFGS}[args.optimizer]
        opt = opt_cls(FrechetCellFilter(atoms), logfile=None)
        row["converged"] = bool(opt.run(fmax=args.fmax, steps=args.steps))
        row["steps"] = int(opt.nsteps)
        relaxed = AseAtomsAdaptor.get_structure(atoms)
        relaxed = Structure(relaxed.lattice, relaxed.species, relaxed.frac_coords % 1.0)
        if args.decimals_lattice >= 0:  # fixed-precision numbers, equal quantities stay exactly equal
            relaxed, _ = canonicalize(relaxed, args.decimals_lattice, args.decimals_frac)
        row["energy_per_atom_eV"] = round(float(atoms.get_potential_energy()) / len(atoms), 4)
        row["max_force_final"] = round(float(np.abs(atoms.get_forces()).max()), 4)
        row["volume_change_pct"] = round(100 * (atoms.get_volume() / v0 - 1.0), 2)
        row["spacegroup_after"] = spacegroup(relaxed, args.symprec)
        row["symmetry_kept"] = bool(row["spacegroup_after"] == row["spacegroup_before"])
        row["abc_after"], row["angles_after"] = [round(x, 4) for x in relaxed.lattice.abc], [round(x, 3) for x in relaxed.lattice.angles]
        row["seconds"] = round(time.time() - t0, 1)
        return row, relaxed, spins
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:150]}"
        row["seconds"] = round(time.time() - t0, 1)
        return row, None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passed-dir", required=True, help="evaluation/02 output: <out>/passed (snapped structures)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="mace", choices=["mace", "mattersim", "test-lj"])
    ap.add_argument("--mace-model", default="medium", help="MACE-MP-0 variant: small | medium | large, or a path to a model file")
    ap.add_argument("--mattersim-model", default="MatterSim-v1.0.0-1M.pth")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--fmax", type=float, default=0.02, help="force convergence in eV/A")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--optimizer", default="fire", choices=["fire", "lbfgs"])
    ap.add_argument("--symprec", type=float, default=0.01, help="tolerance used to detect the symmetry that is kept fixed (inputs are snapped, so 0.01 is plenty)")
    ap.add_argument("--max-volume-change", type=float, default=0.30, help="reject if |dV/V| exceeds this fraction")
    ap.add_argument("--space-tol", type=float, default=0.02)
    ap.add_argument("--decimals-lattice", type=int, default=4, help="round relaxed lattice lengths / angles to this many decimals (-1: no rounding)")
    ap.add_argument("--decimals-frac", type=int, default=6, help="round non-rational fractional coordinates to this many decimals")
    ap.add_argument("--keep-unconverged", action="store_true")
    ap.add_argument("--max-structures", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    files = sorted(Path(args.passed_dir).glob("*.mcif"))
    if args.max_structures:
        files = files[: args.max_structures]
    if not files:
        sys.exit(f"no .mcif files in {args.passed_dir}")
    out = Path(args.out_dir)
    for sub in ("relaxed", "passed"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.mcif"):
            old.unlink()
    calc = load_calculator(args)

    rows = []
    for i, f in enumerate(files, 1):
        row, relaxed, spins = relax_one(f, calc, args)
        if relaxed is not None:
            write_mcif(relaxed, spins.tolist(), out / "relaxed" / f"{f.stem}.mcif")
            try:
                ssg = analyze_spin_group(out / "relaxed" / f"{f.stem}.mcif", space_tol=args.space_tol)
                row.update({"is_altermagnet": ssg["is_altermagnet"], "wave_type": ssg["wave_type"], "spin_space_group": ssg["spin_space_group"]})
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"findspingroup: {str(exc)[:100]}"
            vol_ok = abs(float(row["volume_change_pct"])) / 100 <= args.max_volume_change
            row["passed"] = bool((row["converged"] or args.keep_unconverged) and vol_ok and row["symmetry_kept"] and row["is_altermagnet"])
            if row["passed"]:
                shutil.copyfile(out / "relaxed" / f"{f.stem}.mcif", out / "passed" / f"{f.stem}.mcif")
        rows.append(row)
        print(f"[{i}/{len(files)}] {row['sample']:<14s} {row['formula']:<12s} converged={row['converged']} steps={row['steps']} dV={row['volume_change_pct']}% "
              f"SG {row['spacegroup_before']}->{row['spacegroup_after']} AM={row['is_altermagnet']} passed={row['passed']} {row['error']}", flush=True)

    with open(out / "relaxation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"\nrelaxed {n}: converged {sum(r['converged'] for r in rows)}, symmetry kept {sum(r['symmetry_kept'] for r in rows)}, "
          f"still altermagnetic {sum(r['is_altermagnet'] for r in rows)}, passed all {sum(r['passed'] for r in rows)}")
    print(f"details: {out/'relaxation.csv'}   passed (relaxed) structures: {out/'passed'}")


if __name__ == "__main__":
    main()
