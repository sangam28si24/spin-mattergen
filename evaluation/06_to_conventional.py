#!/usr/bin/env python
"""Convert generated cells to the standard CONVENTIONAL cell of their space group (spins carried over); keep both versions.

    python evaluation/06_to_conventional.py --in-dir results/run_001/relaxed/passed --out-dir results/run_001/cells

Writes
  <out-dir>/primitive/      copies of the input cells exactly as generated / snapped / relaxed (these are the cells the model works in; they
                            are primitive or supercells, not necessarily the smallest primitive cell: see the column input_is_primitive)
  <out-dir>/conventional/   the standard conventional cells (centred cells have 2-4x the atoms of the primitive cell; supercells shrink to
                            the conventional cell), idealised by spglib, lengths/angles rounded to --decimals-lattice (equal values stay equal)
  <out-dir>/conversion.csv  atoms in / primitive / conventional, space group, lattice parameters, whether the conventional cell is still an
                            altermagnet of the same wave class (findspingroup re-check)

How spins are carried: spglib maps each atom of the input cell and of the conventional cell onto an atom of the primitive cell; a
conventional atom takes the spin of its primitive atom. This requires that no translation of the parent crystal flips spins, true for every
verified altermagnet (otherwise it would be a conventional antiferromagnet); if it is violated the structure is skipped with a reason.
Use the conventional folder for plots, publications or DFT if you prefer conventional cells: evaluation/03_export_vasp_dft.py --passed-dir <out-dir>/conventional.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import analyze_spin_group, discretize_spins, magmom_vectors, neel_axis_projection, parse_mcif, write_mcif  # noqa: E402
from symmetry_snap import to_conventional  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="cells to convert, e.g. results/<run>/relaxed/passed or .../novelty/novel")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--symprec", type=float, default=0.01, help="symmetry tolerance in A (inputs are snapped, so 0.01 is plenty; raise it for raw generated cells)")
    ap.add_argument("--angle-tol", type=float, default=1.0)
    ap.add_argument("--decimals-lattice", type=int, default=4)
    ap.add_argument("--decimals-frac", type=int, default=6)
    ap.add_argument("--space-tol", type=float, default=0.02, help="findspingroup tolerance for the re-check")
    args = ap.parse_args()

    files = sorted(Path(args.in_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.in_dir}")
    out = Path(args.out_dir)
    for sub in ("primitive", "conventional"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.mcif"):
            old.unlink()

    rows = []
    for f in files:
        row = {"sample": f.stem, "formula": "", "n_atoms_input": 0, "n_atoms_primitive": 0, "input_is_primitive": "", "n_atoms_conventional": 0, "spacegroup": "",
               "crystal_system": "", "abc_conventional": "", "angles_conventional": "", "conventional_is_altermagnet": "", "same_wave_type": "", "ok": False, "reason": ""}
        try:
            s = parse_mcif(f)
            spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
            row["formula"] = s.composition.reduced_formula
            shutil.copyfile(f, out / "primitive" / f.name)  # always keep the generated cell
            res = to_conventional(s, spins, symprec=args.symprec, angle_tol=args.angle_tol,
                                  decimals_lattice=args.decimals_lattice if args.decimals_lattice >= 0 else None, decimals_frac=args.decimals_frac)
            row.update({"n_atoms_input": res.n_input or len(s), "n_atoms_primitive": res.n_primitive, "spacegroup": f"{res.spacegroup_number} {res.spacegroup_symbol}".strip(),
                        "crystal_system": res.crystal_system})
            row["input_is_primitive"] = bool(res.n_primitive and res.n_primitive == len(s))
            if not res.ok:
                row["reason"] = res.reason
            else:
                path = out / "conventional" / f.name
                write_mcif(res.structure, res.spins.tolist(), path)
                row.update({"n_atoms_conventional": res.n_conventional, "abc_conventional": [round(x, 4) for x in res.structure.lattice.abc],
                            "angles_conventional": [round(x, 4) for x in res.structure.lattice.angles]})
                a_in = analyze_spin_group(f, space_tol=args.space_tol)
                a_cv = analyze_spin_group(path, space_tol=args.space_tol)
                row["conventional_is_altermagnet"] = a_cv["is_altermagnet"]
                row["same_wave_type"] = a_cv["wave_type"] == a_in["wave_type"]
                row["ok"] = bool(a_cv["is_altermagnet"])
                row["reason"] = "ok" if row["ok"] else "the conventional cell is no longer classified as an altermagnet (check tolerances)"
        except Exception as exc:  # noqa: BLE001
            row["reason"] = f"error: {str(exc)[:150]}"
        rows.append(row)
        print(f"{row['sample']:<14s} {row['formula']:<12s} {row['n_atoms_input']:>3} atoms -> primitive {row['n_atoms_primitive']:>3} -> conventional {row['n_atoms_conventional']:>3} "
              f"| {row['spacegroup']:<14s} | {row['reason'][:70]}", flush=True)

    with open(out / "conversion.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nconverted {sum(r['ok'] for r in rows)}/{len(rows)}; primitive copies: {out/'primitive'}  conventional cells: {out/'conventional'}  table: {out/'conversion.csv'}")


if __name__ == "__main__":
    main()
