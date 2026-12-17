#!/usr/bin/env python
"""Filter generated .mcif files and verify the spin space group.

Per structure:
  stage 0  geometry sanity      : minimum interatomic distance >= --min-dist (default 1.0 A)
  stage 1  sublattice balance   : for every element Z, count(Z, up) == count(Z, down); at least one
                                  magnetic and one non-magnetic site
  stage 2  spin space group     : findspingroup classifies the structure as an altermagnet
                                  (opposite-spin sublattices connected by a rotation/reflection,
                                  not by translation or inversion) and returns the wave class
Writes <out-dir>/candidates.csv (all rows, one flag per stage), <out-dir>/passed/*.mcif
(all stages passed) and prints the funnel. Duplicates inside the passed set are flagged via
`is_first_of_key` (key = formula, space group number, spin space group, n_atoms).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import (  # noqa: E402
    analyze_spin_group,
    compensation_ok,
    discretize_spins,
    magmom_vectors,
    neel_axis_projection,
    parse_mcif,
)


def check_one(job: dict) -> dict:
    path = Path(job["path"])
    row = {"sample": path.stem, "formula": "", "n_atoms": 0, "min_dist": np.nan, "geometry_ok": False,
           "balanced": False, "balance_note": "", "is_altermagnet": False, "wave_type": "",
           "space_group_number": "", "spin_space_group": "", "magnetic_phase": "", "error": ""}
    try:
        s = parse_mcif(path)
        row["formula"], row["n_atoms"] = s.composition.reduced_formula, len(s)
        spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
        dm = s.distance_matrix + np.eye(len(s)) * 1e3
        row["min_dist"] = round(float(dm.min()), 3) if len(s) > 1 else 99.0
        row["geometry_ok"] = bool(row["min_dist"] >= job["min_dist"])
        ok, note = compensation_ok(s.atomic_numbers, spins)
        row["balanced"], row["balance_note"] = ok, note
        if row["geometry_ok"] and ok:
            ssg = analyze_spin_group(path, space_tol=job["space_tol"])
            row.update({"is_altermagnet": ssg["is_altermagnet"], "wave_type": ssg["wave_type"],
                        "space_group_number": ssg["space_group_number"],
                        "spin_space_group": ssg["spin_space_group"], "magnetic_phase": ssg["magnetic_phase"]})
    except Exception as exc:  # noqa: BLE001
        row["error"] = str(exc)[:200]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mcif-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-dist", type=float, default=1.0, help="minimum interatomic distance in A (0 disables)")
    ap.add_argument("--space-tol", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    files = sorted(Path(args.mcif_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.mcif_dir}")
    jobs = [{"path": str(f), "min_dist": args.min_dist, "space_tol": args.space_tol} for f in files]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(check_one, jobs))
    else:
        rows = [check_one(j) for j in jobs]

    seen = set()
    for r in rows:
        r["passed"] = bool(r["geometry_ok"] and r["balanced"] and r["is_altermagnet"])
        key = (r["formula"], r["space_group_number"], r["spin_space_group"], r["n_atoms"])
        r["is_first_of_key"] = bool(r["passed"] and key not in seen)
        if r["passed"]:
            seen.add(key)

    out = Path(args.out_dir)
    (out / "passed").mkdir(parents=True, exist_ok=True)
    with open(out / "candidates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["passed"]:
            shutil.copyfile(Path(args.mcif_dir) / f"{r['sample']}.mcif", out / "passed" / f"{r['sample']}.mcif")

    n = len(rows)
    n_geo = sum(r["geometry_ok"] for r in rows)
    n_bal = sum(r["geometry_ok"] and r["balanced"] for r in rows)
    n_am = sum(r["passed"] for r in rows)
    n_uni = sum(r["is_first_of_key"] for r in rows)
    print(f"generated                      : {n}")
    print(f"+ geometry (min dist >= {args.min_dist} A): {n_geo}")
    print(f"+ sublattice-balanced          : {n_bal}")
    print(f"+ spin-space-group altermagnet : {n_am}   ({100*n_am/n:.1f}% of generated)")
    print(f"  of which unique by SSG key   : {n_uni}")
    print(f"details: {out/'candidates.csv'}   passed structures: {out/'passed'}")


if __name__ == "__main__":
    main()
