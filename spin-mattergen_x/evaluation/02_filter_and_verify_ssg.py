#!/usr/bin/env python
"""Filter generated .mcif files, snap them to exact symmetry and verify the spin space group.

Per structure:
  stage 0  geometry sanity      : minimum interatomic distance >= --min-dist (default 1.0 A)
  stage 1  sublattice balance   : for every element Z, count(Z, up) == count(Z, down); >= 1 magnetic and >= 1 non-magnetic site
  stage 2  symmetry snapping    : spglib finds the space group within --snap-symprec (Angstrom, a maximum; 0.02/0.05/... are tried) and
                                  --snap-angle-tol (degrees), then lattice metric and atomic positions are symmetrised IN PLACE (atom order and
                                  spin labels untouched): (89.4, 90.7, 120.8) -> (90, 90, 120), a = b exactly, atoms on exact Wyckoff positions.
                                  Triclinic parents (P1 / P-1) cannot host an altermagnet and are rejected here. Structures that would have to move
                                  more than --max-snap-disp Angstrom are rejected as "not close to any symmetric structure".
  stage 3  spin space group     : findspingroup classifies the SNAPPED structure (--no-snap: the original) as an altermagnet and returns the wave class
Writes <out-dir>/candidates.csv (one row per structure, one flag per stage), <out-dir>/snapped/*.mcif (every structure that survived snapping)
and <out-dir>/passed/*.mcif (all stages passed; these are the snapped structures). Duplicates inside the passed set are flagged via
`is_first_of_key` (key = formula, space group number, spin space group, n_atoms).
Lattice lengths/angles of the snapped structures are rounded to --decimals-lattice (4) decimals after unifying equal values (a = b stays exactly a = b),
fractional coordinates that are k/2, k/3, ... stay exact rationals, the others are rounded to --decimals-frac (6); --no-round disables this.
--also-unsnapped additionally classifies the original structure, to show how many passes depend on the snapping.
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
    write_mcif,
)
from symmetry_snap import snap_structure  # noqa: E402


def min_distance(s) -> float:
    if len(s) < 2:
        return 99.0
    dm = s.distance_matrix + np.eye(len(s)) * 1e3
    return round(float(dm.min()), 3)


def check_one(job: dict) -> dict:
    path = Path(job["path"])
    row = {"sample": path.stem, "formula": "", "n_atoms": 0, "min_dist": np.nan, "geometry_ok": False, "balanced": False, "balance_note": "",
           "snapped": False, "snap_symprec": "", "parent_spacegroup": "", "parent_crystal_system": "", "snap_max_move_A": "", "snap_length_change_pct": "",
           "snap_angle_change_deg": "", "abc_before": "", "angles_before": "", "abc_after": "", "angles_after": "", "triclinic_rejected": False,
           "snap_fail_reason": "", "canonical_rounding": False, "is_altermagnet_unsnapped": "", "is_altermagnet": False, "wave_type": "", "space_group_number": "",
           "spin_space_group": "", "magnetic_phase": "", "error": ""}
    try:
        s = parse_mcif(path)
        row["formula"], row["n_atoms"] = s.composition.reduced_formula, len(s)
        spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
        row["min_dist"] = min_distance(s)
        row["geometry_ok"] = bool(row["min_dist"] >= job["min_dist"])
        ok, note = compensation_ok(s.atomic_numbers, spins)
        row["balanced"], row["balance_note"] = ok, note
        if not (row["geometry_ok"] and ok):
            return row
        verify_path = path
        if not job["no_snap"]:
            res = snap_structure(s, spins, symprec=job["snap_symprec"], angle_tol=job["snap_angle_tol"], group=job["snap_group"], max_disp=job["max_snap_disp"],
                                 decimals_lattice=job["decimals_lattice"], decimals_frac=job["decimals_frac"])
            row["parent_spacegroup"], row["parent_crystal_system"] = res.spacegroup_number, res.crystal_system
            row["abc_before"], row["angles_before"] = res.before.get("abc", ""), res.before.get("angles", "")
            if not res.ok:
                row["triclinic_rejected"] = "triclinic" in res.reason
                row["snap_fail_reason"] = res.reason
                return row
            row.update({"snapped": True, "snap_symprec": res.symprec_used, "snap_max_move_A": round(res.max_disp, 4),
                        "snap_length_change_pct": round(100 * res.max_length_change, 4), "snap_angle_change_deg": round(res.max_angle_change, 4),
                        "abc_after": res.after["abc"], "angles_after": res.after["angles"], "canonical_rounding": res.canonical})
            row["min_dist"] = min_distance(res.structure)
            row["geometry_ok"] = bool(row["min_dist"] >= job["min_dist"])
            if not row["geometry_ok"]:
                return row
            verify_path = Path(job["snapped_dir"]) / f"{path.stem}.mcif"
            write_mcif(res.structure, spins.tolist(), verify_path)
            if job["also_unsnapped"]:
                row["is_altermagnet_unsnapped"] = analyze_spin_group(path, space_tol=job["space_tol"])["is_altermagnet"]
        ssg = analyze_spin_group(verify_path, space_tol=job["space_tol"])
        row.update({"is_altermagnet": ssg["is_altermagnet"], "wave_type": ssg["wave_type"], "space_group_number": ssg["space_group_number"],
                    "spin_space_group": ssg["spin_space_group"], "magnetic_phase": ssg["magnetic_phase"]})
    except Exception as exc:  # noqa: BLE001
        row["error"] = str(exc)[:200]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mcif-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-dist", type=float, default=1.0, help="minimum interatomic distance in A (0 disables)")
    ap.add_argument("--space-tol", type=float, default=0.02, help="findspingroup tolerance (applied to the snapped, hence exact, structure)")
    ap.add_argument("--no-snap", action="store_true", help="skip symmetry snapping (classify the raw generated structures)")
    ap.add_argument("--snap-symprec", type=float, default=0.1, help="maximum position tolerance in A for finding the space group (0.05-0.1 recommended)")
    ap.add_argument("--snap-angle-tol", type=float, default=5.0, help="angle tolerance in degrees")
    ap.add_argument("--snap-group", default="parent", choices=["parent", "labelled"], help="parent: spin-ignored crystal symmetry; labelled: every (element, spin) is its own species")
    ap.add_argument("--max-snap-disp", type=float, default=0.25, help="reject if snapping would move an atom by more than this (A)")
    ap.add_argument("--decimals-lattice", type=int, default=4, help="round lattice lengths / angles of the snapped structure to this many decimals (equal values stay equal)")
    ap.add_argument("--decimals-frac", type=int, default=6, help="round non-rational fractional coordinates to this many decimals (k/2, k/3, k/4, k/6, k/8, k/12, k/24 are kept exact)")
    ap.add_argument("--no-round", action="store_true", help="keep the full-precision symmetrised numbers (no rounding)")
    ap.add_argument("--also-unsnapped", action="store_true", help="also classify the unsnapped structure (doubles the findspingroup time)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    files = sorted(Path(args.mcif_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.mcif_dir}")
    out = Path(args.out_dir)
    for sub in ("passed", "snapped"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.mcif"):
            old.unlink()
    jobs = [{"path": str(f), "min_dist": args.min_dist, "space_tol": args.space_tol, "no_snap": args.no_snap, "snap_symprec": args.snap_symprec,
             "snap_angle_tol": args.snap_angle_tol, "snap_group": args.snap_group, "max_snap_disp": args.max_snap_disp,
             "also_unsnapped": args.also_unsnapped, "decimals_lattice": None if args.no_round else args.decimals_lattice, "decimals_frac": None if args.no_round else args.decimals_frac, "snapped_dir": str(out / "snapped")} for f in files]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(check_one, jobs))
    else:
        rows = [check_one(j) for j in jobs]

    seen = set()
    for r in rows:
        r["passed"] = bool(r["geometry_ok"] and r["balanced"] and (r["snapped"] or args.no_snap) and r["is_altermagnet"])
        key = (r["formula"], r["space_group_number"], r["spin_space_group"], r["n_atoms"])
        r["is_first_of_key"] = bool(r["passed"] and key not in seen)
        if r["passed"]:
            seen.add(key)
    with open(out / "candidates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["passed"]:
            src = out / "snapped" / f"{r['sample']}.mcif" if not args.no_snap else Path(args.mcif_dir) / f"{r['sample']}.mcif"
            shutil.copyfile(src, out / "passed" / f"{r['sample']}.mcif")

    n = len(rows)
    n_geo = sum(r["geometry_ok"] or r["snapped"] for r in rows)
    n_bal = sum((r["geometry_ok"] or r["snapped"]) and r["balanced"] for r in rows)
    print(f"generated                      : {n}")
    print(f"+ geometry (min dist >= {args.min_dist} A): {n_geo}")
    print(f"+ sublattice-balanced          : {n_bal}")
    if not args.no_snap:
        n_snap = sum(r["snapped"] for r in rows)
        n_tri = sum(r["triclinic_rejected"] for r in rows)
        n_far = sum(bool(r["snap_fail_reason"]) and not r["triclinic_rejected"] for r in rows)
        print(f"+ snapped to exact symmetry    : {n_snap}   (rejected: {n_tri} triclinic parent, {n_far} not close to a symmetric structure / other)")
        sn = [r for r in rows if r["snapped"]]
        if sn:
            systems = {}
            for r in sn:
                systems[r["parent_crystal_system"]] = systems.get(r["parent_crystal_system"], 0) + 1
            print(f"    crystal systems after snapping: {dict(sorted(systems.items(), key=lambda kv: -kv[1]))}")
            print(f"    median / max atom move: {np.median([r['snap_max_move_A'] for r in sn]):.3f} / {max(r['snap_max_move_A'] for r in sn):.3f} A, "
                  f"median / max angle change: {np.median([r['snap_angle_change_deg'] for r in sn]):.3f} / {max(r['snap_angle_change_deg'] for r in sn):.3f} deg")
    n_am = sum(r["passed"] for r in rows)
    n_uni = sum(r["is_first_of_key"] for r in rows)
    print(f"+ spin-space-group altermagnet : {n_am}   ({100*n_am/n:.1f}% of generated)")
    print(f"  of which unique by SSG key   : {n_uni}")
    if args.also_unsnapped and not args.no_snap:
        n_un = sum(r["is_altermagnet_unsnapped"] is True for r in rows)
        print(f"  (without snapping, {n_un} of the snapped candidates would have been classified as altermagnets)")
    print(f"details: {out/'candidates.csv'}   passed (snapped) structures: {out/'passed'}")


if __name__ == "__main__":
    main()
