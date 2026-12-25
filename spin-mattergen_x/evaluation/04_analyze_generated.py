#!/usr/bin/env python
"""Quality / bias analysis of generated structures beyond "is it an altermagnet".

Passing evaluation/02 only says that the *symmetry* of the generated spin pattern is altermagnetic. This script asks
what the model actually learned and whether the output is diverse or just a re-labelling of the training set:

  novelty        formula not present in the training data; structure identical to a training structure (memorisation)
  prototype      same anonymised structure (StructureMatcher, any elements) already in the training data?
  uniqueness     distinct structures among the generated ones
  chemistry      charge-balanceable composition (pymatgen oxidation-state guess)
  distributions  space groups, elements, spin carriers, cell sizes, magnetic sites: generated vs training shares
  geometry       volume per atom vs the training range

    python evaluation/04_analyze_generated.py --mcif-dir results/run_001/verified/passed --cache-dir datasets/cache/altermagnets
Writes <mcif-dir>/../analysis.csv (one row per structure).
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import discretize_spins, load_cache_rows, magmom_vectors, neel_axis_projection, parse_mcif  # noqa: E402

WARN: list[str] = []


def warn(msg: str) -> None:
    WARN.append(msg)
    print(f"  WARNING: {msg}")


def shares(counter: collections.Counter, total: int, top: int = 6) -> str:
    return ", ".join(f"{k} {100*v/total:.0f}%" for k, v in counter.most_common(top))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mcif-dir", required=True, help="generated structures to analyse, e.g. results/<run>/verified/passed")
    ap.add_argument("--cache-dir", default="datasets/cache/altermagnets")
    ap.add_argument("--out", default=None, help="CSV path (default: <mcif-dir>/../analysis.csv)")
    args = ap.parse_args()

    train = load_cache_rows(args.cache_dir)
    files = sorted(Path(args.mcif_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.mcif_dir}")
    print(f"analysing {len(files)} generated structures against {len(train)} dataset structures")

    train_formulas = {r["s"].composition.reduced_formula for r in train}
    by_anon = collections.defaultdict(list)
    for r in train:
        by_anon[(r["s"].composition.anonymized_formula, len(r["s"]))].append(r)
    matcher = StructureMatcher(ltol=0.3, stol=0.4, angle_tol=8, primitive_cell=False, scale=True)

    gen = []
    for f in files:
        s = parse_mcif(f)
        spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
        try:
            sg = SpacegroupAnalyzer(s, symprec=0.05, angle_tolerance=5).get_space_group_number()
        except Exception:  # noqa: BLE001
            sg = -1
        gen.append({"name": f.stem, "s": s, "spin": spins, "sg": sg})

    for g in gen:
        s = g["s"]
        g["formula"] = s.composition.reduced_formula
        g["novel_formula"] = g["formula"] not in train_formulas
        cands = by_anon.get((s.composition.anonymized_formula, len(s)), [])
        g["prototype_seen"] = any(matcher.fit_anonymous(s, r["s"]) for r in cands)
        g["copy_of_training"] = any(r["s"].composition.reduced_formula == g["formula"] and matcher.fit(s, r["s"]) for r in cands)
        try:
            g["charge_balanced"] = bool(s.composition.oxi_state_guesses(max_sites=-1))
        except Exception:  # noqa: BLE001
            g["charge_balanced"] = False
        dm = s.distance_matrix + np.eye(len(s)) * 99
        g["min_dist"] = float(dm.min())
        g["vol_per_atom"] = s.volume / len(s)
        mz = sorted(set(np.array(s.atomic_numbers)[g["spin"] != 0].tolist()))
        g["magnetic_species"] = [Element.from_Z(z).symbol for z in mz]
        g["n_mag_sites"] = int((g["spin"] != 0).sum())

    # uniqueness (structure identity) among generated, grouped by composition to keep it fast
    groups = collections.defaultdict(list)
    for i, g in enumerate(gen):
        groups[(g["formula"], len(g["s"]))].append(i)
    unique = 0
    for idx in groups.values():
        unique += len(matcher.group_structures([gen[i]["s"] for i in idx]))
    n = len(gen)

    print("\n== NOVELTY")
    nov = np.mean([g["novel_formula"] for g in gen])
    cop = np.mean([g["copy_of_training"] for g in gen])
    pro = np.mean([not g["prototype_seen"] for g in gen])
    print(f"   formula not in the dataset      : {100*nov:.0f}%")
    print(f"   structurally identical to a dataset structure (copies): {100*cop:.0f}%")
    print(f"   prototype NOT in the dataset    : {100*pro:.0f}%   (anonymous structure match)")
    print(f"   unique among generated          : {unique}/{n} ({100*unique/n:.0f}%)")
    if cop > 0.2:
        warn(f"{100*cop:.0f}% of the output are copies of training structures: the model is memorising (fewer epochs, lower lr_backbone, more data)")
    if nov < 0.3:
        warn(f"only {100*nov:.0f}% of the formulas are new")
    if unique / n < 0.7:
        warn(f"only {100*unique/n:.0f}% of the generated structures are distinct: the sampler collapses onto a few structures")
    if pro < 0.1:
        print("   note: nearly all output belongs to prototypes already in the dataset: expected for a few hundred training structures "
              "(generation = new chemistry on known prototypes). New prototypes need more diverse data.")

    print("\n== CHEMISTRY & GEOMETRY")
    cb = np.mean([g["charge_balanced"] for g in gen])
    print(f"   charge-balanceable compositions: {100*cb:.0f}%  (dataset: {100*np.mean([bool(r['s'].composition.oxi_state_guesses(max_sites=-1)) for r in train]):.0f}%)")
    if cb < 0.6:
        warn(f"only {100*cb:.0f}% of the generated compositions can be charge balanced")
    tv = np.array([r["s"].volume / len(r["s"]) for r in train])
    gv = np.array([g["vol_per_atom"] for g in gen])
    out_of = np.mean((gv < np.percentile(tv, 1)) | (gv > np.percentile(tv, 99)))
    print(f"   volume/atom generated {gv.mean():.1f} A^3 (dataset {tv.mean():.1f} +- {tv.std():.1f}); outside the dataset 1-99 percentile: {100*out_of:.0f}%")
    print(f"   min interatomic distance: median {np.median([g['min_dist'] for g in gen]):.2f} A, below 1.5 A: {100*np.mean([g['min_dist']<1.5 for g in gen]):.0f}%")

    print("\n== DISTRIBUTIONS (generated vs dataset)")
    ng, nt = len(gen), len(train)
    sg_g, sg_t = collections.Counter(g["sg"] for g in gen), collections.Counter(r["sg"] for r in train)
    print("   space group generated:", shares(sg_g, ng)); print("   space group dataset  :", shares(sg_t, nt))
    top_sg = sg_g.most_common(1)[0]
    if top_sg[1] / ng > 0.5:
        warn(f"{100*top_sg[1]/ng:.0f}% of the generated structures have space group {top_sg[0]}")
    mg = collections.Counter(e for g in gen for e in g["magnetic_species"]); mt = collections.Counter(Element.from_Z(z).symbol for r in train for z in set(np.array(r["s"].atomic_numbers)[r["spin"] != 0].tolist()))
    print("   spin carriers generated:", shares(mg, max(sum(mg.values()), 1))); print("   spin carriers dataset  :", shares(mt, max(sum(mt.values()), 1)))
    ns_g = collections.Counter(len(g["magnetic_species"]) for g in gen)
    print("   magnetic species per structure (generated):", dict(sorted(ns_g.items())), "| magnetic sites:", dict(sorted(collections.Counter(g['n_mag_sites'] for g in gen).items())))
    print("   cell sizes generated:", dict(sorted(collections.Counter(len(g['s']) for g in gen).items())))
    lan = set(range(57, 72))
    lm = sum(any(z in lan for z in np.array(g["s"].atomic_numbers)[g["spin"] != 0]) for g in gen)
    if lm:
        warn(f"{lm} structures have a spin-carrying lanthanide, which never occurs in the training data")

    out = Path(args.out) if args.out else Path(args.mcif_dir).parent / "analysis.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "formula", "n_atoms", "space_group", "novel_formula", "prototype_seen", "copy_of_training", "charge_balanced", "min_dist", "vol_per_atom", "magnetic_species", "n_mag_sites"])
        for g in gen:
            w.writerow([g["name"], g["formula"], len(g["s"]), g["sg"], g["novel_formula"], g["prototype_seen"], g["copy_of_training"], g["charge_balanced"],
                        f"{g['min_dist']:.2f}", f"{g['vol_per_atom']:.1f}", "+".join(g["magnetic_species"]), g["n_mag_sites"]])
    print(f"\n{len(WARN)} warning(s). wrote {out}")


if __name__ == "__main__":
    main()
