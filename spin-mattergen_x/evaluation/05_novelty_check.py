#!/usr/bin/env python
"""Strain- and jitter-invariant novelty check of generated (ideally relaxed) structures.

A generated crystal is only "new" if no known crystal matches it. Comparing lattice parameters or formulas is not enough:
a noisy MnTe at (89.4, 90.7, 120.8) degrees is still MnTe. pymatgen's StructureMatcher matches two structures modulo lattice
strain, angle perturbation, origin shift and supercell/primitive-cell choice (here ltol 0.2, stol 0.3, angle_tol 5 degrees, both cells
reduced to primitive), so jittered copies are caught.

Compared against
  * the training data (the MatterGen cache, always)
  * --reference-dir : any folder of CIF / mCIF files you downloaded (Materials Project, Alexandria, MAGNDATA, ICSD-derived sets ...)
  * Materials Project (optional): --mp-api-key KEY or env MP_API_KEY  (pip install mp-api); for each generated chemical system all
    MP structures of that system are fetched and matched. Not testable offline: written against the documented mp-api interface.
Only the crystal structure is compared (the parent structure, spins ignored). A match therefore means "known crystal structure",
not "known magnetic order": a known structure with a new spin pattern can still be a new magnetic structure (see matched ids and compare
the spin space groups: --candidates + --master add that comparison for training matches).

    python evaluation/05_novelty_check.py --mcif-dir results/run_001/relaxed/passed --cache-dir datasets/cache/altermagnets \\
        --reference-dir $SPIN_WORK/downloads/mp_subset --out-dir results/run_001/novelty
Writes <out-dir>/novelty.csv and <out-dir>/novel/*.mcif (no match anywhere, and unique among the generated).
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import shutil
import sys
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import load_cache_rows, parse_mcif  # noqa: E402


def read_structure_file(path: Path) -> Structure | None:
    try:
        return parse_mcif(path)  # also reads plain CIFs (no moments needed for a structure comparison)
    except Exception:  # noqa: BLE001
        try:
            return Structure.from_file(str(path))
        except Exception:  # noqa: BLE001
            return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mcif-dir", required=True, help="generated structures, e.g. results/<run>/relaxed/passed")
    ap.add_argument("--cache-dir", default="datasets/cache/altermagnets", help="training data (MatterGen cache)")
    ap.add_argument("--reference-dir", action="append", default=[], help="folder with extra reference CIF/mCIF files (repeatable)")
    ap.add_argument("--mp-api-key", default=os.environ.get("MP_API_KEY"), help="Materials Project API key (or env MP_API_KEY)")
    ap.add_argument("--mp-max-per-system", type=int, default=500)
    ap.add_argument("--ltol", type=float, default=0.2)
    ap.add_argument("--stol", type=float, default=0.3)
    ap.add_argument("--angle-tol", type=float, default=5.0)
    ap.add_argument("--no-primitive", action="store_true", help="do not reduce to primitive cells before matching")
    ap.add_argument("--attempt-supercell", action="store_true", help="also try supercell matches (slower)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidates", help="evaluation/02 candidates.csv (adds the spin space group of generated structures)")
    ap.add_argument("--master", help="data/processed/altermagnets_master.parquet (adds spin space groups of training matches)")
    args = ap.parse_args()

    matcher = StructureMatcher(ltol=args.ltol, stol=args.stol, angle_tol=args.angle_tol, primitive_cell=not args.no_primitive,
                               scale=True, attempt_supercell=args.attempt_supercell)
    files = sorted(Path(args.mcif_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.mcif_dir}")
    gen = []
    for f in files:
        s = read_structure_file(f)
        if s is not None:
            gen.append({"name": f.stem, "path": f, "s": Structure(s.lattice, s.species, s.frac_coords)})  # parent structure (spins dropped)

    # reference pools keyed by reduced formula: [(source label, id, structure)]
    pool: dict[str, list[tuple[str, str, Structure]]] = collections.defaultdict(list)
    n_train = 0
    if Path(args.cache_dir).exists():
        for r in load_cache_rows(args.cache_dir):
            pool[r["s"].composition.reduced_formula].append(("training", r["id"], r["s"]))
            n_train += 1
    n_ref = 0
    for d in args.reference_dir:
        for p in sorted(list(Path(d).rglob("*.cif")) + list(Path(d).rglob("*.mcif"))):
            s = read_structure_file(p)
            if s is not None:
                pool[s.composition.reduced_formula].append(("reference", p.stem, Structure(s.lattice, s.species, s.frac_coords)))
                n_ref += 1
    n_mp = 0
    if args.mp_api_key:
        try:
            from mp_api.client import MPRester
        except ImportError:
            sys.exit("Materials Project comparison needs:  pip install mp-api")
        systems = sorted({"-".join(sorted(e.symbol for e in g["s"].composition.elements)) for g in gen})
        with MPRester(args.mp_api_key) as mpr:
            for chemsys in systems:
                docs = mpr.materials.summary.search(chemsys=chemsys, fields=["material_id", "structure"], num_chunks=1, chunk_size=args.mp_max_per_system)
                for d in docs:
                    pool[d.structure.composition.reduced_formula].append(("materials_project", str(d.material_id), d.structure))
                    n_mp += 1
    print(f"{len(gen)} generated structures | reference pool: {n_train} training, {n_ref} from --reference-dir, {n_mp} from Materials Project")
    if not (n_train or n_ref or n_mp):
        print("WARNING: no reference structures at all: every structure will be reported as novel")

    train_ssg = {}
    if args.master and Path(args.master).exists():
        import pandas as pd

        m = pd.read_parquet(args.master)
        train_ssg = dict(zip(m["am_id"], m["spin_space_group"]))
    gen_ssg = {}
    if args.candidates and Path(args.candidates).exists():
        with open(args.candidates) as fh:
            gen_ssg = {r["sample"]: r["spin_space_group"] for r in csv.DictReader(fh)}

    rows = []
    for g in gen:
        hits = [(src, ident) for src, ident, rs in pool.get(g["s"].composition.reduced_formula, []) if matcher.fit(g["s"], rs)]
        g["hits"] = hits
        by_src = collections.defaultdict(list)
        for src, ident in hits:
            by_src[src].append(ident)
        same_ssg = ""
        if hits and g["name"] in gen_ssg and train_ssg:
            tr = [i for s_, i in hits if s_ == "training" and i in train_ssg]
            if tr:
                same_ssg = any(train_ssg[i] == gen_ssg[g["name"]] for i in tr)
        rows.append({"sample": g["name"], "formula": g["s"].composition.reduced_formula, "n_atoms": len(g["s"]),
                     "matches_training": ";".join(by_src["training"][:5]), "matches_reference": ";".join(by_src["reference"][:5]),
                     "matches_materials_project": ";".join(by_src["materials_project"][:5]), "known_structure": bool(hits),
                     "same_spin_space_group_as_a_training_match": same_ssg})

    # uniqueness among the generated structures (grouped by formula for speed)
    groups = collections.defaultdict(list)
    for i, g in enumerate(gen):
        groups[g["s"].composition.reduced_formula].append(i)
    duplicate_of = {}
    for idx in groups.values():
        reps: list[int] = []
        for i in idx:
            hit = next((j for j in reps if matcher.fit(gen[i]["s"], gen[j]["s"])), None)
            if hit is None:
                reps.append(i)
            else:
                duplicate_of[i] = gen[hit]["name"]
    for i, r in enumerate(rows):
        r["duplicate_of_generated"] = duplicate_of.get(i, "")
        r["novel"] = bool(not r["known_structure"] and i not in duplicate_of)

    out = Path(args.out_dir)
    (out / "novel").mkdir(parents=True, exist_ok=True)
    for old in (out / "novel").glob("*.mcif"):
        old.unlink()
    with open(out / "novelty.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for g, r in zip(gen, rows):
        if r["novel"]:
            shutil.copyfile(g["path"], out / "novel" / g["path"].name)

    n = len(rows)
    n_known = sum(r["known_structure"] for r in rows)
    n_dup = sum(bool(r["duplicate_of_generated"]) for r in rows)
    print(f"\nknown crystal structure (match in training / reference / MP): {n_known}/{n} ({100*n_known/n:.0f}%)")
    for label, key in (("training", "matches_training"), ("reference-dir", "matches_reference"), ("Materials Project", "matches_materials_project")):
        print(f"    matches in {label:<18s}: {sum(bool(r[key]) for r in rows)}")
    print(f"duplicates among the generated structures: {n_dup}")
    print(f"NOVEL (no known match, unique): {sum(r['novel'] for r in rows)}/{n}  -> {out/'novel'}")
    print(f"details: {out/'novelty.csv'}")
    if n_known / n > 0.5:
        print("WARNING: more than half of the output are known crystal structures (training or reference): the model mostly reproduces known crystals.")


if __name__ == "__main__":
    main()
