#!/usr/bin/env python
"""Step 5 - audit the MatterGen cache for biases that would steer training / generation the wrong way.

    python data_pipeline/05_audit_dataset.py                       # fast checks, reads the cache only
    python data_pipeline/05_audit_dataset.py --ssg                 # + spin-space-group / wave-type distribution (slow: findspingroup per structure)

Reports (and flags with WARNING lines when a threshold is exceeded):
  * size, and how many structures sit exactly at the atom-count limit (a pile-up means the limit truncated the data)
  * prototype families = (anonymised formula, space group): concentration, effective number of families
  * element presence, which elements carry spin, number of magnetic sites per structure, number of magnetic species
  * split leakage: validation / test structures whose family also occurs in training
  * density and lattice shape (informational), and how exact the lattices are (angle / length / position change needed to snap each
    structure to its exact space-group metric; flags noisy training lattices)
  * with --ssg: wave-type (d / g / i) and spin-space-group distribution, and whether all entries are verified altermagnets
Writes <cache>/audit.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from pymatgen.core import Element

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import analyze_spin_group, load_cache_rows, load_yaml, write_mcif  # noqa: E402
from symmetry_snap import snap_structure  # noqa: E402

WARN: list[str] = []


def warn(msg: str) -> None:
    WARN.append(msg)
    print(f"  WARNING: {msg}")


def family(r: dict) -> tuple[str, int]:
    return (r["s"].composition.anonymized_formula, r["sg"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    ap.add_argument("--cache-dir", default=None, help="default: paths.cache_dir of the data config")
    ap.add_argument("--max-atoms", type=int, default=None, help="atom-count limit used when building the data (default: dedup.max_atoms)")
    ap.add_argument("--ssg", action="store_true", help="also classify every structure with findspingroup (slow)")
    args = ap.parse_args()

    cfg = load_yaml(args.config) if Path(args.config).exists() else {}
    cache = Path(args.cache_dir or cfg.get("paths", {}).get("cache_dir", "datasets/cache/altermagnets"))
    limit = args.max_atoms or cfg.get("dedup", {}).get("max_atoms")
    rows = load_cache_rows(cache)
    N = len(rows)
    out: dict = {"n_structures": N}

    print(f"== SIZE: {N} structures ({', '.join(f'{sp} {sum(r['split'] == sp for r in rows)}' for sp in ('train', 'val', 'test'))})")
    if N < 500:
        warn(f"only {N} structures: a 44M-parameter model will overfit quickly; expect substitutions of training prototypes rather than new ones")
    src = collections.Counter(r["id"].split("_")[0] for r in rows)
    print("   source mix (from ids):", dict(src))

    n = np.array([len(r["s"]) for r in rows])
    print(f"\n== CELL SIZE: atoms per structure min/median/max = {n.min()}/{int(np.median(n))}/{n.max()}")
    at_max = int((n == n.max()).sum())
    print("   histogram:", dict(sorted(collections.Counter(n.tolist()).items())))
    if limit and n.max() == limit and at_max / N > 0.3:
        warn(f"{100*at_max/N:.0f}% of structures sit exactly at the atom limit ({limit}): the limit truncated the data, and generation (which draws "
             f"cell sizes from this histogram) will be dominated by {limit}-atom cells. Raise dedup.max_atoms and rebuild.")
    out["atoms_at_limit_fraction"] = at_max / N

    fam = collections.Counter(family(r) for r in rows)
    sg = collections.Counter(r["sg"] for r in rows)
    print(f"\n== PROTOTYPE FAMILIES (anonymised formula, space group): {len(fam)} distinct for {N} structures")
    for (f, g), c in fam.most_common(6):
        print(f"   {f:<10s} SG {g:>3d}: {c:>3d} ({100*c/N:.0f}%)")
    p = np.array(list(fam.values())) / N
    eff = 1.0 / float((p**2).sum())
    print(f"   effective number of families (inverse Simpson): {eff:.1f}")
    top1 = fam.most_common(1)[0][1] / N
    top2 = sum(c for _, c in fam.most_common(2)) / N
    if top1 > 0.25:
        warn(f"the largest family is {100*top1:.0f}% of the data: the model will mostly learn that prototype (see family-balanced sampling)")
    elif top2 > 0.40:
        warn(f"the two largest families are {100*top2:.0f}% of the data")
    if eff < 15:
        warn(f"effective number of families is only {eff:.1f}")
    print("   space groups top 6:", sg.most_common(6))
    out.update({"n_families": len(fam), "effective_families": eff, "top_family_share": top1})

    cnt, magc = collections.Counter(), collections.Counter()
    nmag, nspecies = [], []
    for r in rows:
        Z = np.array(r["s"].atomic_numbers)
        s = r["spin"]
        for z in set(Z.tolist()):
            cnt[Element.from_Z(z).symbol] += 1
        mz = sorted(set(Z[s != 0].tolist()))
        for z in mz:
            magc[Element.from_Z(z).symbol] += 1
        nmag.append(int((s != 0).sum()))
        nspecies.append(len(mz))
    print(f"\n== CHEMISTRY: {len(cnt)} distinct elements; most frequent:", cnt.most_common(10))
    print("   elements carrying spin:", magc.most_common(12))
    topmag = sum(c for _, c in magc.most_common(5)) / sum(magc.values())
    if topmag > 0.70:
        warn(f"five elements carry {100*topmag:.0f}% of all spins: generated magnets will be biased toward them")
    lan = set(range(57, 72))
    n_lan = sum(any(z in lan for z in r["s"].atomic_numbers) for r in rows)
    n_lan_mag = sum(any(z in lan for z in np.array(r["s"].atomic_numbers)[r["spin"] != 0]) for r in rows)
    print(f"   structures containing a lanthanide: {n_lan}; with a spin-carrying lanthanide: {n_lan_mag}")

    print(f"\n== SPIN PATTERNS: magnetic sites per structure {dict(sorted(collections.Counter(nmag).items()))}; magnetic species per structure {dict(sorted(collections.Counter(nspecies).items()))}")
    small = np.mean(np.array(nmag) <= 4)
    if small > 0.9:
        warn(f"{100*small:.0f}% of structures have at most 4 magnetic sites (one or two up/down pairs): the model will rarely produce larger magnetic motifs")
    single = np.mean(np.array(nspecies) == 1)
    if single > 0.95:
        warn(f"{100*single:.0f}% of structures have a single magnetic species: two-magnetic-sublattice (e.g. double-perovskite) cases are barely represented")
    print(f"   mean fraction of atoms that are magnetic: {np.mean([(r['spin'] != 0).mean() for r in rows]):.2f}")
    imb = [abs(int((r['spin'] == 1).sum()) - int((r['spin'] == 2).sum())) for r in rows]
    print(f"   structures with unequal up/down counts: {sum(i != 0 for i in imb)}")

    ftr = collections.Counter(family(r) for r in rows if r["split"] == "train")
    print("\n== SPLIT LEAKAGE (validation / test structures whose family also occurs in training)")
    for sp in ("val", "test"):
        sub = [r for r in rows if r["split"] == sp]
        leak = sum(ftr[family(r)] > 0 for r in sub)
        print(f"   {sp}: {leak}/{len(sub)} ({100*leak/max(len(sub),1):.0f}%)")
        if sub and leak / len(sub) > 0.5:
            warn(f"{sp} shares families with train for {100*leak/len(sub):.0f}% of its structures: its loss cannot reveal over-fitting to prototypes "
                 f"(use split.group_by: family and rebuild)")
        out[f"{sp}_family_leakage"] = leak / max(len(sub), 1)

    vol = np.array([r["s"].volume / len(r["s"]) for r in rows])
    print(f"\n== GEOMETRY: volume/atom {vol.mean():.1f} A^3 (atoms/A^3 {np.mean(1/vol):.4f}; the pretrained lattice prior uses 0.0577 and must stay unchanged), "
          f"max/min lattice-length ratio median {np.median([max(r['s'].lattice.abc)/min(r['s'].lattice.abc) for r in rows]):.2f}")

    print("\n== LATTICE EXACTNESS (does the training data contain generation-like noise?)")
    mv, ac, lc, tri, fail = [], [], [], 0, 0
    systems = collections.Counter()
    for r in rows:
        res = snap_structure(r["s"], r["spin"])
        if res.ok:
            mv.append(res.max_disp); ac.append(res.max_angle_change); lc.append(100 * res.max_length_change); systems[res.crystal_system] += 1
        elif "triclinic" in res.reason:
            tri += 1
        else:
            fail += 1
    if mv:
        mv, ac, lc = np.array(mv), np.array(ac), np.array(lc)
        print(f"   snapping to the exact space-group metric needs: angle change median {np.median(ac):.3f} / 95th pct {np.percentile(ac, 95):.3f} / max {ac.max():.3f} deg; "
              f"length change median {np.median(lc):.3f}% / max {lc.max():.3f}%; atom move median {np.median(mv):.3f} / max {mv.max():.3f} A")
        print(f"   parent crystal systems: {dict(systems.most_common())}; triclinic parents: {tri}; could not be snapped: {fail}")
        frac_noisy = float(np.mean(ac > 0.5))
        out["frac_angle_change_gt_0.5deg"] = frac_noisy
        if frac_noisy > 0.10:
            warn(f"{100*frac_noisy:.0f}% of the training structures need an angle change above 0.5 deg to reach their exact symmetry: the data carry lattice noise "
                 f"that the model will reproduce (consider snapping the training structures)")
    if tri:
        warn(f"{tri} training structures have a triclinic parent, which cannot host an altermagnet: check their labels")

    if args.ssg:
        print("\n== SPIN SPACE GROUPS (findspingroup, idealised moments)")
        res = []
        for r in rows:
            with tempfile.TemporaryDirectory() as d:
                pth = os.path.join(d, "x.mcif")
                write_mcif(r["s"], r["spin"].tolist(), pth)
                try:
                    res.append(analyze_spin_group(pth))
                except Exception as exc:  # noqa: BLE001
                    res.append({"err": str(exc)[:60], "is_altermagnet": False, "wave_type": "error", "spin_space_group": "error"})
        n_am = sum(v["is_altermagnet"] for v in res)
        print(f"   verified altermagnets: {n_am}/{N}")
        if n_am < N:
            warn(f"{N-n_am} structures are not classified as altermagnets by findspingroup (label noise): check data/interim/rejected.csv settings")
        wave = collections.Counter(v["wave_type"] for v in res)
        print("   wave types:", dict(wave))
        for w in ("d-wave", "g-wave", "i-wave"):
            if wave.get(w, 0) / N < 0.05:
                warn(f"{w} is only {100*wave.get(w,0)/N:.1f}% of the data: generation will essentially never produce it")
        ssg = collections.Counter(v["spin_space_group"] for v in res)
        print(f"   {len(ssg)} distinct spin-space-group labels; top:", ssg.most_common(5))
        for sp in ("val", "test"):
            print(f"   wave types in {sp}:", dict(collections.Counter(v["wave_type"] for r, v in zip(rows, res) if r["split"] == sp)))
        out["wave_types"] = dict(wave)

    out["warnings"] = WARN
    (cache / "audit.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n{len(WARN)} warning(s). wrote {cache/'audit.json'}")


if __name__ == "__main__":
    main()
