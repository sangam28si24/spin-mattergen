#!/usr/bin/env python
"""Step 3 - SSG-aware deduplication, spin-preserving Niggli reduction, train/val/test split.

* Deduplicate across all sources by (formula_reduced, space_group_number, spin_space_group,
  n_atoms): magnetic polymorphs of one formula with different spin space groups are kept.
  When duplicates collide, the source listed first in dedup.source_priority survives.
* Filter n_atoms <= dedup.max_atoms.
* Niggli-reduce the lattice. Only the lattice *basis* is changed (same atoms, same cell volume,
  no primitive-cell search), so species Z_i and spin labels s_i travel with their sites and
  the magnetic order cannot be altered. (A primitive-cell reduction would merge sites and is
  deliberately NOT used.) The script asserts that species and spins are unchanged.
* Split by whole formulas (group split) so that polymorphs of one formula never leak between
  train / val / test.
Output: data/processed/altermagnets_master.parquet (with a 'split' column) + split_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import as_matrix, compensation_ok, load_yaml  # noqa: E402


def niggli_reduce_row(row: pd.Series) -> pd.Series:
    s = Structure(Lattice(as_matrix(row["lattice_matrix"])), [int(z) for z in row["atomic_numbers"]],
                  as_matrix(row["frac_coords"]), site_properties={"spin": [int(x) for x in row["spin_types"]]})
    r = s.get_reduced_structure(reduction_algo="niggli")
    assert len(r) == len(s)
    assert list(r.atomic_numbers) == list(s.atomic_numbers), "Niggli reduction changed species order"
    assert list(r.site_properties["spin"]) == list(s.site_properties["spin"]), "Niggli reduction changed spins"
    assert abs(r.volume - s.volume) < 1e-6 * s.volume, "Niggli reduction changed the cell volume"
    row = row.copy()
    row["lattice_matrix"] = r.lattice.matrix.tolist()
    row["frac_coords"] = (r.frac_coords % 1.0).tolist()
    return row


def prototype_family(row: pd.Series) -> str:
    """Anonymised formula + space group of the structure *ignoring spin* (e.g. 'ABC3_62' = Pnma perovskites)."""
    s = Structure(Lattice(as_matrix(row["lattice_matrix"])), [int(z) for z in row["atomic_numbers"]], as_matrix(row["frac_coords"]))
    try:
        sg = SpacegroupAnalyzer(s, symprec=0.05, angle_tolerance=5).get_space_group_number()
    except Exception:  # noqa: BLE001
        sg = -1
    return f"{s.composition.anonymized_formula}_{sg}"


def size_aware_group_split(df: pd.DataFrame, col: str, f_val: float, f_test: float, seed: int) -> pd.Series:
    """Assign whole groups to val / test / train. A group is only put into val/test if it is small enough
    (cumulative size <= 1.5x the target), so a giant family can never end up making up a whole split."""
    rng = np.random.default_rng(seed)
    sizes = df[col].value_counts().to_dict()
    groups = sorted(sizes)
    rng.shuffle(groups)
    n = len(df)
    assign: dict = {}
    for name, target in (("val", f_val * n), ("test", f_test * n)):
        cur = 0
        for g in groups:
            if g in assign:
                continue
            if cur >= target:
                break
            if cur + sizes[g] <= 1.5 * target:
                assign[g] = name
                cur += sizes[g]
        if cur == 0:  # every remaining group was too large: take the smallest one so the split is never empty
            g = min((g for g in groups if g not in assign), key=lambda g: sizes[g])
            assign[g] = name
    return df[col].map(lambda g: assign.get(g, "train"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    interim, out_dir = Path(cfg["paths"]["interim_dir"]), Path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(interim / "standardized.parquet")
    n0 = len(df)
    print(f"loaded {n0} standardized entries")

    # --- atom-count filter -------------------------------------------------------------
    max_atoms = int(cfg["dedup"]["max_atoms"])
    df = df[df["n_atoms"] <= max_atoms].copy()
    print(f"n_atoms <= {max_atoms}: {len(df)} kept ({n0 - len(df)} dropped)")

    # --- SSG-aware deduplication -------------------------------------------------------
    prio = {src_key: i for i, src_key in enumerate(cfg["dedup"]["source_priority"])}

    def source_rank(source: str) -> int:
        for key, rank in prio.items():  # source names look like 'S2_amdb' or 'S2_gen...' -> match prefix 'S2'
            if source.startswith(key):
                return rank
        return len(prio)

    df["_rank"] = df["source"].map(source_rank)
    df = df.sort_values(["_rank", "am_id"], kind="stable")
    key = ["formula_reduced", "space_group_number", "spin_space_group", "n_atoms"]
    n_before = len(df)
    df = df.drop_duplicates(subset=key, keep="first").drop(columns="_rank")
    print(f"dedup on {key}: {n_before} -> {len(df)}")

    # --- Niggli reduction (spin-preserving) --------------------------------------------
    df = df.apply(niggli_reduce_row, axis=1).reset_index(drop=True)

    # --- report sublattice compensation (information only; findspingroup already verified) ---
    comp = [compensation_ok(r.atomic_numbers, r.spin_types)[0] for r in df.itertuples()]
    print(f"sublattice-compensated (count(Z,up)==count(Z,down) per element, >=1 spacer site): {sum(comp)}/{len(df)}")

    # --- prototype families + grouped split ---------------------------------------------
    df["family"] = df.apply(prototype_family, axis=1)
    df["family_size"] = df.groupby("family")["family"].transform("size")
    sp = cfg["split"]
    group_col = sp["group_by"]
    if df[group_col].nunique() < 3:
        print(f"WARNING: only {df[group_col].nunique()} distinct '{group_col}' groups; falling back to formula_reduced for the split")
        group_col = "formula_reduced"
    if df[group_col].nunique() < 3:
        sys.exit(f"need >= 3 distinct '{group_col}' groups to make train/val/test (found {df[group_col].nunique()})")
    df["split"] = size_aware_group_split(df, group_col, sp["fractions"]["val"], sp["fractions"]["test"], sp["seed"])
    top = df["family"].value_counts().head(5)
    print("largest prototype families:", {k: int(v) for k, v in top.items()}, f"| {df['family'].nunique()} families, split by '{group_col}'")

    df.to_parquet(out_dir / "altermagnets_master.parquet", index=False)
    summary = {
        "n_total": int(len(df)),
        "per_split": {k: int(v) for k, v in df["split"].value_counts().items()},
        "n_families": int(df["family"].nunique()),
        "top_families": {k: int(v) for k, v in df["family"].value_counts().head(8).items()},
        "per_source": {k: int(v) for k, v in df["source"].value_counts().items()},
        "per_wave_type": {k: int(v) for k, v in df["wave_type"].value_counts().items()},
        "n_atoms_hist": {int(k): int(v) for k, v in df["n_atoms"].value_counts().sort_index().items()},
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir/'altermagnets_master.parquet'}")


if __name__ == "__main__":
    main()
