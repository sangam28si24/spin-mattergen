#!/usr/bin/env python
"""Step 4 - serialise the master manifest into MatterGen's on-disk dataset cache + spin_types.

MatterGen's ``CrystalDataset.from_cache_path`` reads flat numpy files per split
(pos / cell / atomic_numbers / num_atoms / structure_id). Upstream builds them from CIFs via
``get_primitive_structure()`` which (a) would reduce magnetic supercells to the crystallographic
cell and (b) has no place for spin labels. This script therefore writes the files directly
from altermagnets_master.parquet and adds ``spin_types.npy`` (one int per atom, aligned with
``atomic_numbers.npy``). Load them with ``mattergen_patches.SpinCrystalDataset.from_spin_cache``.

Output:  <cache_dir>/{train,val,test}/{pos,cell,atomic_numbers,num_atoms,structure_id,spin_types}.npy
         plus sample_weight.npy (family_size ** -balance.alpha, used by family-balanced sampling)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import as_matrix, load_yaml  # noqa: E402


def build_split(df: pd.DataFrame, out: Path, alpha: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pos = np.concatenate([as_matrix(r) for r in df["frac_coords"]]).astype(np.float64)
    cell = np.stack([as_matrix(r) for r in df["lattice_matrix"]]).astype(np.float64)  # (n, 3, 3)
    Z = np.concatenate([np.asarray(r, dtype=np.int64) for r in df["atomic_numbers"]])
    spins = np.concatenate([np.asarray(r, dtype=np.int64) for r in df["spin_types"]])
    num_atoms = df["n_atoms"].to_numpy(dtype=np.int64)
    ids = np.array(df["am_id"].tolist())  # unicode array (loads without pickle)

    # consistency checks
    assert pos.shape == (num_atoms.sum(), 3) and Z.shape == spins.shape == (num_atoms.sum(),)
    assert cell.shape == (len(df), 3, 3)
    assert set(np.unique(spins).tolist()) <= {0, 1, 2}
    assert Z.min() >= 1 and Z.max() <= 100, "MatterGen supports Z = 1..100 (mask token = 101)"
    assert np.all(pos >= 0) and np.all(pos < 1.0 + 1e-9)

    if "family_size" in df.columns:  # training-sample weights for family-balanced sampling (mean 1 within the split)
        w = df["family_size"].to_numpy(dtype=np.float64) ** (-alpha)
        np.save(out / "sample_weight.npy", w / w.mean())

    for name, arr in {"pos": pos, "cell": cell, "atomic_numbers": Z, "num_atoms": num_atoms,
                      "structure_id": ids, "spin_types": spins}.items():
        np.save(out / f"{name}.npy", arr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    master = Path(cfg["paths"]["processed_dir"]) / "altermagnets_master.parquet"
    cache = Path(cfg["paths"]["cache_dir"])
    df = pd.read_parquet(master)

    stats = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        if len(sub) == 0:
            sys.exit(f"split '{split}' is empty - add more data or lower the split fractions")
        build_split(sub, cache / split, float(cfg.get('balance', {}).get('alpha', 0.5)))
        stats[split] = int(len(sub))
        print(f"{split}: {len(sub)} structures, {int(sub['n_atoms'].sum())} atoms -> {cache/split}")

    # dataset statistics useful for hyper-parameters
    vol = np.array([abs(np.linalg.det(as_matrix(m))) for m in df["lattice_matrix"]])
    density = float(np.mean(df["n_atoms"].to_numpy() / vol))
    n_atoms_dist = {int(k): float(v) for k, v in (df["n_atoms"].value_counts(normalize=True).sort_index()).items()}
    (cache / "dataset_stats.json").write_text(json.dumps({
        "splits": stats, "mean_atom_density_per_A3": density,
        "num_atoms_distribution": n_atoms_dist,
        "note": "mean_atom_density can replace data_module.average_density (lattice prior); "
                "num_atoms_distribution is used by evaluation/01_generate_mcifs.py"}, indent=2))
    print(f"mean atom density {density:.4f} atoms/A^3 (MatterGen's alex_mp_20 default: 0.0577)")
    print(f"wrote {cache/'dataset_stats.json'}")


if __name__ == "__main__":
    main()
