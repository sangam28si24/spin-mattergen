#!/usr/bin/env python
"""Step 2 - project moments, assign spin_types {0,1,2}, verify the spin space group.

For every ``data/raw/<S>/*.mcif``:
  1. parse with ``primitive=False`` (magnetic supercell preserved)
  2. Neel-axis projection  m_i = m_vec_i . n   (n = leading eigenvector of sum_i m_i (x) m_i)
  3. discretise with tau = 0.3 mu_B  ->  spin_types  (0 non-mag, 1 up, 2 down)
  4. run findspingroup on the idealised (+-3 / 0 mu_B) magnetic structure; keep only structures
     it classifies as altermagnets (switch: standardize.require_altermagnet) and record the
     spin-space-group label and nodal wave class (d / g / i)
Output: data/interim/standardized.parquet (unified schema, spec section 3) and
        data/interim/rejected.csv (every dropped entry with the reason).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (  # noqa: E402
    analyze_spin_group,
    collinearity_ratio,
    discretize_spins,
    load_yaml,
    magmom_vectors,
    neel_axis_projection,
    parse_mcif,
    spin_types_to_magmoms,
    write_mcif,
)
from mattergen_patches.magnetic_elements import MAGNETIC_ELEMENTS  # noqa: E402


def process_one(job: dict) -> dict:
    """Returns {'ok': True, 'row': {...}} or {'ok': False, 'am_id': ..., 'reason': ...}."""
    am_id = job["am_id"]
    try:
        struct = parse_mcif(job["path"])
        vectors = magmom_vectors(struct)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "am_id": am_id, "reason": f"parse error: {exc}"}

    # induced moments on ligands (O, F, ...) are not spin sites: drop them before axis fit and verification
    nonmag = ~np.isin(struct.atomic_numbers, MAGNETIC_ELEMENTS)
    size = np.linalg.norm(vectors, axis=1)
    zeroed = [(struct[i].specie.symbol, float(size[i])) for i in np.flatnonzero(nonmag & (size > job["tau"]))]
    vectors = np.where(nonmag[:, None], 0.0, vectors)

    ratio = collinearity_ratio(vectors, job["tau"])
    if ratio > job["collinear_tol"]:
        return {"ok": False, "am_id": am_id, "reason": f"non-collinear moments (lambda2/lambda1 = {ratio:.3f})"}
    m = neel_axis_projection(vectors)
    s = discretize_spins(m, job["tau"])
    if not np.any(s != 0):
        return {"ok": False, "am_id": am_id, "reason": "no magnetic-element site above the moment threshold", "zeroed": zeroed}
    if job["dimensionality"] not in job["include_dimensionality"]:
        return {"ok": False, "am_id": am_id, "reason": f"dimensionality {job['dimensionality']} excluded"}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "ideal.mcif"
        write_mcif(struct, s, tmp_path)
        try:
            ssg = analyze_spin_group(tmp_path, space_tol=job["space_tol"])
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "am_id": am_id, "reason": f"findspingroup error: {exc}"}
    if job["require_altermagnet"] and not ssg["is_altermagnet"]:
        return {"ok": False, "am_id": am_id, "reason": f"not an altermagnet ({ssg['magnetic_phase']})"}

    valid_waves = ("d-wave", "g-wave", "i-wave")
    # one uniform classification for all sources (findspingroup); the source's own label is kept separately
    wave = ssg["wave_type"] if ssg["wave_type"] in valid_waves else (job["wave_type"] if job["wave_type"] in valid_waves else "unknown")
    gap = job["band_gap_ev"]
    row = {
        "am_id": am_id,
        "source": job["source"],
        "formula_reduced": struct.composition.reduced_formula,
        "dimensionality": job["dimensionality"],
        "wave_type": wave,
        "wave_type_source": job["wave_type"],
        "electronic_type": job["electronic_type"] or "unknown",
        "band_gap_ev": float(gap) if gap not in ("", None) else math.nan,
        "space_group_number": ssg["space_group_number"],
        "spin_space_group": ssg["spin_space_group"],
        "n_atoms": len(struct),
        "lattice_matrix": struct.lattice.matrix.tolist(),
        "atomic_numbers": [int(z) for z in struct.atomic_numbers],
        "species": [str(sp) for sp in struct.species],
        "frac_coords": (struct.frac_coords % 1.0).tolist(),
        "magmoms_scalar": [round(float(x), 4) for x in m],
        "spin_types": [int(x) for x in s],
    }
    return {"ok": True, "row": row, "zeroed": zeroed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    raw_dir, interim = Path(cfg["paths"]["raw_dir"]), Path(cfg["paths"]["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    st = cfg["standardize"]

    jobs = []
    for src_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        meta = {}
        if (src_dir / "meta.csv").exists():
            with open(src_dir / "meta.csv", newline="") as fh:
                meta = {r["am_id"]: r for r in csv.DictReader(fh)}
        for f in sorted(src_dir.glob("*.mcif")):
            m = meta.get(f.stem, {})
            jobs.append({
                "am_id": f.stem, "path": str(f), "source": m.get("source") or src_dir.name,
                "dimensionality": m.get("dimensionality") or cfg["sources"].get(src_dir.name, {}).get("dimensionality", "3D"),
                "wave_type": m.get("wave_type", ""), "electronic_type": m.get("electronic_type", ""),
                "band_gap_ev": m.get("band_gap_ev", ""), "tau": st["spin_threshold_mub"], "space_tol": st.get("space_tol", 0.02), "collinear_tol": st.get("collinear_tol", 0.01),
                "require_altermagnet": st["require_altermagnet"], "include_dimensionality": st["include_dimensionality"],
            })
    if not jobs:
        sys.exit(f"no .mcif files under {raw_dir}; run 01_fetch_sources.py first")
    print(f"processing {len(jobs)} magnetic CIFs ...")

    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            results = list(ex.map(process_one, jobs))
    else:
        results = [process_one(j) for j in jobs]

    rows = [r["row"] for r in results if r["ok"]]
    rejected = [r for r in results if not r["ok"]]
    pd.DataFrame(rows).to_parquet(interim / "standardized.parquet", index=False)
    with open(interim / "rejected.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["am_id", "reason"])
        for r in rejected:
            w.writerow([r["am_id"], r["reason"]])
    print(f"kept {len(rows)} / {len(jobs)}  ->  {interim/'standardized.parquet'}")
    print(f"rejected {len(rejected)}  ->  {interim/'rejected.csv'}")
    removed: dict[str, list[float]] = {}
    for r in results:
        for symbol, value in r.get("zeroed", []):
            removed.setdefault(symbol, []).append(value)
    for symbol, values in sorted(removed.items()):
        print(f"zeroed moments on non-magnetic {symbol}: {len(values)} sites, max |m| = {max(values):.2f} muB")
    if rows:
        df = pd.DataFrame(rows)
        print(df.groupby(["source", "wave_type"]).size().to_string())


if __name__ == "__main__":
    main()
