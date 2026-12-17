#!/usr/bin/env python
"""Inspect a downloaded data folder and say which ingestion route applies.

    python data_pipeline/00_inspect_download.py data/external/S5

Reports file-type counts, how many files are *magnetic* CIFs (contain site moments), how many
folders look like VASP calculations with a MAGMOM, and the head of any CSV / JSON files, then
prints the exact next command. If none of the known routes fits, copy this report to the person
helping you (it contains everything needed to write an exact parser).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

MAG_MARKERS = ("_atom_site_moment", "_atom_site_magnetic_moment", "_space_group_magn")


def head(path: Path, n: int = 4, width: int = 160) -> list[str]:
    try:
        with open(path, errors="replace") as fh:
            return [fh.readline().rstrip("\n")[:width] for _ in range(n)]
    except OSError:
        return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--label", default="S?", help="source label to put in the suggested command, e.g. S5")
    args = ap.parse_args()
    root = Path(args.folder)
    if not root.exists():
        sys.exit(f"{root} does not exist")

    files = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]
    ext = collections.Counter((p.suffix.lower() or p.name) for p in files)
    total_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"{root}: {len(files)} files, {total_mb:.1f} MB")
    print("by extension:", dict(ext.most_common(15)))

    cifs = [p for p in files if p.suffix.lower() in (".cif", ".mcif")]
    magnetic = []
    for p in cifs:
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        if any(m in text for m in MAG_MARKERS):
            magnetic.append(p)
    vasp_dirs = [p.parent for p in files if p.name == "INCAR" and ((p.parent / "POSCAR").exists() or (p.parent / "CONTCAR").exists())]
    vasp_magmom = [d for d in vasp_dirs if "MAGMOM" in (d / "INCAR").read_text(errors="replace").upper()]
    leftover_archives = [p for p in files if p.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))]

    print(f"\nCIF/mCIF files            : {len(cifs)}   (with site moments: {len(magnetic)})")
    print(f"VASP folders with INCAR   : {len(vasp_dirs)}   (INCAR contains MAGMOM: {len(vasp_magmom)})")
    unpacked = [p for p in leftover_archives if not (p.parent / (p.name + "_unpacked")).exists()]
    if unpacked:
        print(f"archives not yet unpacked : {[p.name for p in unpacked][:5]}")

    for p in [q for q in files if q.suffix.lower() in (".csv", ".tsv", ".json", ".txt", ".md")][:6]:
        print(f"\n--- {p.relative_to(root)} (first lines)")
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(p.read_text())
                print(type(obj).__name__, list(obj)[:10] if isinstance(obj, dict) else f"len={len(obj)}")
                continue
            except Exception:  # noqa: BLE001
                pass
        for line in head(p):
            print("   ", line)
    if magnetic:
        print("\n--- sample magnetic CIF:", magnetic[0].relative_to(root))
        for line in head(magnetic[0], 14):
            print("   ", line)

    print("\n=== recommended next step ===")
    if magnetic:
        print(f"Magnetic CIFs found. Ingest them directly:\n  python data_pipeline/01_fetch_sources.py --local {args.label}={root}")
    elif vasp_magmom:
        print(f"VASP folders with MAGMOM found. Convert, then ingest:\n"
              f"  python data_pipeline/convert_vasp_to_mcif.py --in-dir {root} --out-dir data/manual/{args.label}\n"
              f"  python data_pipeline/01_fetch_sources.py --local {args.label}=data/manual/{args.label}")
    else:
        print("No ready-made route matches (moments are probably stored in a table, JSON or database).\n"
              "Send this whole report; an exact parser for this layout can then be written.")


if __name__ == "__main__":
    main()
