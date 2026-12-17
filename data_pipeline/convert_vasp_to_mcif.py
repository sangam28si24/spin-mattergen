#!/usr/bin/env python
"""Helper: turn VASP-style entries (POSCAR/CONTCAR + INCAR with MAGMOM) into .mcif files.

Many altermagnet databases ship one folder per material with a POSCAR and an INCAR whose MAGMOM
tag holds the site moments. Point --in-dir at the parent folder; every sub-folder (or the folder
itself) containing a POSCAR or CONTCAR plus an INCAR is converted to <out-dir>/<folder>.mcif,
which `01_fetch_sources.py --local S?=<out-dir>` can then ingest.
MAGMOM must list one value per atom in POSCAR order (the "n*value" shorthand is expanded).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.io.vasp import Incar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SPIN_THRESHOLD_MUB  # noqa: E402,F401


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root, out = Path(args.in_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for incar_path in sorted(root.rglob("INCAR")):
        d = incar_path.parent
        pos = next((d / name for name in ("CONTCAR", "POSCAR") if (d / name).exists() and (d / name).stat().st_size > 0), None)
        if pos is None:
            print(f"{d}: no POSCAR/CONTCAR - skipped")
            continue
        incar = Incar.from_file(incar_path)
        mags = incar.get("MAGMOM")
        s = Structure.from_file(pos)
        if mags is None or len(mags) != len(s):
            print(f"{d}: MAGMOM missing or length {None if mags is None else len(mags)} != {len(s)} atoms - skipped")
            continue
        s.add_site_property("magmom", [float(m) for m in mags])
        name = d.name if d != root else root.name
        CifWriter(s, write_magmoms=True).write_file(str(out / f"{name}.mcif"))
        n += 1
    print(f"converted {n} entries to {out}")


if __name__ == "__main__":
    main()
