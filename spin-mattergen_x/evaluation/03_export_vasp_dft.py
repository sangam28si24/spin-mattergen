#!/usr/bin/env python
"""Export verified candidates as VASP spin-polarised relax inputs (one folder per structure).

Each ``<out-dir>/<name>/`` gets POSCAR, INCAR, KPOINTS and POTCAR_ORDER.txt. POTCAR files are
licensed and are NOT generated: concatenate the POTCARs in the order printed in POTCAR_ORDER.txt
(see README). Atoms are written species-contiguous (sorted) and MAGMOM follows that same order.

INCAR defaults (PBE, collinear, no SOC): ISPIN=2, MAGMOM = +-3.0 / 0.0 mu_B from spin_types,
ENCUT=520, EDIFF=1e-6, ISMEAR=0, SIGMA=0.05, ISIF=3 relaxation (use --static for single point),
LASPH=.TRUE., LORBIT=11. --ldau adds Materials-Project-style Hubbard U for oxides/fluorides.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from pymatgen.io.vasp import Incar, Kpoints, Poscar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import discretize_spins, magmom_vectors, neel_axis_projection, parse_mcif, spin_types_to_magmoms  # noqa: E402

MP_U = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}


def magmom_string(values: list[float]) -> str:
    return " ".join(f"{len(list(g))}*{v}" for v, g in itertools.groupby(values))


def export_one(mcif: Path, out_root: Path, args: argparse.Namespace) -> None:
    s = parse_mcif(mcif)
    spins = discretize_spins(neel_axis_projection(magmom_vectors(s)))
    s.add_site_property("spin_type", [int(x) for x in spins])
    s = s.get_sorted_structure()  # species-contiguous POSCAR; site properties travel with sites
    spins = list(s.site_properties["spin_type"])
    mags = spin_types_to_magmoms(spins, args.moment)

    poscar_struct = s.copy()
    for prop in list(poscar_struct.site_properties):
        poscar_struct.remove_site_property(prop)
    poscar = Poscar(poscar_struct, comment=mcif.stem)
    symbols = list(poscar.site_symbols)
    assert len(set(symbols)) == len(symbols), f"species not contiguous in POSCAR: {symbols}"

    incar = {
        "SYSTEM": mcif.stem, "PREC": "Accurate", "ENCUT": args.encut, "EDIFF": 1e-6, "ISMEAR": 0, "SIGMA": 0.05,
        "ISPIN": 2, "MAGMOM": magmom_string(mags), "LORBIT": 11, "LASPH": True, "LREAL": False,
        "ALGO": "Normal", "NELM": 200, "LWAVE": False, "LCHARG": True,
    }
    if args.static:
        incar.update({"IBRION": -1, "NSW": 0})
    else:
        incar.update({"IBRION": 2, "ISIF": 3, "NSW": 100, "EDIFFG": -0.01})
    if args.ldau and {"O", "F"} & set(symbols):
        incar.update({
            "LDAU": True, "LDAUTYPE": 2, "LMAXMIX": 4,
            "LDAUL": " ".join("2" if el in MP_U else "-1" for el in symbols),
            "LDAUU": " ".join(str(MP_U.get(el, 0)) for el in symbols),
            "LDAUJ": " ".join("0" for _ in symbols),
        })
    d = out_root / mcif.stem
    d.mkdir(parents=True, exist_ok=True)
    poscar.write_file(d / "POSCAR")
    Incar(incar).write_file(d / "INCAR")
    Kpoints.automatic_density(poscar_struct, args.kppa, force_gamma=True).write_file(d / "KPOINTS")
    (d / "POTCAR_ORDER.txt").write_text("\n".join(symbols) + "\n")
    print(f"{mcif.stem}: {poscar_struct.composition.formula} | MAGMOM = {incar['MAGMOM']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passed-dir", required=True, help="evaluation/02 output: <out-dir>/passed")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--encut", type=float, default=520)
    ap.add_argument("--kppa", type=int, default=1000, help="k-points per reciprocal atom")
    ap.add_argument("--moment", type=float, default=3.0, help="initial |MAGMOM| for magnetic sites (mu_B)")
    ap.add_argument("--static", action="store_true", help="single-point instead of ISIF=3 relaxation")
    ap.add_argument("--ldau", action="store_true", help="add MP-style Hubbard U for O/F-containing structures")
    args = ap.parse_args()
    files = sorted(Path(args.passed_dir).glob("*.mcif"))
    if not files:
        sys.exit(f"no .mcif files in {args.passed_dir} (did any structure pass evaluation/02?)")
    for f in files:
        export_one(f, Path(args.out_dir), args)
    print(f"exported {len(files)} calculations to {args.out_dir}")


if __name__ == "__main__":
    main()
