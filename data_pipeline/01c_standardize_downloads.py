#!/usr/bin/env python
"""Step 1c - convert manually downloaded files of S1 / S2 (or any folder of mCIFs) into the single raw
format the rest of the pipeline reads:

    <raw_dir>/<S>/<id>.mcif        canonical magnetic CIF, P1, one line per atom, per-site moment VECTORS
    <raw_dir>/<S>/meta.csv         am_id, source, dimensionality, wave_type, electronic_type, band_gap_ev, ...
    <raw_dir>/<S>/standardize_report.csv   one line per input row/file: ok / skipped + reason

After this script, continue with 02_standardize_and_verify.py (no --local call needed for these sources).

Supported inputs
  S1  magdatabase.nju.edu.cn   files saved as <SG>_<U type>_<mark>.mcif that are really FINDSYM output
                               (a text log with the full atom list + a symmetrised CIF at the end), described
                               by your manifest.csv. The atom list in the log is used (no symmetry expansion).
  S2  altermagnets.anyterial.se  regular P1 magnetic CIFs (anyt_am-1-N_<formula>.mcif), described by your
                               manifest_amdb.csv and, optionally, amdb_entries.json / amdb_structures.json
                               (wave class, electronic type, band gap; and an independent cross-check).
  any other label / folder     every *.mcif and *.cif that contains site moments (pymatgen reader; also
                               FINDSYM-style files are auto-detected).

Examples
  python data_pipeline/01c_standardize_downloads.py --source S1 --in-dir $SPIN_WORK/downloads/S1 --manifest $SPIN_WORK/downloads/S1/manifest.csv
  python data_pipeline/01c_standardize_downloads.py --source S2 --in-dir $SPIN_WORK/downloads/S2 --manifest $SPIN_WORK/downloads/S2/manifest_amdb.csv \\
         --entries $SPIN_WORK/downloads/S2/amdb_entries.json --structures $SPIN_WORK/downloads/S2/amdb_structures.json
  python data_pipeline/01c_standardize_downloads.py --source S3 --in-dir $SPIN_WORK/downloads/S3
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.cif import CifParser, CifWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_yaml, magmom_vectors, parse_mcif  # noqa: E402

META_FIELDS = ["am_id", "source", "dimensionality", "wave_type", "electronic_type", "band_gap_ev",
               "origin_file", "source_id", "u_type", "mark", "magnetic_label", "source_classification"]

# --------------------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------------------
FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
ATOM_LINE = re.compile(rf"^\s*(\d+)\s+([A-Z][a-z]?)\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})\s*$")


def is_findsym_log(text: str) -> bool:
    return "FINDSYM, Version" in text[:600] and "Lattice vectors in cartesian coordinates" in text


def read_findsym_log(text: str) -> Structure:
    """Parse the atom table of a FINDSYM log (the *input* cell with every atom and its moment vector)."""
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().startswith("Lattice vectors in cartesian coordinates"))
    rows = []
    for l in lines[i + 1 : i + 4]:
        rows.append([float(x) for x in l.split()])
    lattice = Lattice(np.array(rows))
    declared = None
    for k, l in enumerate(lines):
        if l.strip().startswith("Number of atoms in unit cell"):
            declared = int(lines[k + 1].split()[0])
            break
    species, frac, mags = [], [], []
    start = next(k for k, l in enumerate(lines) if "Position" in l and "Magnetic moment" in l)
    for l in lines[start + 1 :]:
        m = ATOM_LINE.match(l)
        if m:
            species.append(m.group(2))
            frac.append([float(m.group(j)) for j in (3, 4, 5)])
            mags.append([float(m.group(j)) for j in (6, 7, 8)])
        elif species:  # the table is contiguous; first non-matching line after it ends it
            break
    if not species:
        raise ValueError("no atom table found in FINDSYM log")
    if declared is not None and declared != len(species):
        raise ValueError(f"atom table has {len(species)} rows but the log declares {declared} atoms")
    return Structure(lattice, species, np.array(frac), site_properties={"magmom": mags})


def findsym_cif_crosscheck(text: str, ref: Structure) -> str:
    """Parse the symmetrised CIF at the end of a FINDSYM log (pymatgen expands the magnetic symmetry
    operations) and compare site count + composition with the atom table. Returns a short status."""
    marker = "# CIF file created by FINDSYM"
    if marker not in text:
        return "no_cif_section"
    cif = text[text.index(marker):]
    with tempfile.NamedTemporaryFile("w", suffix=".mcif", delete=False) as fh:
        fh.write(cif)
        tmp = fh.name
    try:
        s2 = CifParser(tmp).parse_structures(primitive=False)[0]
    except Exception as exc:  # noqa: BLE001
        return f"cif_unparsable({type(exc).__name__})"
    finally:
        Path(tmp).unlink(missing_ok=True)
    if len(s2) != len(ref) or s2.composition.reduced_formula != ref.composition.reduced_formula:
        return f"MISMATCH(cif {len(s2)} atoms {s2.composition.reduced_formula} vs table {len(ref)} atoms {ref.composition.reduced_formula})"
    return "ok"


def make_right_handed(s: Structure) -> Structure:
    """Swap lattice vectors a<->b (and the matching coordinates) if det < 0. Same crystal, right-handed cell.
    Moment vectors are untouched: spin labels only depend on the relative orientation of moments."""
    if np.linalg.det(s.lattice.matrix) >= 0:
        return s
    m = s.lattice.matrix[[1, 0, 2]]
    f = s.frac_coords[:, [1, 0, 2]]
    return Structure(Lattice(m), s.species, f, site_properties=s.site_properties)


def read_any(path: Path, crosscheck: bool = True) -> tuple[Structure, str]:
    """Auto-detect the file type and return (structure with 'magmom' vectors, note)."""
    text = path.read_text(errors="replace")
    if is_findsym_log(text):
        s = read_findsym_log(text)
        note = f"findsym:{findsym_cif_crosscheck(text, s)}" if crosscheck else "findsym"
        if note.startswith("findsym:MISMATCH"):
            raise ValueError(note)
        return make_right_handed(s), note
    s = parse_mcif(path)
    magmom_vectors(s)  # raises if there are no moments
    return make_right_handed(s), "cif"


def write_canonical(s: Structure, path: Path) -> None:
    CifWriter(s, write_magmoms=True).write_file(str(path))


def clean_name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)).strip("_")


def norm_wave(x) -> str:
    x = str(x or "").strip().lower().replace("-wave", "")
    return f"{x}-wave" if x in ("d", "g", "i") else ""


# --------------------------------------------------------------------------------------
# S1 (magdatabase.nju.edu.cn)
# --------------------------------------------------------------------------------------
def standardize_s1(args, out_dir: Path) -> tuple[list[dict], list[dict]]:
    mf = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    for c in mf.columns:
        mf[c] = mf[c].str.replace("\n", "", regex=False).str.strip()
    root = Path(args.in_dir)
    by_name: dict[str, list[Path]] = collections.defaultdict(list)
    for p in list(root.rglob("*.mcif")) + list(root.rglob("*.cif")):
        by_name[p.name].append(p)

    cache: dict[Path, tuple] = {}
    candidates, report = [], []
    for r in mf.itertuples(index=False):
        rec = r._asdict()
        key = f"{rec['id']}|{rec['mark']}|{rec['uType']}"
        if args.require_altermagnet_flag and rec.get("altermagnets", "True") != "True":
            report.append({"key": key, "file": "", "status": "skipped", "reason": "manifest altermagnets != True"}); continue
        if args.require_collinear_flag and rec.get("collinear", "True") != "True":
            report.append({"key": key, "file": "", "status": "skipped", "reason": "manifest collinear != True"}); continue
        p = root / rec["local_path"] if rec.get("local_path") else None
        if p is None or not p.exists():
            same = by_name.get(Path(rec.get("local_path", "")).name, []) or by_name.get(Path(rec.get("local_path", "")).with_suffix(".cif").name, [])
            hits = [q for q in same if rec["id"] in str(q)] or same
            p = hits[0] if hits else None
        if p is None:
            report.append({"key": key, "file": "", "status": "skipped", "reason": "file not found"}); continue
        if p not in cache:
            try:
                cache[p] = read_any(p, crosscheck=not args.no_crosscheck) + (None,)
            except Exception as exc:  # noqa: BLE001
                cache[p] = (None, None, f"{type(exc).__name__}: {exc}")
        s, note, err = cache[p]
        if err:
            report.append({"key": key, "file": str(p), "status": "skipped", "reason": f"unreadable: {err[:150]}"}); continue
        if rec.get("chemicalFormula"):
            try:
                if Composition(rec["chemicalFormula"]).reduced_formula != s.composition.reduced_formula:
                    report.append({"key": key, "file": str(p), "status": "skipped",
                                   "reason": f"formula mismatch (manifest {rec['chemicalFormula']} vs file {s.composition.reduced_formula})"}); continue
            except Exception:  # noqa: BLE001
                pass
        candidates.append({"rec": rec, "path": p, "structure": s, "note": note, "key": key})

    # one representative per (material id, magnetic configuration mark): prefer the best-founded U
    prio = {u: i for i, u in enumerate(args.u_priority.split(","))}
    if args.keep_all_u:
        chosen = candidates
    else:
        groups: dict[tuple, list[dict]] = collections.defaultdict(list)
        for c in candidates:
            groups[(c["rec"]["id"], c["rec"]["mark"])].append(c)
        chosen = [sorted(v, key=lambda c: prio.get(c["rec"]["uType"], 99))[0] for v in groups.values()]
        dropped = {id(c) for c in candidates} - {id(c) for c in chosen}
        for c in candidates:
            if id(c) in dropped:
                report.append({"key": c["key"], "file": str(c["path"]), "status": "skipped",
                               "reason": f"other U variant of the same configuration kept (priority {args.u_priority})"})

    meta = []
    for c in chosen:
        rec = c["rec"]
        name = clean_name(f"S1_{rec['id']}_{rec['mark']}" + (f"_{rec['uType']}" if args.keep_all_u else ""))
        write_canonical(c["structure"], out_dir / f"{name}.mcif")
        gap = rec.get("bandGap", "")
        et = {"metal": "metallic", "insulator": "insulating"}.get(rec.get("metalOrInsulator", "").lower(), "")
        meta.append({"am_id": name, "source": "S1", "dimensionality": "3D", "wave_type": "", "electronic_type": et,
                     "band_gap_ev": gap, "origin_file": str(c["path"]), "source_id": rec["id"], "u_type": rec["uType"],
                     "mark": rec["mark"], "magnetic_label": rec.get("magneticConfiguration", ""), "source_classification": ""})
        report.append({"key": c["key"], "file": str(c["path"]), "status": "ok", "reason": c["note"]})
    return meta, report


# --------------------------------------------------------------------------------------
# S2 (altermagnets.anyterial.se)
# --------------------------------------------------------------------------------------
def structure_from_amdb_json(js: dict) -> Structure | None:
    a = js["attributes"]
    if any(len(sp.get("chemical_symbols", [])) != 1 or sp.get("concentration", [1.0])[0] != 1.0 for sp in a["species"]):
        return None  # partial occupancy / vacancies
    return Structure(Lattice(np.array(a["lattice_vectors"])), a["species_at_sites"],
                     np.array(a["fractional_site_positions"]), site_properties={"magmom": a["_httk_site_moments"]})


def standardize_s2(args, out_dir: Path) -> tuple[list[dict], list[dict]]:
    mf = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    entries = {e["id"]: e for e in json.load(open(args.entries))} if args.entries else {}
    structs = {s["id"]: s for s in json.load(open(args.structures))} if args.structures else {}
    root = Path(args.in_dir)
    by_id: dict[str, Path] = {}
    for p in list(root.rglob("*.mcif")) + list(root.rglob("*.cif")):
        m = re.search(r"anyt[._]am-(\d+)-(\d+)", p.name)
        if m:  # file names may have '.' or '_' after 'anyt'
            by_id[f"anyt.am-{m.group(1)}-{m.group(2)}"] = p

    meta, report = [], []
    for r in mf.itertuples(index=False):
        rec = r._asdict()
        aid = rec["anyt_id"]
        if rec.get("status") not in ("ok", ""):
            report.append({"key": aid, "file": "", "status": "skipped", "reason": f"manifest status: {rec['status']}"}); continue
        if rec.get("partial_occ", "").lower() == "true":
            report.append({"key": aid, "file": "", "status": "skipped", "reason": "partial occupancy"}); continue
        p = by_id.get(aid)
        if p is None:
            report.append({"key": aid, "file": "", "status": "skipped", "reason": "file not found"}); continue
        try:
            s, note = read_any(p)
        except Exception as exc:  # noqa: BLE001
            report.append({"key": aid, "file": str(p), "status": "skipped", "reason": f"unreadable: {str(exc)[:150]}"}); continue

        e = entries.get(aid, {})
        ea = e.get("attributes", {})
        # independent cross-check against the OPTIMADE dump of the same entry
        sid = (((e.get("relationships") or {}).get("structures") or {}).get("data") or [{}])[0].get("id")
        if sid in structs:
            ref = structure_from_amdb_json(structs[sid])
            if ref is None:
                report.append({"key": aid, "file": str(p), "status": "skipped", "reason": "partial occupancy (JSON)"}); continue
            if len(ref) != len(s) or ref.composition.reduced_formula != s.composition.reduced_formula:
                report.append({"key": aid, "file": str(p), "status": "skipped", "reason": "mcif disagrees with JSON (sites/composition)"}); continue
            dv = abs(abs(ref.volume) - abs(s.volume)) / abs(ref.volume)
            dm = float(np.abs(magmom_vectors(ref) - magmom_vectors(s)).max())
            if dv > 1e-3 or dm > 5e-3:
                report.append({"key": aid, "file": str(p), "status": "skipped",
                               "reason": f"mcif disagrees with JSON (volume diff {dv:.1e}, max moment diff {dm:.3f})"}); continue
            note += "+json_ok"
        name = clean_name(f"S2_{aid}_{rec.get('formula', '')}")
        write_canonical(s, out_dir / f"{name}.mcif")
        meta.append({"am_id": name, "source": "S2", "dimensionality": "3D",
                     "wave_type": norm_wave(ea.get("_anyterial_wave_class", "")),
                     "electronic_type": ea.get("_anyterial_electronic_type", ""),
                     "band_gap_ev": ea.get("_httk_dft_band_gap", ""), "origin_file": str(p), "source_id": aid,
                     "u_type": "", "mark": "", "magnetic_label": ea.get("_anyterial_magnetic_phase", ""),
                     "source_classification": rec.get("classification") or ea.get("_anyterial_classification", "")})
        report.append({"key": aid, "file": str(p), "status": "ok", "reason": note})
    return meta, report


# --------------------------------------------------------------------------------------
# any other folder
# --------------------------------------------------------------------------------------
def standardize_generic(args, out_dir: Path) -> tuple[list[dict], list[dict]]:
    meta, report = [], []
    for p in sorted(list(Path(args.in_dir).rglob("*.mcif")) + list(Path(args.in_dir).rglob("*.cif"))):
        try:
            s, note = read_any(p, crosscheck=not args.no_crosscheck)
        except Exception as exc:  # noqa: BLE001
            report.append({"key": p.stem, "file": str(p), "status": "skipped", "reason": f"no moments / unreadable: {str(exc)[:120]}"}); continue
        name = clean_name(f"{args.source}_{p.stem}")
        write_canonical(s, out_dir / f"{name}.mcif")
        meta.append({"am_id": name, "source": args.source, "dimensionality": args.dimensionality, "wave_type": "",
                     "electronic_type": "", "band_gap_ev": "", "origin_file": str(p), "source_id": p.stem,
                     "u_type": "", "mark": "", "magnetic_label": "", "source_classification": ""})
        report.append({"key": p.stem, "file": str(p), "status": "ok", "reason": note})
    return meta, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    ap.add_argument("--source", required=True, help="S1, S2 (special handling) or any label such as S3")
    ap.add_argument("--in-dir", required=True, help="folder that contains the downloaded files")
    ap.add_argument("--manifest", help="S1: manifest.csv; S2: manifest_amdb.csv")
    ap.add_argument("--entries", help="S2 only: amdb_entries.json (wave class, electronic type, gap)")
    ap.add_argument("--structures", help="S2 only: amdb_structures.json (independent cross-check)")
    ap.add_argument("--u-priority", default="U_LR,U_LR_half,U_0", help="S1: which Hubbard-U variant to keep when a configuration exists at several U")
    ap.add_argument("--keep-all-u", action="store_true", help="S1: keep every U variant instead of one per configuration")
    ap.add_argument("--no-crosscheck", action="store_true", help="S1: skip the CIF-section cross-check (faster)")
    ap.add_argument("--no-altermagnet-flag-filter", dest="require_altermagnet_flag", action="store_false")
    ap.add_argument("--no-collinear-flag-filter", dest="require_collinear_flag", action="store_false")
    ap.add_argument("--dimensionality", default="3D", help="generic mode: 3D or 2D")
    args = ap.parse_args()
    args.source = args.source.upper()

    cfg = load_yaml(args.config)
    out_dir = Path(cfg["paths"]["raw_dir"]) / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.mcif"):  # a re-run replaces, never mixes with, earlier output
        old.unlink()

    if args.source == "S1":
        if not args.manifest:
            sys.exit("S1 needs --manifest manifest.csv")
        meta, report = standardize_s1(args, out_dir)
    elif args.source == "S2":
        if not args.manifest:
            sys.exit("S2 needs --manifest manifest_amdb.csv")
        meta, report = standardize_s2(args, out_dir)
    else:
        meta, report = standardize_generic(args, out_dir)

    with open(out_dir / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows(meta)
    with open(out_dir / "standardize_report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "file", "status", "reason"])
        w.writeheader()
        w.writerows(report)

    n_ok = sum(r["status"] == "ok" for r in report)
    reasons = collections.Counter(re.sub(r"\(.*", "", r["reason"]).strip() for r in report if r["status"] != "ok")
    print(f"[{args.source}] wrote {n_ok} canonical magnetic CIFs to {out_dir}")
    for k, v in reasons.most_common():
        print(f"    skipped {v:>5}  {k}")
    print(f"details: {out_dir/'standardize_report.csv'}")
    print("next:  python data_pipeline/02_standardize_and_verify.py")


if __name__ == "__main__":
    main()
