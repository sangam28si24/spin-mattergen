#!/usr/bin/env python
"""Offline test of data_pipeline/01c_standardize_downloads.py with synthetic S1-style (FINDSYM log) and
S2-style (P1 magnetic CIF + JSON) inputs. Run from the repository root:  python tests/test_standardize.py"""
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

ROOT = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="std_test_"))


def rutile(a, c, u, tm, x, mags):
    s = Structure(Lattice.tetragonal(a, c), [tm, tm, x, x, x, x],
                  [[0, 0, 0], [.5, .5, .5], [u, u, 0], [-u, -u, 0], [.5 + u, .5 - u, .5], [.5 - u, .5 + u, .5]])
    s.add_site_property("magmom", mags)
    return s


def findsym_text(s: Structure) -> str:
    """A file in the format magdatabase.nju.edu.cn serves: FINDSYM log (full atom table) + symmetrised CIF."""
    L = s.lattice.matrix
    lines = ["FINDSYM, Version 7.1.6, Oct 2023", "Written by Harold T. Stokes, Branton J. Campbell, and Dorian M. Hatch", "Brigham Young University", "",
             "Lattice vectors in cartesian coordinates:"]
    lines += ["  " + "  ".join(f"{x:9.5f}" for x in row) for row in L]
    lines += ["Lattice parameters, a,b,c,alpha,beta,gamma:", "  " + "  ".join(f"{x:9.5f}" for x in (*s.lattice.abc, *s.lattice.angles)),
              "Centering: P", "Number of atoms in unit cell:", f"   {len(s)}", "Type of each atom:", " ".join(f"{n}*{e}" for e, n in s.composition.as_dict().items()) + " ",
              "         Position                     Magnetic moment        "]
    for i, (site, m) in enumerate(zip(s, s.site_properties["magmom"]), 1):
        lines.append(f"{i:5d} {site.specie.symbol:<2s} " + "  ".join(f"{x:8.5f}" for x in site.frac_coords) + "   " + " ".join(f"{x:6.3f}" for x in (0.0, 0.0, m)))
    lines += ["", "Tolerance of lattice:   0.00001", "------------------------------------------", "Magnetic Space Group: 136.499  P4_2/mnm", "------------------------------------------",
              "# CIF file created by FINDSYM, version 7.1.3", ""]
    return "\n".join(lines) + str(CifWriter(s, write_magmoms=True)) + "\n# end of cif\n"


# ---------------------------------------------------------------- S1 fixtures
root = tmp / "S1"
rows = []
def put(id_, formula, sg, u, mark, struct, rel=None):
    rel = rel or f"altermagnet_mcifs/{id_}_{formula}/{sg}_{u}_{mark}.mcif"
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(findsym_text(struct))
    rows.append({"id": id_, "chemicalFormula": formula, "spaceGroupNo": sg, "altermagnets": "True", "magneticConfiguration": "AFM(Altermagnet)\n(SOM)",
                 "collinear": "True", "uType": u, "mark": mark, "bandGap": "1.5", "metalOrInsulator": "Insulator", "local_path": rel, "status": "downloaded"})
put("icsd_000001", "MnF2", "136", "U_0", "GM1_P_1", rutile(4.87, 3.31, .305, "Mn", "F", [4.5, -4.5, 0, 0, 0, 0]))
put("icsd_000001", "MnF2", "136", "U_LR", "GM1_P_1", rutile(4.87, 3.31, .305, "Mn", "F", [4.4, -4.4, 0, 0, 0, 0]))   # preferred variant
put("icsd_000002", "RuO2", "136", "U_0", "GM2_P_1", rutile(4.49, 3.11, .305, "Ru", "O", [1.0, -1.0, 0, 0, 0, 0]))
put("icsd_000003", "CoF2", "136", "U_0", "GM1_P_1", rutile(4.70, 3.18, .305, "Ni", "F", [2.0, -2.0, 0, 0, 0, 0]))   # file says Ni, manifest says Co -> must be skipped
rows.append({**rows[0], "id": "icsd_000004", "chemicalFormula": "NiO", "local_path": "altermagnet_mcifs/icsd_000004_NiO/nothere.mcif"})  # missing file
with open(root / "manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

cfg = (ROOT / "configs/data_altermagnets.yaml").read_text()
for k in ("raw_dir", "external_dir", "interim_dir", "processed_dir", "cache_dir"):
    cfg = re.sub(rf"({k}: )\S+", rf"\g<1>{tmp}/{k}", cfg)
(tmp / "cfg.yaml").write_text(cfg)


def run(*a):
    r = subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2500:], r.stderr[-2500:]); raise SystemExit("FAILED " + " ".join(a))
    return r.stdout


out = run("data_pipeline/01c_standardize_downloads.py", "--config", str(tmp / "cfg.yaml"), "--source", "S1", "--in-dir", str(root), "--manifest", str(root / "manifest.csv"))
assert "wrote 2 canonical" in out and "file not found" in out and "formula mismatch" in out and "other U variant" in out, out
meta = list(csv.DictReader(open(tmp / "raw_dir/S1/meta.csv")))
assert sorted(m["am_id"] for m in meta) == ["S1_icsd_000001_GM1_P_1", "S1_icsd_000002_GM2_P_1"], meta
assert next(m for m in meta if m["source_id"] == "icsd_000001")["u_type"] == "U_LR" and meta[0]["electronic_type"] == "insulating"
rep = open(tmp / "raw_dir/S1/standardize_report.csv").read()
assert "findsym:ok" in rep, rep           # the CIF section of the log agrees with its atom table
print("[PASS] S1: FINDSYM log parsed, CIF cross-check ok, U_LR chosen, missing file / formula mismatch / duplicate U skipped")

out = run("data_pipeline/01c_standardize_downloads.py", "--config", str(tmp / "cfg.yaml"), "--source", "S1", "--in-dir", str(root), "--manifest", str(root / "manifest.csv"), "--keep-all-u")
assert "wrote 3 canonical" in out, out
print("[PASS] S1 --keep-all-u keeps every U variant")

# ---------------------------------------------------------------- S2 fixtures
s2 = tmp / "S2"; s2.mkdir()
subprocess.run([sys.executable, "tests/make_toy_sources.py", str(tmp / "toy")], cwd=ROOT, check=True, capture_output=True)
for i, name in enumerate(("MnTe", "RuO2", "CrSb"), 1):
    (s2 / f"anyt_am-1-{i}_{name}.mcif").write_text((tmp / "toy" / f"{name}.mcif").read_text())
mrows = [{"anyt_id": f"anyt.am-1-{i}", "formula": n, "classification": "collinear", "status": "ok", "partial_occ": "False"} for i, n in enumerate(("MnTe", "RuO2", "CrSb"), 1)]
mrows.append({"anyt_id": "anyt.am-1-4", "formula": "XX", "classification": "", "status": "no_linked_structure", "partial_occ": ""})
mrows.append({"anyt_id": "anyt.am-1-5", "formula": "YY", "classification": "collinear", "status": "ok", "partial_occ": "True"})
with open(s2 / "manifest_amdb.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(mrows[0])); w.writeheader(); w.writerows(mrows)
entries, structs = [], []
for i, name in enumerate(("MnTe", "RuO2", "CrSb"), 1):
    s = Structure.from_file(tmp / "toy" / f"{name}.mcif") if False else None
    from pymatgen.io.cif import CifParser
    s = CifParser(str(tmp / "toy" / f"{name}.mcif")).parse_structures(primitive=False)[0]
    mm = [float(getattr(m, "moment", m)[2]) if hasattr(m, "moment") else float(m) for m in s.site_properties["magmom"]]
    if name == "CrSb":
        mm[0] += 0.5  # JSON disagrees with the mcif -> the cross-check must reject this entry
    entries.append({"id": f"anyt.am-1-{i}", "attributes": {"_anyterial_wave_class": "g" if name != "RuO2" else "d", "_anyterial_electronic_type": "metallic",
                    "_httk_dft_band_gap": 0.0, "_anyterial_magnetic_phase": "altermagnet", "_anyterial_classification": "collinear"},
                    "relationships": {"structures": {"data": [{"id": f"anyt.am.structures-1-{i}"}]}}})
    structs.append({"id": f"anyt.am.structures-1-{i}", "attributes": {"lattice_vectors": s.lattice.matrix.tolist(), "species_at_sites": [str(x) for x in s.species],
                    "species": [{"chemical_symbols": [str(e)], "concentration": [1.0]} for e in s.composition.elements],
                    "fractional_site_positions": s.frac_coords.tolist(), "_httk_site_moments": [[0, 0, m] for m in mm]}})
json.dump(entries, open(s2 / "entries.json", "w")); json.dump(structs, open(s2 / "structures.json", "w"))
out = run("data_pipeline/01c_standardize_downloads.py", "--config", str(tmp / "cfg.yaml"), "--source", "S2", "--in-dir", str(s2), "--manifest", str(s2 / "manifest_amdb.csv"),
          "--entries", str(s2 / "entries.json"), "--structures", str(s2 / "structures.json"))
assert "wrote 2 canonical" in out and "mcif disagrees with JSON" in out and "no_linked_structure" in out and "partial occupancy" in out, out
meta = {m["source_id"]: m for m in csv.DictReader(open(tmp / "raw_dir/S2/meta.csv"))}
assert set(meta) == {"anyt.am-1-1", "anyt.am-1-2"} and meta["anyt.am-1-2"]["wave_type"] == "d-wave" and meta["anyt.am-1-1"]["electronic_type"] == "metallic", meta
print("[PASS] S2: files matched by id (dot or underscore), metadata from JSON, JSON disagreement / partial occupancy / missing file skipped")

# ---------------------------------------------------------------- continue with the usual steps
run("data_pipeline/02_standardize_and_verify.py", "--config", str(tmp / "cfg.yaml"))
std = __import__("pandas").read_parquet(tmp / "interim_dir/standardized.parquet")
assert len(std) >= 4 and set(std.source) == {"S1", "S2"}, std[["am_id", "source"]]
assert {"wave_type", "wave_type_source"} <= set(std.columns)
print(f"[PASS] standardized S1+S2 output is accepted by step 02 ({len(std)} structures kept)")
import shutil; shutil.rmtree(tmp, ignore_errors=True)
print("ALL STANDARDIZER TESTS PASSED")
