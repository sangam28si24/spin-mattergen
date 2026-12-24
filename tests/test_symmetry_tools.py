#!/usr/bin/env python
"""Tests for symmetry snapping (data_pipeline/symmetry_snap.py, evaluation/02), the symmetry-constrained relaxation
(evaluation/02b, with a Lennard-Jones stand-in potential so no download is needed) and the novelty check (evaluation/05).
Run from the repository root:  python tests/test_symmetry_tools.py"""
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
from common import analyze_spin_group, write_mcif  # noqa: E402
from symmetry_snap import snap_structure  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="sym_test_"))
mnte = Structure(Lattice.hexagonal(4.14, 6.71), ["Mn", "Mn", "Te", "Te"], [[0, 0, 0], [0, 0, .5], [1 / 3, 2 / 3, .25], [2 / 3, 1 / 3, .75]])
spin_mnte = [1, 2, 0, 0]
ruo2 = Structure(Lattice.tetragonal(4.49, 3.11), ["Ru", "Ru", "O", "O", "O", "O"], [[0, 0, 0], [.5, .5, .5], [.305, .305, 0], [-.305, -.305, 0], [.805, .195, .5], [.195, .805, .5]])
spin_ruo2 = [1, 2, 0, 0, 0, 0]


def jitter(s, seed, pos=0.01, strain=0.004):
    rng = np.random.default_rng(seed)
    L = s.lattice.matrix @ (np.eye(3) + rng.normal(0, strain, (3, 3)))
    X = s.frac_coords + rng.normal(0, pos / s.lattice.abc[0], s.frac_coords.shape)
    return Structure(Lattice(L), s.species, X)


# 1) snapping reaches the exact metric for realistic generation noise (angles ~0.3-0.5 degrees, lengths ~0.3%)
for name, s, spin, system, ang in (("MnTe", mnte, spin_mnte, "hexagonal", [90.0, 90.0, 120.0]), ("RuO2", ruo2, spin_ruo2, "tetragonal", [90.0, 90.0, 90.0])):
    good = 0
    for seed in range(20):
        r = snap_structure(jitter(s, seed), spin)
        if r.ok and r.crystal_system == system and np.allclose(r.after["angles"], ang, atol=1e-3) and abs(r.after["abc"][0] - r.after["abc"][1]) < 1e-3:
            good += 1
            assert [str(x) for x in r.structure.species] == [str(x) for x in s.species]  # atom order unchanged -> spins stay attached
    assert good >= (19 if name == "MnTe" else 16), f"{name}: only {good}/20 snapped to the ideal metric"
    print(f"[PASS] snapping: noisy {name} -> exact {system} metric ({good}/20 seeds), atom order preserved")

# 2) a snapped structure is recognised at a tight tolerance, and stays an altermagnet
r = snap_structure(jitter(mnte, 3), spin_mnte)
assert SpacegroupAnalyzer(r.structure, symprec=1e-4).get_space_group_number() == 194
write_mcif(r.structure, spin_mnte, tmp / "snapped_mnte.mcif")
assert analyze_spin_group(tmp / "snapped_mnte.mcif", space_tol=1e-3)["is_altermagnet"]
print("[PASS] snapped MnTe is space group 194 at 1e-4 and an altermagnet at tolerance 1e-3")

# 3) triclinic parents are rejected; atoms too far from any symmetric arrangement are not forced into one
rng = np.random.default_rng(1)
tri = Structure(Lattice.from_parameters(4.1, 5.3, 6.2, 83, 97, 101), ["Mn", "Mn", "Te", "Te"], rng.random((4, 3)))
res = snap_structure(tri, [1, 2, 0, 0])
assert (not res.ok) and "triclinic" in res.reason, res
bad = Structure(mnte.lattice, mnte.species, mnte.frac_coords + np.random.default_rng(5).normal(0, 0.4 / 4.14, (4, 3)))
res = snap_structure(bad, spin_mnte)
assert (not res.ok) or res.crystal_system != "hexagonal"
print("[PASS] triclinic parent rejected; a badly distorted structure is not forced into the hexagonal group")

# 4) the labelled mode never relates up and down atoms
r1 = snap_structure(jitter(ruo2, 2), spin_ruo2, group="labelled")
r2 = snap_structure(jitter(ruo2, 2), spin_ruo2, group="parent")
assert r1.ok and r2.ok and r2.n_ops >= r1.n_ops
print(f"[PASS] labelled group has {r1.n_ops} operations, parent group {r2.n_ops}")

# 5) evaluation/02 with snapping on noisy structures + 02b constrained relaxation with a stand-in potential
gen = tmp / "gen"
gen.mkdir()
for i in range(4):
    write_mcif(jitter(mnte, 10 + i), spin_mnte, gen / f"noisy_mnte_{i}.mcif")
write_mcif(jitter(ruo2, 7), spin_ruo2, gen / "noisy_ruo2.mcif")
write_mcif(tri, [1, 2, 0, 0], gen / "triclinic.mcif")


def run(*a):
    p = subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit("FAILED " + " ".join(a))
    return p.stdout


out = run("evaluation/02_filter_and_verify_ssg.py", "--mcif-dir", str(gen), "--out-dir", str(tmp / "ver"), "--also-unsnapped")
assert "triclinic parent" in out and "spin-space-group altermagnet : 5" in out, out
rows = list(csv.DictReader(open(tmp / "ver/candidates.csv")))
assert all(r["angles_after"] in ("[90.0, 90.0, 120.0]", "[90.0, 90.0, 90.0]") for r in rows if r["snapped"] == "True"), [r["angles_after"] for r in rows]
assert next(r for r in rows if r["sample"] == "triclinic")["triclinic_rejected"] == "True"
print("[PASS] evaluation/02: 5 noisy altermagnets snapped to exact angles and verified, the triclinic one rejected")

out = run("evaluation/02b_mlip_relax.py", "--passed-dir", str(tmp / "ver/passed"), "--out-dir", str(tmp / "rx"), "--model", "test-lj", "--steps", "40", "--max-structures", "2", "--keep-unconverged")
rr = list(csv.DictReader(open(tmp / "rx/relaxation.csv")))
assert all(r["symmetry_kept"] == "True" and r["error"] == "" for r in rr), rr
assert all(re.match(r"\[90.0, 90.0, (120.0|90.0)\]", r["angles_after"]) for r in rr), [r["angles_after"] for r in rr]
assert all(abs(eval(r["abc_after"])[0] - eval(r["abc_after"])[1]) < 1e-4 for r in rr)
print("[PASS] evaluation/02b: constrained relaxation keeps the space group, exact angles and a = b while the cell relaxes")

# 6) novelty: a jittered copy of a training structure is recognised, a new crystal is not, duplicates are found
toy = tmp / "toy"
run("tests/make_toy_sources.py", str(toy))
cfg = (ROOT / "configs/data_altermagnets.yaml").read_text()
for k in ("raw_dir", "external_dir", "interim_dir", "processed_dir", "cache_dir"):
    cfg = re.sub(rf"({k}: )\S+", rf"\g<1>{tmp}/{k}", cfg)
(tmp / "cfg.yaml").write_text(cfg)
for step in ("data_pipeline/01_fetch_sources.py --local S3=" + str(toy), "data_pipeline/02_standardize_and_verify.py", "data_pipeline/03_deduplicate_and_split.py", "data_pipeline/04_build_mattergen_cache.py"):
    a = step.split()
    run(a[0], "--config", str(tmp / "cfg.yaml"), *a[1:])
cand = tmp / "cand"
cand.mkdir()
write_mcif(jitter(mnte, 21, 0.015, 0.007), spin_mnte, cand / "jittered_mnte.mcif")      # = training MnTe with noise
csnbr3 = Structure(Lattice.hexagonal(7.54, 6.29), ["Cs", "Cs", "Ni", "Ni", "Br", "Br", "Br", "Br", "Br", "Br"],
                   [[1 / 3, 2 / 3, .25], [2 / 3, 1 / 3, .75], [0, 0, 0], [0, 0, .5], [.17, .83, .25], [.83, .17, .75], [.17, .34, .25], [.83, .66, .75], [.66, .83, .25], [.34, .17, .75]])
write_mcif(csnbr3, [0, 0, 1, 2, 0, 0, 0, 0, 0, 0], cand / "new_a.mcif")
write_mcif(jitter(csnbr3, 4, 0.01, 0.004), [0, 0, 1, 2, 0, 0, 0, 0, 0, 0], cand / "new_b.mcif")  # jittered duplicate of new_a
ref = tmp / "ref"
ref.mkdir()
write_mcif(ruo2, spin_ruo2, ref / "known_ruo2.mcif")
write_mcif(jitter(ruo2, 9, 0.01, 0.005), spin_ruo2, cand / "jittered_ruo2.mcif")  # matches the reference folder
out = run("evaluation/05_novelty_check.py", "--mcif-dir", str(cand), "--cache-dir", str(tmp / "cache_dir"), "--reference-dir", str(ref), "--out-dir", str(tmp / "nov"))
nov = {r["sample"]: r for r in csv.DictReader(open(tmp / "nov/novelty.csv"))}
assert nov["jittered_mnte"]["known_structure"] == "True" and nov["jittered_mnte"]["matches_training"], nov["jittered_mnte"]
assert nov["jittered_ruo2"]["known_structure"] == "True", nov["jittered_ruo2"]
assert nov["new_a"]["known_structure"] == "False" and nov["new_a"]["novel"] == "True", nov["new_a"]
assert nov["new_b"]["duplicate_of_generated"] == "new_a" and nov["new_b"]["novel"] == "False", nov["new_b"]
assert sorted(p.name for p in (tmp / "nov/novel").glob("*.mcif")) == ["new_a.mcif"]
print("[PASS] evaluation/05: jittered copies of training / reference crystals are caught, a new crystal is kept, its jittered duplicate is dropped")

# 7) canonical numbers: equal values are written identically, lengths/angles have 4 decimals, rational coordinates stay exact
from symmetry_snap import _unify, canonicalize, to_conventional  # noqa: E402
user_example = Structure(Lattice.from_parameters(6.78799857, 6.78799847, 10.9, 89.9999, 90.0003, 120.0004), ["Mn", "Mn", "Te", "Te"],
                         [[0, 0, 0], [0, 0, .5], [0.33333, 0.66667, 0.25], [0.66666, 0.33334, 0.75]])
r = snap_structure(user_example, spin_mnte)
assert r.ok and r.canonical
write_mcif(r.structure, spin_mnte, tmp / "canon.mcif")
txt = dict(l.split(None, 1) for l in (tmp / "canon.mcif").read_text().splitlines() if l.startswith(("_cell_length", "_cell_angle")))
assert txt["_cell_length_a"].strip() == txt["_cell_length_b"].strip() == "6.78800000", txt
assert txt["_cell_angle_alpha"].strip() == txt["_cell_angle_beta"].strip() == "90.00000000" and txt["_cell_angle_gamma"].strip() == "120.00000000", txt
assert abs(r.structure.frac_coords[2][0] - 1 / 3) < 1e-12 and abs(r.structure.frac_coords[2][1] - 2 / 3) < 1e-12   # 1/3 and 2/3, not 0.3333 / 0.6667
assert list(_unify([6.78795000001, 6.78794999999, 10.9], 4, 1e-5)) == [6.788, 6.788, 10.9]                          # equal values never split at a rounding boundary
raw = snap_structure(user_example, spin_mnte, decimals_lattice=None)
assert raw.ok and not raw.canonical and abs(raw.structure.lattice.a - raw.structure.lattice.b) < 1e-9 and raw.structure.lattice.a != 6.788   # equal only up to float noise without rounding
print("[PASS] canonical numbers: a = b = 6.78800000 in the file (input 6.78799857 / 6.78799847), 90/90/120 exact, 1/3 and 2/3 kept exact; --no-round keeps full precision")

# the files written by evaluation/02 and 02b carry the same canonical numbers
for folder in ((tmp / "ver" / "passed").glob("noisy_mnte_*.mcif"), (tmp / "rx" / "relaxed").glob("noisy_mnte_*.mcif")):
    seen = 0
    for f in folder:
        d = dict(l.split(None, 1) for l in f.read_text().splitlines() if l.startswith(("_cell_length", "_cell_angle")))
        assert d["_cell_length_a"].strip() == d["_cell_length_b"].strip() and re.fullmatch(r"\d+\.\d{4}0000", d["_cell_length_a"].strip()), d
        assert d["_cell_angle_gamma"].strip() == "120.00000000", d
        seen += 1
    assert seen
print("[PASS] evaluation/02 and 02b write lengths with 4 decimals, a = b identical, gamma exactly 120")

# 8) conventional cells: centred cell grows, supercell shrinks, spins carried, both copies kept
conv_bct = Structure(Lattice.tetragonal(4.5, 7.0), ["Mn"] * 4 + ["O"] * 4, [[0, 0, 0], [.5, .5, .5], [.5, 0, .25], [0, .5, .75], [0, 0, .3], [.5, .5, .8], [.5, 0, .55], [0, .5, .05]],
                   site_properties={"spin": [1, 1, 2, 2, 0, 0, 0, 0]})
prim = conv_bct.get_primitive_structure()
cr = to_conventional(prim, prim.site_properties["spin"])
assert cr.ok and cr.n_primitive == 4 and cr.n_conventional == 8 and sorted(cr.spins.tolist()) == [0, 0, 0, 0, 1, 1, 2, 2]
assert np.allclose(cr.structure.lattice.angles, 90) and abs(cr.structure.lattice.a - cr.structure.lattice.b) == 0
sup_bct = conv_bct * (2, 1, 1)
assert not to_conventional(sup_bct, [1, 2] * 8).ok       # a translation flips spins -> refused
ruo2_s = Structure(ruo2.lattice, ruo2.species, ruo2.frac_coords, site_properties={"spin": spin_ruo2})
sup = ruo2_s * (2, 1, 1)
write_mcif(sup, sup.site_properties["spin"], tmp / "sup" / "ruo2_super.mcif") if (tmp / "sup").mkdir(exist_ok=True) is None else None
out = run("evaluation/06_to_conventional.py", "--in-dir", str(tmp / "sup"), "--out-dir", str(tmp / "cells"))
cv = list(csv.DictReader(open(tmp / "cells/conversion.csv")))[0]
assert cv["n_atoms_input"] == "12" and cv["n_atoms_primitive"] == "6" and cv["n_atoms_conventional"] == "6" and cv["input_is_primitive"] == "False", cv
assert cv["ok"] == "True" and cv["conventional_is_altermagnet"] == "True" and cv["same_wave_type"] == "True", cv
assert (tmp / "cells/primitive/ruo2_super.mcif").exists() and (tmp / "cells/conventional/ruo2_super.mcif").exists()
print("[PASS] conventional cells: centred primitive 4 -> 8 atoms, 12-atom supercell -> 6 atoms, spins carried, still an altermagnet, both copies kept, flipped-translation spins refused")

import shutil
shutil.rmtree(tmp, ignore_errors=True)
print("ALL SYMMETRY-TOOL TESTS PASSED")
