#!/usr/bin/env python
"""Step 1 - fetch / ingest the altermagnet sources S1-S6 into ``data/raw/<S>/``.

Every source ends up as a folder of *magnetic CIFs* (``<id>.mcif``, one per configuration)
plus a ``meta.csv`` (am_id, source, dimensionality, wave_type, electronic_type, band_gap_ev).

Modes
  --sources s6          clone github.com/jiwon23213/altermagnet-discovery-data and build
                        mcifs from final_cifs/*.cif (+ the generated-structure tarball) and
                        magnetic_configurations.csv (AM configuration, PBE-converged moments).
                        [parser verified against the real repository layout]
  --sources s2          download .mcif files from the amdb OPTIMADE service.
                        [NOT verifiable offline - see README, fall back to --local]
  --local S1=DIR ...    ingest a folder you downloaded yourself (Zenodo / SI / GitHub) for any
                        source: every *.mcif in DIR (recursively) is copied; an optional
                        DIR/meta.csv supplies wave_type / electronic_type / band_gap_ev /
                        dimensionality per file stem.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_yaml, parse_mcif  # noqa: E402

META_FIELDS = ["am_id", "source", "dimensionality", "wave_type", "electronic_type", "band_gap_ev", "origin_file"]


def write_meta(out_dir: Path, rows: list[dict]) -> None:
    with open(out_dir / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=META_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in META_FIELDS})


# --------------------------------------------------------------------------------------
# S6 : MatAltMag generative discovery dataset (GitHub)
# --------------------------------------------------------------------------------------
def fetch_s6(cfg: dict, raw_dir: Path, ext_dir: Path) -> int:
    repo_dir = ext_dir / "altermagnet-discovery-data"
    if not repo_dir.exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", cfg["sources"]["S6"]["git_url"], str(repo_dir)], check=True)
    out_dir = raw_dir / "S6"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_csv = repo_dir / "magnetic_configurations" / "magnetic_configurations.csv"
    tarball = repo_dir / "generated_structures" / "generated_structures_51200.tar.gz"
    by_id: dict[str, list[dict]] = {}
    with open(cfg_csv) as fh:
        for row in csv.DictReader(fh):
            if row["configuration_id"] == "AM":  # AM configuration; FM / NM are not altermagnetic
                by_id.setdefault(row["structure_id"], []).append(row)

    rows, n_ok = [], 0
    tar = tarfile.open(tarball) if tarball.exists() else None
    try:
        for sid, recs in sorted(by_id.items()):
            cif_path = repo_dir / "final_cifs" / f"{sid}.cif"
            if cif_path.exists():
                text = cif_path.read_text()
            elif tar is not None:
                member = next((m for m in tar.getmembers() if Path(m.name).name == f"{sid}.cif"), None)
                if member is None:
                    print(f"[S6] {sid}: structure not found in repo - skipped")
                    continue
                text = tar.extractfile(member).read().decode()
            else:
                print(f"[S6] {sid}: no CIF available - skipped")
                continue
            tmp = out_dir / f".{sid}.tmp.cif"
            tmp.write_text(text)
            struct = Structure.from_file(str(tmp))
            tmp.unlink()

            recs = sorted(recs, key=lambda r: int(r["atom_index_1based"]))
            if len(recs) != len(struct):
                print(f"[S6] {sid}: {len(recs)} moments vs {len(struct)} sites - skipped")
                continue
            # safety: site label element must equal the CIF species at the same index
            bad = [r for r, site in zip(recs, struct) if re.sub(r"\d+$", "", r["site_label"]) != site.specie.symbol]
            if bad:
                print(f"[S6] {sid}: site order mismatch between CSV and CIF - skipped")
                continue
            mags = [float(r["pbe_converged_site_moment"]) for r in recs]
            struct.add_site_property("magmom", mags)
            path = out_dir / f"S6_{sid}.mcif"
            CifWriter(struct, write_magmoms=True).write_file(str(path))
            rows.append({"am_id": f"S6_{sid}", "source": "S6_matAltMag", "dimensionality": "3D",
                         "wave_type": "", "electronic_type": "", "band_gap_ev": "", "origin_file": f"{sid}.cif"})
            n_ok += 1
    finally:
        if tar is not None:
            tar.close()
    write_meta(out_dir, rows)
    print(f"[S6] wrote {n_ok} magnetic CIFs to {out_dir}  (the public repo only ships moments for {len(by_id)} structures)")
    return n_ok


# --------------------------------------------------------------------------------------
# S2 : Anyterial amdb (OPTIMADE) - best effort
# --------------------------------------------------------------------------------------
def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.api+json, application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def fetch_s2(cfg: dict, raw_dir: Path, base: str | None) -> int:
    base = (base or cfg["sources"]["S2"]["optimade_base"]).rstrip("/")
    out_dir = raw_dir / "S2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    url = f"{base}/v1/structures?page_limit=100&response_fields=id"
    try:
        while url:
            page = _get_json(url)
            ids += [d["id"] for d in page["data"]]
            url = (page.get("links") or {}).get("next")
            if isinstance(url, dict):
                url = url.get("href")
    except (urllib.error.URLError, KeyError, ValueError) as exc:
        print(f"[S2] could not list structures from {base}: {exc}\n"
              f"     -> download the .mcif files manually and ingest them with:  --local S2=<dir>")
        return 0
    rows, n_ok = [], 0
    for sid in ids:
        file_url = f"{base}/extensions/files/{sid}/structure.mcif"
        try:
            with urllib.request.urlopen(file_url, timeout=60) as r:
                data = r.read()
        except urllib.error.URLError as exc:
            print(f"[S2] {sid}: {exc}")
            continue
        (out_dir / f"S2_{sid}.mcif").write_bytes(data)
        rows.append({"am_id": f"S2_{sid}", "source": "S2_amdb", "dimensionality": "3D",
                     "wave_type": "", "electronic_type": "", "band_gap_ev": "", "origin_file": file_url})
        n_ok += 1
    write_meta(out_dir, rows)
    print(f"[S2] downloaded {n_ok}/{len(ids)} magnetic CIFs to {out_dir}")
    return n_ok


# --------------------------------------------------------------------------------------
# generic local ingestion (S1, S3, S4, S5 and manual S2 / S6 downloads)
# --------------------------------------------------------------------------------------
def ingest_local(source: str, src_dir: Path, raw_dir: Path, default_dim: str) -> int:
    out_dir = raw_dir / source
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_in: dict[str, dict] = {}
    meta_csv = src_dir / "meta.csv"
    if meta_csv.exists():
        with open(meta_csv) as fh:
            for row in csv.DictReader(fh):
                key = Path(row.get("file") or row.get("am_id") or "").stem
                meta_in[key] = row
    rows, n_ok = [], 0
    n_nonmag = 0
    for f in sorted(list(src_dir.rglob("*.mcif")) + list(src_dir.rglob("*.cif"))):
        if f.suffix.lower() == ".cif":  # plain .cif is accepted only if it carries site moments
            if "_atom_site_moment" not in f.read_text(errors="replace"):
                n_nonmag += 1
                continue
        try:
            parse_mcif(f)  # validate: must parse with magnetic cell preserved
        except Exception as exc:  # noqa: BLE001
            print(f"[{source}] {f.name}: unreadable ({exc}) - skipped")
            continue
        am_id = f"{source}_{f.stem}"
        shutil.copyfile(f, out_dir / f"{am_id}.mcif")
        m = meta_in.get(f.stem, {})
        rows.append({"am_id": am_id, "source": source, "dimensionality": m.get("dimensionality") or default_dim,
                     "wave_type": m.get("wave_type", ""), "electronic_type": m.get("electronic_type", ""),
                     "band_gap_ev": m.get("band_gap_ev", ""), "origin_file": str(f)})
        n_ok += 1
    write_meta(out_dir, rows)
    print(f"[{source}] ingested {n_ok} magnetic CIFs from {src_dir} -> {out_dir}"
          + (f"  ({n_nonmag} .cif files without site moments ignored)" if n_nonmag else ""))
    return n_ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    ap.add_argument("--sources", default="", help="comma list of auto-fetchable sources: s6,s2")
    ap.add_argument("--local", nargs="*", default=[], metavar="S=DIR", help="e.g. S1=/data/zhou S5=/data/cui")
    ap.add_argument("--s2-base", default=None, help="override amdb OPTIMADE base URL")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    ext_dir = Path(cfg["paths"]["external_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for s in [x.strip().lower() for x in args.sources.split(",") if x.strip()]:
        if s == "s6":
            total += fetch_s6(cfg, raw_dir, ext_dir)
        elif s == "s2":
            total += fetch_s2(cfg, raw_dir, args.s2_base)
        else:
            sys.exit(f"--sources supports only s6 and s2 (got '{s}'); use --local {s.upper()}=DIR for the others")
    for item in args.local:
        name, _, path = item.partition("=")
        name = name.strip().upper()
        if name not in cfg["sources"] or not path:
            sys.exit(f"bad --local spec '{item}' (expected S1=DIR ... S6=DIR)")
        total += ingest_local(name, Path(path), raw_dir, cfg["sources"][name]["dimensionality"])
    if total == 0:
        sys.exit("nothing ingested: pass --sources s6 and/or --local S1=DIR ...")
    print(f"done: {total} magnetic CIFs in {raw_dir}")


if __name__ == "__main__":
    main()
