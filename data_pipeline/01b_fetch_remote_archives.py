#!/usr/bin/env python
"""Step 1b - download the raw data behind a source (Zenodo record / GitHub repo / arXiv paper).

The data of S1-S5 lives in places this project cannot know the file layout of in advance, so this
script only *downloads and unpacks*; `00_inspect_download.py` then tells you what you got and
which ingestion command applies.

Usage
  # use the locators registered for a source in configs/data_altermagnets.yaml
  python data_pipeline/01b_fetch_remote_archives.py --source S5
  python data_pipeline/01b_fetch_remote_archives.py --source S1        # arXiv paper: finds the data links inside it

  # explicit
  python data_pipeline/01b_fetch_remote_archives.py --name S3 --zenodo 21205959
  python data_pipeline/01b_fetch_remote_archives.py --name S4 --github https://github.com/<owner>/<repo>
  python data_pipeline/01b_fetch_remote_archives.py --name S1 --arxiv 2601.01617

arXiv mode downloads the paper (HTML version, else PDF), extracts every URL / Zenodo DOI from
it, prints them, and automatically downloads the Zenodo records and GitHub repos among them.
Materials Cloud / figshare / OSF links are only printed (download them in the browser).
Everything lands in  <external_dir>/<NAME>/  (default data/external/<NAME>/).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_yaml  # noqa: E402

UA = {"User-Agent": "spin-mattergen-fetch/0.1"}

# --------------------------------------------------------------------------------------
# link discovery
# --------------------------------------------------------------------------------------
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\}]+", re.I)
ZENODO_DOI_RE = re.compile(r"10\.5281/zenodo\.(\d+)", re.I)
ZENODO_URL_RE = re.compile(r"zenodo\.org/(?:records?|doi)/(?:10\.5281/zenodo\.)?(\d+)", re.I)
GITHUB_RE = re.compile(r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+)", re.I)
OTHER_HOSTS = ("materialscloud.org", "figshare.com", "osf.io", "dryad", "mendeley", "dataverse", "doi.org/10.24435")


# GitHub owners whose repos appear in arXiv's own page chrome (HTML footer, feedback widget, LaTeXML
# toolchain) and are never the paper's data.
BOILERPLATE_GITHUB_OWNERS = {"arxiv", "ar5iv", "brucemiller", "dginev"}


def html_main_text(html: str) -> str:
    """Text + hrefs of the paper body only: drops arXiv's header/footer chrome and the bibliography."""
    m = re.search(r"<article\b.*?</article>", html, re.S | re.I)
    body = m.group(0) if m else html
    body = re.sub(r"<section[^>]*ltx_bibliography.*?</section>", " ", body, flags=re.S | re.I)
    hrefs = re.findall(r'href="([^"]+)"', body)
    return re.sub(r"<[^>]+>", " ", body) + " " + " ".join(hrefs)


def extract_links(text: str) -> dict[str, list[str]]:
    """Classify the data links found in free text (paper HTML / PDF text)."""
    text = text.replace("\u00ad", "")  # soft hyphens from PDFs
    zenodo, github, other = set(), set(), set()
    for m in ZENODO_DOI_RE.finditer(text):
        zenodo.add(m.group(1))
    for m in ZENODO_URL_RE.finditer(text):
        zenodo.add(m.group(1))
    for m in GITHUB_RE.finditer(text):
        owner, repo = m.group(1), m.group(2).rstrip(".,;)")
        repo = re.sub(r"\.git$", "", repo)
        if owner.lower() in BOILERPLATE_GITHUB_OWNERS:
            continue
        github.add(f"https://github.com/{owner}/{repo}")
    for m in URL_RE.finditer(text):
        u = m.group(0).rstrip(".,;:")
        if any(h in u.lower() for h in OTHER_HOSTS):
            other.add(u)
    return {"zenodo": sorted(zenodo), "github": sorted(github), "other": sorted(other)}


def _read(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def paper_text(arxiv_id: str, arxiv_base: str) -> str:
    """HTML version first (clean text), PDF text as fallback."""
    try:
        return html_main_text(_read(f"{arxiv_base}/html/{arxiv_id}").decode("utf-8", "ignore"))
    except (urllib.error.URLError, OSError) as exc:
        print(f"  HTML version unavailable ({exc}); trying the PDF")
    pdf = _read(f"{arxiv_base}/pdf/{arxiv_id}")
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("PDF fallback needs pypdf:  pip install pypdf")
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(pdf)).pages)


# --------------------------------------------------------------------------------------
# downloaders
# --------------------------------------------------------------------------------------
def unpack_safely(archive: Path, dest: Path) -> bool:
    """Unpack .zip / .tar / .tar.gz / .tgz / .tar.bz2 / .tar.xz into dest (no path traversal)."""
    name = archive.name.lower()
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if not str((root / member).resolve()).startswith(str(root)):
                    raise RuntimeError(f"unsafe path in {archive}: {member}")
            z.extractall(dest)
        return True
    if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")  # Python >= 3.12: refuses traversal / special files
        return True
    return False


MAX_RECORD_MB = 3000.0


def fetch_zenodo(record_id: str, dest: Path, base: str = "https://zenodo.org", max_mb: float = MAX_RECORD_MB) -> None:
    print(f"[zenodo] record {record_id}")
    meta = json.loads(_read(f"{base}/api/records/{record_id}"))
    files = meta.get("files") or []
    title = (meta.get("metadata") or {}).get("title", "")
    total_mb = sum(int(f.get("size", 0)) for f in files) / 1e6
    print(f"  title: {title}\n  {len(files)} file(s), {total_mb:.1f} MB")
    if total_mb > max_mb:
        print(f"  SKIPPED: larger than {max_mb:.0f} MB (raise it with --max-zenodo-mb if this really is the data)")
        return
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        key = f.get("key") or f.get("filename")
        size = int(f.get("size", 0))
        url = (f.get("links") or {}).get("self") or f"{base}/records/{record_id}/files/{key}?download=1"
        target = dest / key
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.exists() and size and target.stat().st_size == size):
            print(f"  downloading {key} ({size/1e6:.1f} MB)")
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(target, "wb") as out:
                shutil.copyfileobj(r, out, length=1 << 20)
        else:
            print(f"  {key}: already downloaded")
        checksum = f.get("checksum", "")
        if checksum.startswith("md5:"):
            h = hashlib.md5()
            with open(target, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != checksum[4:]:
                sys.exit(f"  CHECKSUM MISMATCH for {key} - delete it and retry")
            print("  md5 ok")
        if unpack_safely(target, dest / (target.name + "_unpacked")):
            print(f"  unpacked -> {dest / (target.name + '_unpacked')}")


def fetch_github(url: str, dest: Path) -> None:
    repo = dest / url.rstrip("/").split("/")[-1]
    if repo.exists():
        print(f"[github] {url}: already cloned at {repo}")
        return
    print(f"[github] cloning {url}")
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "clone", "--depth", "1", url, str(repo)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  clone FAILED ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown error'}).")
        print("  The repository may not exist under that name or may be private - check the paper's data-availability statement.")


def fetch_from_arxiv(arxiv_id: str, dest: Path, arxiv_base: str, zenodo_base: str, max_mb: float = MAX_RECORD_MB) -> None:
    print(f"[arxiv] {arxiv_id}: reading the paper to find its data links")
    links = extract_links(paper_text(arxiv_id, arxiv_base))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"links_from_arxiv_{arxiv_id}.json").write_text(json.dumps(links, indent=2))
    print(json.dumps(links, indent=2))
    if not any(links.values()):
        print("  no data links found in the paper text: open the paper's 'Data availability' section manually.")
    for rid in links["zenodo"]:
        try:
            fetch_zenodo(rid, dest / f"zenodo_{rid}", zenodo_base, max_mb)
        except Exception as exc:  # noqa: BLE001
            print(f"  zenodo {rid} failed: {exc}")
    for url in links["github"]:
        fetch_github(url, dest)
    for url in links["other"]:
        print(f"  MANUAL DOWNLOAD needed: {url}  -> put the files into {dest}/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_altermagnets.yaml")
    ap.add_argument("--source", help="S1..S6: use the locators registered in the config")
    ap.add_argument("--name", help="folder name under external_dir (with --zenodo/--github/--arxiv)")
    ap.add_argument("--zenodo", action="append", default=[], help="Zenodo record id (the number in the DOI)")
    ap.add_argument("--github", action="append", default=[], help="GitHub repository URL")
    ap.add_argument("--arxiv", action="append", default=[], help="arXiv id, e.g. 2601.01617")
    ap.add_argument("--zenodo-base", default="https://zenodo.org")
    ap.add_argument("--max-zenodo-mb", type=float, default=MAX_RECORD_MB, help="skip Zenodo records larger than this")
    ap.add_argument("--arxiv-base", default="https://arxiv.org")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    ext = Path(cfg["paths"]["external_dir"])
    jobs = {"zenodo": list(args.zenodo), "github": list(args.github), "arxiv": list(args.arxiv)}
    name = args.name
    if args.source:
        name = args.source.upper()
        loc = cfg["sources"][name].get("locators", {})
        for k in jobs:
            jobs[k] += list(loc.get(k, []))
    if not name or not any(jobs.values()):
        sys.exit("nothing to fetch: give --source S1..S6 (with locators in the config) or --name plus --zenodo/--github/--arxiv")
    dest = ext / name
    for rid in jobs["zenodo"]:
        fetch_zenodo(str(rid), dest / f"zenodo_{rid}", args.zenodo_base, args.max_zenodo_mb)
    for url in jobs["github"]:
        fetch_github(url, dest)
    for aid in jobs["arxiv"]:
        fetch_from_arxiv(aid, dest, args.arxiv_base, args.zenodo_base, args.max_zenodo_mb)
    print(f"\ndone. Next:  python data_pipeline/00_inspect_download.py {dest}")


if __name__ == "__main__":
    main()
