#!/usr/bin/env python
"""Offline test of data_pipeline/01b (Zenodo + arXiv link discovery), 00_inspect and the ingest step,
against a tiny local HTTP server that imitates the Zenodo API and an arXiv HTML page.
Run from the repository root:  python tests/test_fetchers.py"""
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

# --- fake payload: a zip with 2 magnetic CIFs + 1 plain CIF + a CSV
tmp = Path(tempfile.mkdtemp(prefix="fetch_test_"))
subprocess.run([sys.executable, "tests/make_toy_sources.py", str(tmp / "toy")], cwd=ROOT, check=True, capture_output=True)
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    for name in ("MnTe", "RuO2"):
        z.write(tmp / "toy" / f"{name}.mcif", f"dataset/{name}.cif")  # magnetic content, plain .cif name
    plain = Structure(Lattice.cubic(4), ["Na", "Cl"], [[0, 0, 0], [.5, .5, .5]])
    z.writestr("dataset/plain_NaCl.cif", str(CifWriter(plain)))
    z.writestr("dataset/table.csv", "id,gap\nMnTe,1.2\n")
PAYLOAD = buf.getvalue()
HTML = ("<html><body><header><a href='https://github.com/arXiv/html_feedback'>feedback</a></header>"
        "<article class='ltx_document'>Data availability: DOI 10.5281/zenodo.123, code at https://github.com/nobody/does-not-exist-xyz. "
        "Also https://archive.materialscloud.org/records/abcd-1234."
        "<section class='ltx_bibliography'>[7] cited software https://doi.org/10.5281/zenodo.999999</section></article>"
        "<footer>Powered by <a href='https://github.com/brucemiller/LaTeXML'>LaTeXML</a></footer></body></html>").encode()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        port = self.server.server_address[1]
        if self.path == "/api/records/123":
            body = json.dumps({"metadata": {"title": "fake"}, "files": [{
                "key": "data.zip", "size": len(PAYLOAD), "checksum": "md5:" + hashlib.md5(PAYLOAD).hexdigest(),
                "links": {"self": f"http://127.0.0.1:{port}/files/data.zip"}}]}).encode()
        elif self.path == "/files/data.zip":
            body = PAYLOAD
        elif self.path == "/html/2601.00001":
            body = HTML
        else:
            self.send_error(404); return
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"

# 1) link classification on PDF-style text (soft hyphen, trailing punctuation, URL form of the DOI)
import importlib.util
spec = importlib.util.spec_from_file_location("f01b", ROOT / "data_pipeline" / "01b_fetch_remote_archives.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
links = m.extract_links("see https://doi.org/10.5281/zenodo.19109715. and zenodo.org/records/21205959, code: https://github.com/Foo/bar.git; "
                        "data https://archive.materialscloud.org/records/x1.")
assert links["zenodo"] == ["19109715", "21205959"], links
assert links["github"] == ["https://github.com/Foo/bar"], links
assert links["other"] and "materialscloud" in links["other"][0], links
print("[PASS] link extraction")

# 2) config pointing external_dir into tmp
cfg = (ROOT / "configs/data_altermagnets.yaml").read_text()
for k in ("raw_dir", "external_dir", "interim_dir", "processed_dir", "cache_dir"):
    import re
    cfg = re.sub(rf"({k}: )\S+", rf"\g<1>{tmp}/{k}", cfg)
(tmp / "cfg.yaml").write_text(cfg)

def run(*a, ok=True):
    r = subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True)
    if ok and r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit("FAILED " + " ".join(a))
    return r.stdout + r.stderr

# 3) zenodo download + md5 + unpack, then arXiv discovery (zenodo record found inside the 'paper')
out = run("data_pipeline/01b_fetch_remote_archives.py", "--config", str(tmp / "cfg.yaml"), "--name", "S5", "--zenodo", "123", "--zenodo-base", base)
assert "md5 ok" in out and "unpacked" in out, out
out = run("data_pipeline/01b_fetch_remote_archives.py", "--config", str(tmp / "cfg.yaml"), "--name", "S1", "--arxiv", "2601.00001",
          "--arxiv-base", base, "--zenodo-base", base)
assert "MANUAL DOWNLOAD needed: https://archive.materialscloud.org/records/abcd-1234" in out, out
assert "clone FAILED" in out and "may not exist" in out, out   # the fake github repo is reported, not fatal
assert "html_feedback" not in out and "LaTeXML" not in out, out   # arXiv page chrome is NOT treated as data
assert "999999" not in out, out                                    # works cited in the bibliography are ignored
assert (tmp / "external_dir/S1/zenodo_123/data.zip_unpacked/dataset/MnTe.cif").exists()
print("[PASS] zenodo download/md5/unpack, arXiv link discovery, bad GitHub link reported gracefully")

# 4) inspect + ingest (plain .cif with moments accepted, plain NaCl ignored)
rep = run("data_pipeline/00_inspect_download.py", str(tmp / "external_dir/S5"), "--label", "S5")
assert "with site moments: 2" in rep and "--local S5=" in rep, rep
out = run("data_pipeline/01_fetch_sources.py", "--config", str(tmp / "cfg.yaml"), "--local", f"S5={tmp}/external_dir/S5")
assert "ingested 2 magnetic CIFs" in out and "1 .cif files without site moments ignored" in out, out
print("[PASS] inspect recommends the right route; ingest keeps 2 magnetic CIFs and ignores the plain CIF")

# 5) path-traversal archive is refused
bad = io.BytesIO()
with zipfile.ZipFile(bad, "w") as z: z.writestr("../evil.txt", "x")
(tmp / "bad.zip").write_bytes(bad.getvalue())
try:
    m.unpack_safely(tmp / "bad.zip", tmp / "bad_out"); raise SystemExit("traversal not blocked")
except RuntimeError:
    print("[PASS] unsafe archive paths refused")
srv.shutdown()
import shutil; shutil.rmtree(tmp, ignore_errors=True)
print("ALL FETCHER TESTS PASSED")
