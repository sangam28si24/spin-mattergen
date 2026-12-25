"""Shared helpers for the data pipeline (imported by the numbered scripts in this folder).

Scripts are run as ``python data_pipeline/0X_*.py`` so this folder is ``sys.path[0]`` and
``import common`` works without installing anything.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser, CifWriter

warnings.filterwarnings("ignore", message=".*No magnetic symmetry detected.*")

SPIN_NONMAG, SPIN_UP, SPIN_DOWN = 0, 1, 2
SPIN_THRESHOLD_MUB = 0.3  # |m| <= 0.3 mu_B -> non-magnetic
IDEAL_MOMENT_MUB = 3.0  # moment written for s=1 / s=2 when exporting .mcif / MAGMOM


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
def parse_mcif_quiet(path: str | Path) -> Structure:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return CifParser(str(path)).parse_structures(primitive=False)[0]


def parse_mcif(path: str | Path) -> Structure:
    """Parse a (m)CIF keeping the *magnetic* cell (``primitive=False``).

    ``primitive=True`` would collapse q != 0 magnetic supercells into the crystallographic
    cell and destroy the spin ordering.
    """
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  # pymatgen prints notices
        return CifParser(str(path)).parse_structures(primitive=False)[0]


def magmom_vectors(structure: Structure) -> np.ndarray:
    """(N, 3) array of site moment vectors from the ``magmom`` site property.

    Handles pymatgen ``Magmom`` objects, scalars (taken along z) and 3-vectors.
    """
    if "magmom" not in structure.site_properties:
        raise ValueError("structure carries no 'magmom' site property")
    out = []
    for mm in structure.site_properties["magmom"]:
        if hasattr(mm, "moment"):  # pymatgen Magmom
            vec = np.asarray(mm.moment, dtype=float)
        else:
            arr = np.asarray(mm, dtype=float)
            vec = np.array([0.0, 0.0, float(arr)]) if arr.ndim == 0 else arr.astype(float)
        if vec.shape != (3,):
            raise ValueError(f"unexpected moment shape {vec.shape}")
        out.append(vec)
    return np.vstack(out)


# --------------------------------------------------------------------------------------
# Neel-axis projection + spin discretisation
# --------------------------------------------------------------------------------------
def neel_axis_projection(vectors: np.ndarray) -> np.ndarray:
    """Project moment vectors onto the principal Neel axis.

    n = leading eigenvector of sum_i m_i (x) m_i ;  m_i <- m_i . n.
    The eigenvector sign is arbitrary, so it is fixed such that the site with the largest
    |m| gets a positive projection (ties -> lowest index). The global flip is physically
    irrelevant (time reversal) and this makes the labelling reproducible.
    """
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape[0] == 0 or np.allclose(vectors, 0.0):
        return np.zeros(vectors.shape[0])
    cov = vectors.T @ vectors  # sum_i m_i (x) m_i
    eigvals, eigvecs = np.linalg.eigh(cov)
    n = eigvecs[:, int(np.argmax(eigvals))]
    m = vectors @ n
    lead = int(np.argmax(np.abs(m)))
    if m[lead] < 0:
        m = -m
    return m


def collinearity_ratio(vectors: np.ndarray, tau: float = SPIN_THRESHOLD_MUB) -> float:
    """lambda_2 / lambda_1 of sum_i m_i (x) m_i over the magnetic sites (|m| > tau).

    0 for perfectly collinear moments; > 0 when moments point in different directions
    (e.g. 120-degree structures give ~1). Used to reject non-collinear entries, which a single-axis
    Neel projection would otherwise silently mislabel.
    """
    vectors = np.asarray(vectors, dtype=float)
    m = vectors[np.linalg.norm(vectors, axis=1) > tau]
    if len(m) < 2:
        return 0.0
    w = np.linalg.eigvalsh(m.T @ m)  # ascending
    return float(w[-2] / w[-1]) if w[-1] > 0 else 0.0


def discretize_spins(m: np.ndarray, tau: float = SPIN_THRESHOLD_MUB) -> np.ndarray:
    """m > +tau -> 1 (up);  m < -tau -> 2 (down);  |m| <= tau -> 0 (non-magnetic)."""
    s = np.zeros(len(m), dtype=np.int64)
    s[m > tau] = SPIN_UP
    s[m < -tau] = SPIN_DOWN
    return s


def load_cache_rows(cache: str | Path, splits=("train", "val", "test")) -> list[dict]:
    """Rebuild every structure of a MatterGen cache: dicts with split, id, s (pymatgen Structure), spin, sg (space group
    number of the structure ignoring spin, symprec 0.05)."""
    from pymatgen.core import Lattice
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    cache = Path(cache)
    rows = []
    for split in splits:
        d = {k: np.load(cache / split / f"{k}.npy") for k in ("pos", "cell", "atomic_numbers", "num_atoms", "structure_id", "spin_types")}
        off = 0
        for i, n in enumerate(d["num_atoms"]):
            sl = slice(off, off + int(n))
            off += int(n)
            s = Structure(Lattice(d["cell"][i]), d["atomic_numbers"][sl].tolist(), d["pos"][sl])
            try:
                sg = SpacegroupAnalyzer(s, symprec=0.05, angle_tolerance=5).get_space_group_number()
            except Exception:  # noqa: BLE001
                sg = -1
            rows.append({"split": split, "id": str(d["structure_id"][i]), "s": s, "spin": d["spin_types"][sl].copy(), "sg": sg})
    return rows


def as_matrix(x) -> np.ndarray:
    """Parquet returns nested list columns as object arrays of arrays; convert to a float matrix."""
    return np.stack([np.asarray(r, dtype=float) for r in x])


def spin_types_to_magmoms(spin_types: Sequence[int], moment: float = IDEAL_MOMENT_MUB) -> list[float]:
    lut = {SPIN_NONMAG: 0.0, SPIN_UP: +moment, SPIN_DOWN: -moment}
    return [lut[int(s)] for s in spin_types]


def with_spin_magmoms(structure: Structure, spin_types: Sequence[int]) -> Structure:
    """Copy of ``structure`` whose ``magmom`` site property is the idealised +-3 / 0 moments."""
    s = structure.copy()
    s.remove_site_property("magmom") if "magmom" in s.site_properties else None
    s.add_site_property("magmom", spin_types_to_magmoms(spin_types))
    return s


def write_mcif(structure: Structure, spin_types: Sequence[int], path: str | Path) -> None:
    CifWriter(with_spin_magmoms(structure, spin_types), write_magmoms=True).write_file(str(path))


def compensation_ok(atomic_numbers: Sequence[int], spin_types: Sequence[int]) -> tuple[bool, str]:
    """Sublattice compensation: count(Z, s=1) == count(Z, s=2) for every element Z, at least
    one magnetic site, and at least one non-magnetic (s=0) site."""
    Z = np.asarray(atomic_numbers)
    s = np.asarray(spin_types)
    if not np.any(s != SPIN_NONMAG):
        return False, "no magnetic site"
    if not np.any(s == SPIN_NONMAG):
        return False, "no non-magnetic (s=0) spacer/ligand site"
    for z in np.unique(Z):
        up = int(np.sum((Z == z) & (s == SPIN_UP)))
        dn = int(np.sum((Z == z) & (s == SPIN_DOWN)))
        if up != dn:
            return False, f"Z={int(z)}: {up} up vs {dn} down"
    return True, "ok"


# --------------------------------------------------------------------------------------
# findspingroup (spin space group) wrapper
# --------------------------------------------------------------------------------------
def analyze_spin_group(mcif_path: str | Path, space_tol: float = 0.02) -> dict[str, Any]:
    """Run ``findspingroup.find_spin_group_basic`` and normalise the fields we use.

    NOTE: the installed findspingroup reports ``magnetic_phase == 'AFM(Altermagnet)'`` (not
    the string 'altermagnetic'), so altermagnet detection is a substring test on 'altermagnet'.
    ``spin_space_group`` is a label built from the parent-space-group symbol ('acc_symbol') and
    the magnetic-space-group symbol ('msg_symbol'); the basic API has no single SSG string.
    """
    from findspingroup import find_spin_group_basic

    res = find_spin_group_basic(str(mcif_path), space_tol=space_tol)
    phase = str(res.get("magnetic_phase", ""))
    texture = res.get("spin_texture_config_no_soc") or {}
    wave = texture.get("spin_texture_type") if isinstance(texture, dict) else None
    return {
        "is_altermagnet": "altermagnet" in phase.lower() or "altermagnet" in str(res.get("is_alter", "")).lower(),
        "magnetic_phase": phase,
        "conf": str(res.get("conf", "")),
        "wave_type": wave if wave in ("d-wave", "g-wave", "i-wave") else (wave or "unknown"),
        "space_group_number": int(res["space_group_number"]),
        "space_group_symbol": str(res.get("space_group_symbol", "")),
        "spin_space_group": f"{res.get('acc_symbol', '')}|{res.get('msg_symbol', '')}",
        "msg_symbol": str(res.get("msg_symbol", "")),
        "net_moment": float(res.get("net_moment", float("nan"))),
    }
