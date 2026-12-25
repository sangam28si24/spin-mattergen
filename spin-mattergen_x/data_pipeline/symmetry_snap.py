"""Symmetry snapping: turn a *nearly* symmetric generated crystal into an exactly symmetric one.

A diffusion model never outputs exact angles: a hexagonal crystal comes out as (89.4, 90.7, 120.8) degrees with
a != b by a percent, atoms a few hundredths of an Angstrom off their Wyckoff positions. Such noise (a) hides the
true symmetry from tools with tight tolerances (findspingroup, FixSymmetry, StructureMatcher-free comparisons) and
(b) makes jittered copies of known crystals look "new". This module removes the noise.

How it works (in place, atom order preserved, so the spin labels travel with their atoms)
  1. spglib finds the space-group operations {R|t} of the input cell within ``symprec`` / ``angle_tol``.
  2. Lattice: the metric tensor G = L L^T is averaged over the group, G' = mean_k R_k^T G R_k. G' obeys the lattice
     constraints of the group exactly (hexagonal -> a = b and gamma = 120, alpha = beta = 90; tetragonal -> a = b, all
     90; ...). L' is its Cholesky factor.
  3. Atoms: every atom is replaced by the average of the images that the group maps onto it. Atoms on special
     positions collapse exactly onto their Wyckoff position.
  4. Verification: spglib at a tight tolerance (1e-3) must find at least as many operations.

Which group is used (``group=``)
  "parent"   (default) species only, spins ignored. This is the crystallographic symmetry, the one that relates the
             up and down sublattices of an altermagnet, and it is the group that fixes e.g. a = b for rutile-type
             RuO2 (its spin-labelled group is only orthorhombic). Spins are never passed through spglib: the atoms are
             not merged or re-ordered, so Mn(up) and Mn(down) can never be confused.
  "labelled" every (element, spin) pair is a distinct species. Strictly never maps an up atom onto a down atom, so it
             only enforces the (smaller) spin-labelled group.

Triclinic parents (space groups 1, 2) cannot host an altermagnet: the opposite-spin sublattices must be related by a
rotation / mirror / glide / screw, and P1 / P-1 contain only the identity and inversion. They are rejected. The test is
done on the *parent* group; applying it to the spin-labelled group would wrongly discard valid altermagnets whose
labelled group is lower than the parent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import spglib
from pymatgen.core import Lattice, Structure

_SYSTEMS = [(2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"), (230, "cubic")]


def crystal_system(space_group_number: int) -> str:
    for upper, name in _SYSTEMS:
        if space_group_number <= upper:
            return name
    return "unknown"


def _dataset(lattice: np.ndarray, frac: np.ndarray, numbers: np.ndarray, symprec: float, angle_tol: float):
    return spglib.get_symmetry_dataset((lattice, frac, numbers), symprec=symprec, angle_tolerance=angle_tol)


def _ops(ds) -> tuple[np.ndarray, np.ndarray]:
    rot = ds.rotations if hasattr(ds, "rotations") else ds["rotations"]
    tr = ds.translations if hasattr(ds, "translations") else ds["translations"]
    return np.asarray(rot, dtype=int), np.asarray(tr, dtype=float)


def _number(ds) -> int:
    return int(ds.number if hasattr(ds, "number") else ds["number"])


def _abc_angles(lattice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat = Lattice(lattice)
    return np.array(lat.abc), np.array(lat.angles)


@dataclass
class SnapResult:
    ok: bool
    reason: str
    structure: Structure | None = None
    spacegroup_number: int = 0
    spacegroup_symbol: str = ""
    crystal_system: str = ""
    n_ops: int = 0
    max_disp: float = float("nan")  # largest atomic move (Angstrom)
    max_length_change: float = float("nan")  # largest relative change of a, b, c
    max_angle_change: float = float("nan")  # largest change of alpha, beta, gamma (degrees)
    symprec_used: float = float("nan")  # tolerance (Angstrom) of the group that was imposed
    canonical: bool = False  # lattice parameters / coordinates were rounded to fixed decimals (see canonicalize)
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)


def _snap_at(
    structure: Structure,
    spins,
    symprec: float,
    angle_tol: float,
    group: str,
    max_disp: float,
    reject_triclinic: bool,
) -> SnapResult:
    """Symmetrise with the group found at ONE tolerance."""
    if group not in ("parent", "labelled"):
        raise ValueError("group must be 'parent' or 'labelled'")
    L = np.array(structure.lattice.matrix, dtype=float)
    X = np.array(structure.frac_coords, dtype=float) % 1.0
    Z = np.array(structure.atomic_numbers, dtype=int)
    S = np.asarray(spins, dtype=int)
    before_abc, before_ang = _abc_angles(L)
    before = {"abc": before_abc.round(6).tolist(), "angles": before_ang.round(6).tolist()}

    parent = _dataset(L, X, Z, symprec, angle_tol)
    if parent is None:
        return SnapResult(False, "spglib found no symmetry", before=before)
    sg = _number(parent)
    system = crystal_system(sg)
    sym = getattr(parent, "international", None) or (parent["international"] if isinstance(parent, dict) else "")
    if reject_triclinic and system == "triclinic":
        return SnapResult(False, f"triclinic parent (space group {sg}): altermagnetism needs a rotation/mirror/glide/screw relating the sublattices",
                          spacegroup_number=sg, spacegroup_symbol=sym, crystal_system=system, before=before)

    numbers = Z if group == "parent" else Z * 10 + S
    ds = parent if group == "parent" else _dataset(L, X, numbers, symprec, angle_tol)
    if ds is None:
        return SnapResult(False, "spglib found no symmetry of the spin-labelled structure", spacegroup_number=sg, crystal_system=system, before=before)
    rot, tr = _ops(ds)
    n_ops, n_atoms = len(rot), len(X)

    # atom permutation of every operation: x -> R x + t must land on an atom of the same species
    tol = 3.0 * symprec
    perm = np.empty((n_ops, n_atoms), dtype=int)
    for k in range(n_ops):
        y = X @ rot[k].T + tr[k]
        d = y[:, None, :] - X[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ L, axis=2)
        dist[numbers[:, None] != numbers[None, :]] = np.inf
        j = dist.argmin(axis=1)
        if dist[np.arange(n_atoms), j].max() > tol:
            return SnapResult(False, "symmetry operations do not map the atoms onto each other within tolerance", spacegroup_number=sg,
                              crystal_system=system, before=before)
        perm[k] = j
    # a permutation must be one-to-one
    if any(len(set(p)) != n_atoms for p in perm):
        return SnapResult(False, "ambiguous atom mapping (two atoms closer than the tolerance)", spacegroup_number=sg, crystal_system=system, before=before)

    # (2) lattice: average the metric tensor over the group
    G = L @ L.T
    G_sym = sum(rot[k].T @ G @ rot[k] for k in range(n_ops)) / n_ops
    L_new = np.linalg.cholesky((G_sym + G_sym.T) / 2.0)  # rows a, b, c; a along x, b in the xy plane

    # (3) atoms: average over the images mapped onto each atom
    X_new = np.zeros_like(X)
    for k in range(n_ops):
        inv_perm = np.empty(n_atoms, dtype=int)
        inv_perm[perm[k]] = np.arange(n_atoms)  # operation k maps atom inv_perm[j] onto atom j
        z = X[inv_perm] @ rot[k].T + tr[k]  # estimate of every atom's position from its preimage
        z -= np.round(z - X)  # unwrap next to the original position
        X_new += z
    X_new = (X_new / n_ops) % 1.0

    disp = X_new - X
    disp -= np.round(disp)
    max_move = float(np.linalg.norm(disp @ L_new, axis=1).max())
    after_abc, after_ang = _abc_angles(L_new)
    len_change = float(np.max(np.abs(after_abc / before_abc - 1.0)))
    ang_change = float(np.max(np.abs(after_ang - before_ang)))

    # (4) verification at a tight tolerance
    check = _dataset(L_new, X_new, numbers, 1e-3, -1.0)
    if check is None or len(_ops(check)[0]) < n_ops:
        return SnapResult(False, "symmetrised structure does not reproduce the symmetry at tight tolerance", spacegroup_number=sg,
                          crystal_system=system, n_ops=n_ops, max_disp=max_move, before=before)
    if max_move > max_disp:
        return SnapResult(False, f"snapping would move atoms by {max_move:.2f} A (> {max_disp} A): the structure is not close enough to a symmetric one",
                          spacegroup_number=sg, crystal_system=system, n_ops=n_ops, max_disp=max_move, before=before)

    out = Structure(Lattice(L_new), structure.species, X_new, site_properties=structure.site_properties)
    after = {"abc": after_abc.round(6).tolist(), "angles": after_ang.round(6).tolist()}
    return SnapResult(ok=True, reason="ok", structure=out, spacegroup_number=sg, spacegroup_symbol=sym, crystal_system=system, n_ops=n_ops,
                      max_disp=max_move, max_length_change=len_change, max_angle_change=ang_change, symprec_used=symprec, canonical=False,
                      before=before, after=after)


LADDER = (0.02, 0.05, 0.1)


def snap_structure(
    structure: Structure,
    spins,
    symprec: float = 0.1,
    angle_tol: float = 5.0,
    group: str = "parent",
    max_disp: float = 0.25,
    reject_triclinic: bool = True,
    decimals_lattice: int | None = 4,
    decimals_frac: int | None = 6,
) -> SnapResult:
    """Snap to the highest-symmetry group found within ``symprec`` (Angstrom, the maximum) and ``angle_tol`` (degrees).

    Several tolerances (0.02, 0.05, ... up to ``symprec``) are tried; the group with the most operations wins (ties: the
    smaller tolerance), because a tolerance that is too small leaves generation noise unrecognised (hexagonal -> monoclinic)
    while the displacement guard ``max_disp`` stops a too-large tolerance from distorting the structure. If the best
    group needs a move above ``max_disp`` the next best is tried. Returns a SnapResult (check ``.ok``).

    ``decimals_lattice`` / ``decimals_frac``: after snapping, lattice lengths and angles are rounded to that many decimals
    (values equal within 1e-5 are unified FIRST, so a = b stays a = b) and fractional coordinates that are rational
    (k/2, k/3, k/4, k/6, k/8, k/12, k/24) become exactly that number; the rounded structure is only used if spglib still finds the
    same symmetry at tolerance 1e-3 (``result.canonical`` tells). Use ``None`` to keep the full-precision symmetrised values.
    """
    if group not in ("parent", "labelled"):
        raise ValueError("group must be 'parent' or 'labelled'")
    L = np.array(structure.lattice.matrix, dtype=float)
    X = np.array(structure.frac_coords, dtype=float) % 1.0
    Z = np.array(structure.atomic_numbers, dtype=int)
    tols = sorted({t for t in LADDER if t < symprec} | {symprec})
    ranked = []
    for tol in tols:
        ds = _dataset(L, X, Z, tol, angle_tol)
        if ds is not None:
            ranked.append((len(_ops(ds)[0]), -tol, tol))
    if not ranked:
        return SnapResult(False, "spglib found no symmetry")
    ranked.sort(reverse=True)
    last = None
    for _, _, tol in ranked:
        res = _snap_at(structure, spins, tol, angle_tol, group, max_disp, reject_triclinic)
        if res.ok and decimals_lattice is not None:
            numbers = Z if group == "parent" else Z * 10 + np.asarray(spins, dtype=int)
            canon, ok = canonicalize(res.structure, decimals_lattice, decimals_frac if decimals_frac is not None else 8, numbers=numbers)
            if ok:
                res.structure, res.canonical = canon, True
                res.after = {"abc": [round(x, 6) for x in canon.lattice.abc], "angles": [round(x, 6) for x in canon.lattice.angles]}
        if res.ok or "triclinic" in res.reason:
            return res
        last = res
    return last


# --------------------------------------------------------------------------------------
# canonical numbers
# --------------------------------------------------------------------------------------
RATIONAL_DENOMINATORS = (1, 2, 3, 4, 6, 8, 12, 24)


def _unify(values, decimals: int, tol: float, special=()) -> np.ndarray:
    """Round, but values that are equal within ``tol`` (numerical noise such as 6.78799857 vs 6.78799847) are first replaced by
    their common mean, and values within ``tol`` of a special value (e.g. 90, 120) become exactly that value. Two quantities that
    are equal therefore always come out identical, even next to a rounding boundary."""
    v = np.array(values, dtype=float)
    for sv in special:
        v[np.abs(v - sv) < tol] = sv
    out, used = v.copy(), np.zeros(len(v), dtype=bool)
    for i in range(len(v)):
        if used[i]:
            continue
        grp = np.where(np.abs(v - v[i]) < tol)[0]
        out[grp] = v[grp].mean()
        used[grp] = True
    return np.round(out, decimals)


def _rational(x: float, tol: float = 1e-5) -> float | None:
    for q in RATIONAL_DENOMINATORS:
        p = round(x * q)
        if abs(x - p / q) < tol:
            return (p / q) % 1.0
    return None


def canonicalize(structure: Structure, decimals_lattice: int = 4, decimals_frac: int = 6, numbers=None, verify_symprec: float = 1e-3) -> tuple[Structure, bool]:
    """Fixed-precision, equality-preserving version of ``structure``.

    * a, b, c and alpha, beta, gamma are rounded to ``decimals_lattice`` after unifying equal values (and snapping angles to 60/90/120
      when within 1e-4 deg); the lattice is rebuilt from the rounded parameters, so a = b / gamma = 120 hold exactly in the file.
    * fractional coordinates that are k/2, k/3, k/4, k/6, k/8, k/12 or k/24 (within 1e-5) become exactly that value (1/3 stays 1/3,
      it is NOT cut to 0.3333); all other coordinates are rounded to ``decimals_frac``.
    Returns (structure, ok). ok is False (and the input is returned unchanged) if spglib at ``verify_symprec`` finds fewer symmetry
    operations after rounding than before.
    """
    nums = np.array(structure.atomic_numbers, dtype=int) if numbers is None else np.asarray(numbers, dtype=int)
    lat = structure.lattice
    abc = _unify(lat.abc, decimals_lattice, 1e-5)
    ang = _unify(lat.angles, decimals_lattice, 1e-4, special=(60.0, 90.0, 120.0))
    new_lat = Lattice.from_parameters(*abc, *ang)
    X = np.array(structure.frac_coords, dtype=float) % 1.0
    X_new = np.empty_like(X)
    for idx, x in np.ndenumerate(X):
        r = _rational(float(x))
        X_new[idx] = r if r is not None else round(float(x), decimals_frac) % 1.0
    before = _dataset(np.array(lat.matrix), X, nums, verify_symprec, -1.0)
    after = _dataset(np.array(new_lat.matrix), X_new, nums, verify_symprec, -1.0)
    n_before = len(_ops(before)[0]) if before is not None else 0
    n_after = len(_ops(after)[0]) if after is not None else 0
    if after is None or n_after < n_before:
        return structure, False
    return Structure(new_lat, structure.species, X_new, site_properties=structure.site_properties), True


# --------------------------------------------------------------------------------------
# conventional cell
# --------------------------------------------------------------------------------------
@dataclass
class ConventionalResult:
    ok: bool
    reason: str
    structure: Structure | None = None
    spins: np.ndarray | None = None
    spacegroup_number: int = 0
    spacegroup_symbol: str = ""
    crystal_system: str = ""
    n_input: int = 0
    n_primitive: int = 0
    n_conventional: int = 0


def to_conventional(structure: Structure, spins, symprec: float = 0.01, angle_tol: float = 1.0,
                    decimals_lattice: int | None = 4, decimals_frac: int = 6) -> ConventionalResult:
    """Standard conventional cell of the parent space group, with spins carried over.

    The cell is idealised by spglib (exact lattice metric) and may have MORE atoms than the input (centred lattices: a primitive input
    becomes a conventional cell with 2, 3 or 4 times as many atoms) or FEWER (an input that is a supercell). Spins: spglib maps every atom of
    the input and of the conventional cell onto an atom of the primitive cell; a conventional atom takes the spin of its primitive atom. That
    is only meaningful if all input atoms that share a primitive atom carry the same spin, i.e. no translation of the parent crystal flips
    spins. This holds for every verified altermagnet (a translation relating opposite spins would make it a conventional antiferromagnet);
    otherwise the conversion is refused.
    """
    Z = np.array(structure.atomic_numbers, dtype=int)
    S = np.asarray(spins, dtype=int)
    ds = _dataset(np.array(structure.lattice.matrix), np.array(structure.frac_coords) % 1.0, Z, symprec, angle_tol)
    if ds is None:
        return ConventionalResult(False, "spglib found no symmetry")
    sg = _number(ds)
    sym = getattr(ds, "international", "") or ""
    to_prim = np.asarray(ds.mapping_to_primitive)
    std_to_prim = np.asarray(ds.std_mapping_to_primitive)
    n_prim = len(set(to_prim.tolist()))
    spin_of_prim = {}
    for atom, p in enumerate(to_prim):
        if spin_of_prim.setdefault(int(p), int(S[atom])) != int(S[atom]):
            return ConventionalResult(False, "spins are not periodic with the parent lattice (a translation of the crystal flips spins): cannot carry them into the conventional cell",
                                      spacegroup_number=sg, spacegroup_symbol=sym, crystal_system=crystal_system(sg), n_input=len(Z), n_primitive=n_prim)
    spins_conv = np.array([spin_of_prim[int(p)] for p in std_to_prim], dtype=int)
    conv = Structure(Lattice(np.array(ds.std_lattice)), [int(z) for z in ds.std_types], np.array(ds.std_positions) % 1.0)
    if decimals_lattice is not None:
        conv, _ = canonicalize(conv, decimals_lattice, decimals_frac)
    return ConventionalResult(True, "ok", conv, spins_conv, sg, sym, crystal_system(sg), len(Z), n_prim, len(conv))
