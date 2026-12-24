#!/usr/bin/env python
"""Write a handful of textbook collinear altermagnets (+ one ferrimagnet + one plain AFM) as
.mcif files into data/manual/TOY/. Used by tests/smoke_test.py and by README step 'dry run'.
The set deliberately contains negatives so the filters of steps 02 / 03 are exercised."""
import sys
from pathlib import Path

from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/manual/TOY")
out.mkdir(parents=True, exist_ok=True)


def save(name, struct, mags):
    s = struct.copy()
    s.add_site_property("magmom", mags)
    CifWriter(s, write_magmoms=True).write_file(str(out / f"{name}.mcif"))


def nias(a, c, m, tm, x):  # NiAs-type P6_3/mmc, 4 atoms (MnTe, CrSb): g-wave altermagnet
    return Structure(Lattice.hexagonal(a, c), [tm, tm, x, x],
                     [[0, 0, 0], [0, 0, .5], [1 / 3, 2 / 3, .25], [2 / 3, 1 / 3, .75]]), [m, -m, 0, 0]


def rutile(a, c, u, tm, x):  # rutile P4_2/mnm, 6 atoms (RuO2, MnF2): d-wave altermagnet
    return Structure(Lattice.tetragonal(a, c), [tm, tm, x, x, x, x],
                     [[0, 0, 0], [.5, .5, .5], [u, u, 0], [-u, -u, 0], [.5 + u, .5 - u, .5], [.5 - u, .5 + u, .5]]), None


s, m = nias(4.14, 6.71, 4.6, "Mn", "Te"); save("MnTe", s, m)
s, m = nias(4.12, 5.47, 3.0, "Cr", "Sb"); save("CrSb", s, m)
s, _ = rutile(4.49, 3.11, 0.305, "Ru", "O"); save("RuO2", s, [1.0, -1.0, 0, 0, 0, 0])
s, _ = rutile(4.87, 3.31, 0.305, "Mn", "F"); save("MnF2", s, [4.5, -4.5, 0, 0, 0, 0])
s, _ = rutile(4.70, 3.18, 0.305, "Co", "F"); save("CoF2", s, [2.6, -2.6, 0, 0, 0, 0])
# NEGATIVE 1: rock-salt-like conventional AFM (opposite spins related by a pure translation) -> not an altermagnet
s = Structure(Lattice.cubic(4.45), ["Mn", "Mn", "O", "O"], [[0, 0, 0], [.5, .5, .5], [.5, 0, 0], [0, .5, .5]])
save("NEG_translation_AFM", s, [4.5, -4.5, 0, 0])
# NEGATIVE 2: ferromagnet (uncompensated)
s, _ = rutile(4.49, 3.11, 0.305, "Ru", "O"); save("NEG_FM", s, [1.0, 1.0, 0, 0, 0, 0])
print(f"wrote 7 toy mcifs to {out}")
