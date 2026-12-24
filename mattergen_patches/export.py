"""Convert a sampled MatterGen batch (with ``spin_types``) into pymatgen structures + spin labels."""

from __future__ import annotations

import numpy as np
from pymatgen.core import Lattice, Structure

from mattergen.common.utils.data_utils import lattice_matrix_to_params_torch
from mattergen_patches.chemgraph_spin import SPIN_MASK, SPIN_NONMAG


def batch_to_structures(mean) -> list[tuple[Structure, np.ndarray, int]]:
    """Returns one ``(structure, spin_types, n_masked_sites)`` per crystal in the batch.

    ``spin_types`` has values in {0,1,2}; any residual [MASK] site (should not happen, the model
    assigns it probability 0) is reset to 0 (non-magnetic) and counted in ``n_masked_sites``.
    """
    lengths, angles = lattice_matrix_to_params_torch(mean["cell"])
    out, offset = [], 0
    for b, n in enumerate(mean["num_atoms"].tolist()):
        Z = mean["atomic_numbers"][offset : offset + n].cpu().numpy()
        frac = mean["pos"][offset : offset + n].cpu().numpy() % 1.0
        spin = mean["spin_types"][offset : offset + n].cpu().numpy().astype(int)
        offset += n
        masked = spin == SPIN_MASK
        spin = np.where(masked, SPIN_NONMAG, spin)
        lat = Lattice.from_parameters(*lengths[b].tolist(), *angles[b].tolist())
        out.append((Structure(lat, Z.tolist(), frac, coords_are_cartesian=False), spin, int(masked.sum())))
    return out
