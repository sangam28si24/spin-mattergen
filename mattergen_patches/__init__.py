"""Spin-augmented MatterGen patches.

Importing this package applies the (idempotent) runtime patch that teaches MatterGen's
``ChemGraph`` about the per-site ``spin_types`` field. Every Hydra ``_target_`` in the
fine-tuned model config points inside this package, so the patch is applied automatically
in training, sampling and evaluation processes.
"""

from mattergen_patches.chemgraph_spin import (  # noqa: F401
    SPIN_DOWN,
    SPIN_MASK,
    SPIN_NONMAG,
    SPIN_UP,
    SpinCrystalDataset,
    apply_chemgraph_patch,
    flip_spins,
)

apply_chemgraph_patch()
