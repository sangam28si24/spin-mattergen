"""ChemGraph extension carrying ``spin_types`` + the Z2 (time-reversal) flip augmentation.

Spin label convention (one integer per atom site)
    0 : non-magnetic          (|m| <= 0.3 mu_B)
    1 : spin-up               (m > +0.3 mu_B)
    2 : spin-down             (m < -0.3 mu_B)
    3 : [MASK]                (absorbing state of the discrete D3PM diffusion; never in data)

How ``spin_types`` travels through MatterGen
    * ``ChemGraph`` is a PyTorch-Geometric ``Data`` object that accepts arbitrary extra
      tensors as keyword arguments, so ``spin_types`` is stored and batched
      (``Batch.from_data_list``) exactly like ``atomic_numbers``: concatenated along dim 0.
    * MatterGen's diffusion library asks the batch which graph each row of a corrupted field
      belongs to via ``ChemGraph.get_batch_idx(field_name)``. Upstream only knows ``pos`` and
      ``atomic_numbers`` and raises ``NotImplementedError`` for anything else, so
      ``apply_chemgraph_patch`` adds ``spin_types`` as a per-node field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing
import torch
import torch_geometric.data as pyg_data

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.data.dataset import CORE_STRUCTURE_FILE_NAMES, CrystalDataset
from mattergen.common.data.transform import Transform
from mattergen_patches.magnetic_elements import MAGNETIC_ELEMENTS

SPIN_NONMAG = 0
SPIN_UP = 1
SPIN_DOWN = 2
SPIN_MASK = 3

SPIN_FILE_NAME = "spin_types.npy"


# --------------------------------------------------------------------------------------
# ChemGraph patch
# --------------------------------------------------------------------------------------
def apply_chemgraph_patch() -> None:
    """Make ``ChemGraph.get_batch_idx`` aware of ``spin_types`` (idempotent)."""
    if getattr(ChemGraph, "_spin_types_patched", False):
        return
    original = ChemGraph.get_batch_idx

    def get_batch_idx(self, field_name: str):
        if field_name == "spin_types":
            assert isinstance(self, pyg_data.Batch)
            return self.batch  # per-node attribute, same as atomic_numbers
        return original(self, field_name)

    ChemGraph.get_batch_idx = get_batch_idx  # type: ignore[method-assign]
    ChemGraph._spin_types_patched = True  # type: ignore[attr-defined]


# --------------------------------------------------------------------------------------
# Z2 augmentation
# --------------------------------------------------------------------------------------
def flip_spins(spin_types: torch.Tensor) -> torch.Tensor:
    """Global spin inversion 1 <-> 2 (0 and 3 unchanged). Same physical altermagnet."""
    out = spin_types.clone()
    out[spin_types == SPIN_UP] = SPIN_DOWN
    out[spin_types == SPIN_DOWN] = SPIN_UP
    return out


def add_spin_placeholder(sample: ChemGraph) -> ChemGraph:
    """Transform for *sampling* conditioning data: ``spin_types = -1`` everywhere.

    MatterGen's sampler reads ``conditioning_data[field].shape`` for every corrupted field to
    draw the prior sample. Upstream fills ``atomic_numbers`` with -1 for the same purpose.
    """
    return sample.replace(spin_types=torch.full_like(sample.atomic_numbers, -1))


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class SpinCrystalDataset(CrystalDataset):
    """``CrystalDataset`` + a per-atom ``spin_types`` array (aligned with ``atomic_numbers``).

    Built from the on-disk cache written by ``data_pipeline/04_build_mattergen_cache.py``,
    which bypasses MatterGen's CIF-only ingestion (that path would drop the spin labels and
    would also reduce to a primitive cell, destroying magnetic supercells).
    """

    spin_types: numpy.typing.NDArray
    is_train: bool = False

    def __post_init__(self):
        super().__post_init__()
        if len(self.spin_types) != len(self.atomic_numbers):
            raise ValueError(
                f"spin_types ({len(self.spin_types)}) and atomic_numbers "
                f"({len(self.atomic_numbers)}) must have one entry per atom."
            )
        values = set(np.unique(self.spin_types).tolist())
        if not values <= {SPIN_NONMAG, SPIN_UP, SPIN_DOWN}:
            raise ValueError(f"spin_types must be in {{0,1,2}}; found {sorted(values)}")
        bad = (self.spin_types != SPIN_NONMAG) & ~np.isin(self.atomic_numbers, MAGNETIC_ELEMENTS)
        if bad.any():
            raise ValueError(
                f"spin labels on non-magnetic elements Z={np.unique(self.atomic_numbers[bad]).tolist()}: "
                "rebuild the cache (data_pipeline/02, 03, 04) or edit mattergen_patches/magnetic_elements.py"
            )

    @classmethod
    def from_spin_cache(
        cls,
        cache_path: str,
        transforms: Sequence[Transform] | None = None,
        is_train: bool = False,
    ) -> "SpinCrystalDataset":
        def load(name: str) -> np.ndarray:
            return np.load(f"{cache_path}/{name}")

        return cls(
            pos=load(CORE_STRUCTURE_FILE_NAMES["pos"]),
            cell=load(CORE_STRUCTURE_FILE_NAMES["cell"]),
            atomic_numbers=load(CORE_STRUCTURE_FILE_NAMES["atomic_numbers"]),
            num_atoms=load(CORE_STRUCTURE_FILE_NAMES["num_atoms"]),
            structure_id=load(CORE_STRUCTURE_FILE_NAMES["structure_id"]),
            spin_types=load(SPIN_FILE_NAME),
            properties={},
            transforms=list(transforms) if transforms else None,
            is_train=is_train,
        )

    def __getitem__(self, index: int) -> ChemGraph:
        data = super().__getitem__(index)  # applies self.transforms (e.g. symmetrize_lattice)
        offset = self.index_offset[index]
        n = int(self.num_atoms[index])
        spin = torch.from_numpy(np.asarray(self.spin_types[offset : offset + n])).long()
        if self.is_train and torch.rand(1).item() < 0.5:  # 50% Z2 flip, training only
            spin = flip_spins(spin)
        return data.replace(spin_types=spin)

    def _atom_indices(self, indices: Sequence[int]) -> list[int]:
        atom_idx: list[int] = []
        for i in indices:
            off = int(self.index_offset[i])
            atom_idx.extend(range(off, off + int(self.num_atoms[i])))
        return atom_idx

    def subset(self, indices: Sequence[int]) -> "SpinCrystalDataset":
        base = super().subset(indices)
        return SpinCrystalDataset(
            pos=base.pos,
            cell=base.cell,
            atomic_numbers=base.atomic_numbers,
            num_atoms=base.num_atoms,
            structure_id=base.structure_id,
            properties=base.properties,
            transforms=base.transforms,
            spin_types=self.spin_types[self._atom_indices(indices)],
            is_train=self.is_train,
        )

    def repeat(self, repeats: int) -> "SpinCrystalDataset":
        base = super().repeat(repeats)
        return SpinCrystalDataset(
            pos=base.pos,
            cell=base.cell,
            atomic_numbers=base.atomic_numbers,
            num_atoms=base.num_atoms,
            structure_id=base.structure_id,
            properties=base.properties,
            transforms=base.transforms,
            spin_types=np.tile(self.spin_types, repeats),
            is_train=self.is_train,
        )
