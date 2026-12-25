"""Data module with optional family-balanced sampling of the training set.

With ~200 structures of which 35% are one prototype (orthorhombic perovskites) the model sees that
prototype in a third of all batches. ``train_weights`` (one weight per training structure, written by
data_pipeline/04 as ``sample_weight.npy``, = family_size ** -alpha) makes the training loader draw
structures with probability proportional to the weight, with replacement, ``len(train_dataset)``
draws per epoch. alpha = 0 is the plain uniform loader, alpha = 1 gives every prototype family equal weight.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from mattergen.common.data.collate import collate
from mattergen.common.data.datamodule import CrystDataModule, worker_init_fn


class SpinDataModule(CrystDataModule):
    def __init__(self, *args, train_weights: np.ndarray | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if train_weights is not None and len(train_weights) != len(self.train_dataset):
            raise ValueError(f"{len(train_weights)} weights for {len(self.train_dataset)} training structures")
        self.train_weights = None if train_weights is None else np.asarray(train_weights, dtype=np.float64)

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        if self.train_weights is None:
            return super().train_dataloader(shuffle)
        sampler = WeightedRandomSampler(torch.as_tensor(self.train_weights), num_samples=len(self.train_dataset), replacement=True)
        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            batch_size=self.batch_size.train,
            num_workers=self.num_workers.train,
            worker_init_fn=worker_init_fn,
            collate_fn=collate,
        )
