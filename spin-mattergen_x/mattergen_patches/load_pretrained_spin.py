"""Checkpoint surgery (``strict=False`` load) + differential-LR optimiser for spin fine-tuning.

Pipeline
    1. ``build_spin_lightning_module_cfg``: take the *pretrained* ``config.yaml`` of
       ``mattergen_base`` and rewrite only what the spin channel needs (model classes, second
       D3PM corruption, loss, optimiser hyper-parameters).
    2. instantiate -> the model has the same layers as ``mattergen_base`` plus
       ``gemnet.atom_emb.spin_emb.weight`` and ``out_spin.{weight,bias}``.
    3. ``load_pretrained_weights``: ``load_state_dict(strict=False)``; assert that the ONLY
       newly-initialised keys are the spin keys and that nothing in the checkpoint is unused.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from mattergen.diffusion.diffusion_module import DiffusionModule
from mattergen.diffusion.lightning_module import DiffusionLightningModule
from mattergen_patches.d3pm_spin_diffusion import spin_corruption_config
from mattergen_patches.magnetic_elements import MAGNETIC_ELEMENTS

SPIN_PARAM_MARKERS = ("spin_emb", "out_spin")  # parameter-name substrings of NEW spin layers


def is_spin_param(name: str) -> bool:
    return any(marker in name for marker in SPIN_PARAM_MARKERS)


# --------------------------------------------------------------------------------------
# Lightning module with differential learning rates + warmup/cosine schedule
# --------------------------------------------------------------------------------------
class SpinDiffusionLightningModule(DiffusionLightningModule):
    """``DiffusionLightningModule`` with AdamW param groups:

    * new spin layers (``spin_emb``, ``out_spin``)   -> ``lr_spin``     (default 3e-4)
    * everything else (pretrained ``mattergen_base``) -> ``lr_backbone`` (default 5e-5)

    Schedule: linear warmup over ``warmup_fraction`` of all steps, then cosine decay to
    ``min_lr_ratio`` * base lr.
    """

    def __init__(
        self,
        diffusion_module: DiffusionModule,
        lr_spin: float = 3e-4,
        lr_backbone: float = 5e-5,
        weight_decay: float = 0.0,
        warmup_fraction: float = 0.05,
        min_lr_ratio: float = 0.01,
    ):
        super().__init__(diffusion_module=diffusion_module)
        self.lr_spin = float(lr_spin)
        self.lr_backbone = float(lr_backbone)
        self.weight_decay = float(weight_decay)
        self.warmup_fraction = float(warmup_fraction)
        self.min_lr_ratio = float(min_lr_ratio)

    def param_groups(self) -> list[dict[str, Any]]:
        spin, backbone = [], []
        for name, p in self.diffusion_module.named_parameters():
            if not p.requires_grad:
                continue
            (spin if is_spin_param(name) else backbone).append(p)
        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": self.lr_backbone, "name": "backbone"})
        if spin:
            groups.append({"params": spin, "lr": self.lr_spin, "name": "spin"})
        return groups

    def configure_optimizers(self):
        optimizer = AdamW(self.param_groups(), weight_decay=self.weight_decay, amsgrad=True)
        total = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup = max(int(round(self.warmup_fraction * total)), 1)
        min_ratio = self.min_lr_ratio

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]


# --------------------------------------------------------------------------------------
# Config surgery
# --------------------------------------------------------------------------------------
def build_spin_lightning_module_cfg(
    pretrained_lightning_module_cfg: DictConfig,
    lr_spin: float = 3e-4,
    lr_backbone: float = 5e-5,
    weight_decay: float = 0.0,
    warmup_fraction: float = 0.05,
    min_lr_ratio: float = 0.01,
    lambda_spin: float = 1.0,
    lambda_comp: float = 0.25,
) -> DictConfig:
    """Return a new ``lightning_module`` config = pretrained config + spin channel."""
    lm = deepcopy(pretrained_lightning_module_cfg)
    dm = lm.diffusion_module
    old_loss = dm.loss_fn
    old_weights = OmegaConf.to_container(old_loss.weights, resolve=True)
    num_steps = int(dm.corruption.discrete_corruptions.atomic_numbers.d3pm.schedule.num_steps)

    with open_dict(lm):
        # model: GemNetT -> SpinGemNetT, atom embedding -> SpinAtomEmbedding, denoiser -> + out_spin
        dm.model["_target_"] = "mattergen_patches.gemnet_spin.SpinGemNetTDenoiser"
        dm.model["magnetic_elements"] = list(MAGNETIC_ELEMENTS)  # recorded with the run
        dm.model.gemnet["_target_"] = "mattergen_patches.gemnet_spin.SpinGemNetT"
        dm.model.gemnet.atom_embedding["_target_"] = "mattergen_patches.gemnet_spin.SpinAtomEmbedding"
        # second discrete corruption for spins (same schedule/steps as atomic_numbers)
        dm.corruption.discrete_corruptions["spin_types"] = spin_corruption_config(num_steps)
        # loss
        dm.loss_fn = {
            "_target_": "mattergen_patches.d3pm_spin_diffusion.SpinMaterialsLoss",
            "reduce": old_loss.get("reduce", "sum"),
            "d3pm_hybrid_lambda": old_loss.get("d3pm_hybrid_lambda", 0.0),
            "lambda_comp": lambda_comp,
            "weights": {
                "pos": old_weights["pos"],
                "cell": old_weights["cell"],
                "atomic_numbers": old_weights["atomic_numbers"],
                "spin_types": lambda_spin,
            },
        }
        # optimiser: replace Adam+ReduceLROnPlateau by differential-LR AdamW + warmup/cosine
        lm["_target_"] = "mattergen_patches.load_pretrained_spin.SpinDiffusionLightningModule"
        for key in ("optimizer_partial", "scheduler_partials"):
            if key in lm:
                del lm[key]
        lm["lr_spin"] = lr_spin
        lm["lr_backbone"] = lr_backbone
        lm["weight_decay"] = weight_decay
        lm["warmup_fraction"] = warmup_fraction
        lm["min_lr_ratio"] = min_lr_ratio
    return lm


# --------------------------------------------------------------------------------------
# Checkpoint loading
# --------------------------------------------------------------------------------------
def load_pretrained_weights(
    module: torch.nn.Module, ckpt_path: str, map_location: str | torch.device = "cpu"
) -> dict[str, list[str]]:
    """Load ``mattergen_base`` weights into the spin model with ``strict=False``.

    Raises if anything other than the new spin parameters is missing, or if the checkpoint
    contains keys the model does not use. Returns ``{"new_keys": [...]}``.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    result = module.load_state_dict(ckpt["state_dict"], strict=False)
    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    non_spin_missing = [k for k in missing if not is_spin_param(k)]
    if unexpected:
        raise RuntimeError(f"Pretrained checkpoint has keys the spin model does not use: {unexpected}")
    if non_spin_missing:
        raise RuntimeError(f"Spin model has non-spin keys missing from the checkpoint: {non_spin_missing}")
    return {"new_keys": missing}
