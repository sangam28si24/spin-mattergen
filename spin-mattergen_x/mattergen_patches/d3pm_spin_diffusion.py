"""Parallel discrete (D3PM) diffusion for spins + the sublattice spin-compensation regulariser.

* ``spin_corruption_config`` returns the Hydra config of the *second* ``D3PMCorruption``
  (absorbing state, ``dim = 4`` -> classes 0,1,2 and [MASK] = 3 = ``dim - 1``, which is the
  index ``MaskDiffusion`` treats as the absorbing state; ``offset = 0`` because spin labels
  are already zero-based). It uses the same ``standard`` schedule and number of steps as the
  ``atomic_numbers`` corruption, so chemistry and spin reach [MASK] together at t = T.
* ``SpinMaterialsLoss`` = upstream ``MaterialsLoss`` terms (coord, lattice, atom D3PM loss) plus
  ``lambda_spin * L_spin`` (the same D3PM KL / cross-entropy loss applied to ``spin_types``)
  plus ``lambda_comp * L_comp``.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, Literal, Optional

import torch

from mattergen.common.utils.globals import MAX_ATOMIC_NUM
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.losses import SummedFieldLoss, denoising_score_matching
from mattergen.diffusion.model_target import ModelTarget
from mattergen.diffusion.training.field_loss import d3pm_loss
from mattergen.diffusion.wrapped.wrapped_normal_loss import wrapped_normal_loss

SPIN_NUM_CLASSES = 4  # {0: non-mag, 1: up, 2: down, 3: [MASK]}


def spin_corruption_config(num_steps: int = 1000) -> Dict[str, Any]:
    """Hydra config for the spin D3PM corruption (mirrors the atomic_numbers one)."""
    return {
        "_target_": "mattergen.diffusion.corruption.d3pm_corruption.D3PMCorruption",
        "offset": 0,
        "d3pm": {
            "_target_": "mattergen.diffusion.d3pm.d3pm.MaskDiffusion",
            "dim": SPIN_NUM_CLASSES,
            "schedule": {
                "_target_": "mattergen.diffusion.d3pm.d3pm.create_discrete_diffusion_schedule",
                "kind": "standard",
                "num_steps": num_steps,
            },
        },
    }


def compensation_loss(
    spin_logits: torch.Tensor,
    atomic_numbers: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Per-element net-magnetisation penalty (differentiable).

    L_comp = 1/B * sum_b sum_{Z in species(b)} ( sum_{i in (b,Z)} [ p_i,up - p_i,down ] )^2

    with p_i = softmax(spin_logits_i[:3]) over the clean states {0,1,2}. ``atomic_numbers`` are
    the *clean* atomic numbers (1..100) of the training sample.
    """
    probs = torch.softmax(spin_logits[:, :3], dim=-1)  # (N, 3)
    net = probs[:, 1] - probs[:, 2]  # (N,)
    group = batch_idx.long() * (MAX_ATOMIC_NUM + 1) + atomic_numbers.long()
    sums = torch.zeros(batch_size * (MAX_ATOMIC_NUM + 1), dtype=net.dtype, device=net.device)
    sums = sums.index_add(0, group, net)
    return sums.square().sum() / batch_size


class SpinMaterialsLoss(SummedFieldLoss):
    """MatterGen's ``MaterialsLoss`` extended with the spin D3PM loss and L_comp."""

    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "mean",
        d3pm_hybrid_lambda: float = 0.0,
        weights: Optional[Dict[str, float]] = None,
        lambda_comp: float = 0.25,
    ):
        model_targets = {
            "pos": ModelTarget.score_times_std,
            "cell": ModelTarget.score_times_std,
            "atomic_numbers": ModelTarget.logits,
            "spin_types": ModelTarget.logits,
        }
        loss_fns = {
            "pos": partial(wrapped_normal_loss, reduce=reduce, model_target=model_targets["pos"]),
            "cell": partial(
                denoising_score_matching, reduce=reduce, model_target=model_targets["cell"]
            ),
            "atomic_numbers": partial(
                d3pm_loss, reduce=reduce, d3pm_hybrid_lambda=d3pm_hybrid_lambda
            ),
            "spin_types": partial(d3pm_loss, reduce=reduce, d3pm_hybrid_lambda=d3pm_hybrid_lambda),
        }
        self.reduce = reduce
        self.d3pm_hybrid_lambda = d3pm_hybrid_lambda
        self.lambda_comp = float(lambda_comp)
        self.fields_to_score = list(loss_fns)
        self.categorical_fields = ["atomic_numbers", "spin_types"]
        super().__init__(loss_fns=loss_fns, weights=weights, model_targets=model_targets)

    def __call__(  # type: ignore[override]
        self,
        *,
        multi_corruption,
        batch: BatchedData,
        noisy_batch: BatchedData,
        score_model_output: BatchedData,
        t: torch.Tensor,
        node_is_unmasked=None,
    ):
        loss, metrics = super().__call__(
            multi_corruption=multi_corruption,
            batch=batch,
            noisy_batch=noisy_batch,
            score_model_output=score_model_output,
            t=t,
            node_is_unmasked=node_is_unmasked,
        )
        if self.lambda_comp > 0.0:
            l_comp = compensation_loss(
                spin_logits=score_model_output["spin_types"],
                atomic_numbers=batch["atomic_numbers"],
                batch_idx=batch.get_batch_idx("atomic_numbers"),
                batch_size=batch.get_batch_size(),
            )
            loss = loss + self.lambda_comp * l_comp
            metrics = {**metrics, "spin_comp": l_comp.detach()}
        return loss, metrics
