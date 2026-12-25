"""Element-conditional spin distribution p(s | site).

    p(s)     = p_mag * q(s) + (1 - p_mag) * [s == 0]        s in {0, 1, 2}

q     : spin head, "spin of this site given that it holds a magnetic element"
p_mag : probability that the site holds a magnetic element (exactly 0 or 1 once the species is known)
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from mattergen.common.utils.globals import MAX_ATOMIC_NUM

MASK_LOGIT = -1e10
_TINY = 1e-30


def magnetic_table(elements: Sequence[int]) -> torch.Tensor:
    """Bool lookup indexed by one-based atomic number; index MAX_ATOMIC_NUM + 1 ([MASK]) is False."""
    table = torch.zeros(MAX_ATOMIC_NUM + 2, dtype=torch.bool)
    table[torch.tensor([int(z) for z in elements])] = True
    return table


def gate_spin_logits(q_logits: torch.Tensor, p_mag: torch.Tensor) -> torch.Tensor:
    """(N, 3) head logits + (N,) p_mag -> (N, 4) log-probabilities over {0, up, down, [MASK]}."""
    log_q = torch.log_softmax(q_logits[:, :3], dim=-1)
    p = p_mag.to(log_q.dtype).clamp(0.0, 1.0)[:, None]
    log_p = torch.log(p.clamp_min(_TINY))
    log_not_p = torch.log1p(-p).clamp_min(math.log(_TINY))
    zero = torch.logaddexp(log_not_p, log_p + log_q[:, :1])
    up_down = torch.where(p > 0, log_p + log_q[:, 1:], torch.full_like(log_q[:, 1:], MASK_LOGIT))
    return torch.cat([zero, up_down, torch.full_like(zero, MASK_LOGIT)], dim=-1)
