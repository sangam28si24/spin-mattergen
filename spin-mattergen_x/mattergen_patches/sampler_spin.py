"""Sampler that draws (species, spin) by the chain rule  p(A) p(S | A)  inside every reverse step.

Upstream updates each corrupted field independently from the same model output, so a site could
draw "oxygen" and "spin up" in the same step. Here the species are drawn first and the spin is then
drawn from the distribution conditioned on the species just drawn.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mattergen.common.utils.globals import MAX_ATOMIC_NUM
from mattergen.diffusion.sampling.classifier_free_guidance import GuidedPredictorCorrector
from mattergen_patches.spin_gate import gate_spin_logits


class SpinGuidedPredictorCorrector(GuidedPredictorCorrector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        atoms = self._predictors.pop("atomic_numbers")
        spins = self._predictors.pop("spin_types")
        # dict order = call order: species must be drawn before spins
        self._predictors["atomic_numbers"] = SimpleNamespace(update_given_score=self._update_atoms)
        self._predictors["spin_types"] = SimpleNamespace(update_given_score=self._update_spins)
        self._atom_predictor, self._spin_predictor = atoms, spins
        self._last_score = None
        self._new_species = None

    def _score_fn(self, x, t):
        self._last_score = super()._score_fn(x, t)
        return self._last_score

    def _update_atoms(self, **kwargs):
        self._new_species = self._atom_predictor.update_given_score(**kwargs)
        return self._new_species

    def _spin_logits_given(self, species: torch.Tensor, marginal: torch.Tensor) -> torch.Tensor:
        """p(s | species) where the species is now known, the marginal where it is still [MASK]."""
        table = self.diffusion_module.model.magnetic_table
        known = species <= MAX_ATOMIC_NUM
        p_mag = table[species].to(marginal.dtype)
        conditional = gate_spin_logits(self._last_score["spin_cond"], p_mag).to(marginal.dtype)
        return torch.where(known[:, None], conditional, marginal)

    def _update_spins(self, *, score, **kwargs):
        species_sample, species_mean = self._new_species
        # 'sample' and 'mean' can hold different species, so each gets its own conditional
        sample, _ = self._spin_predictor.update_given_score(
            score=self._spin_logits_given(species_sample, score), **kwargs
        )
        _, mean = self._spin_predictor.update_given_score(
            score=self._spin_logits_given(species_mean, score), **kwargs
        )
        return sample, mean
