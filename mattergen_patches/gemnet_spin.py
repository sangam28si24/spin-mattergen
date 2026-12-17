"""GemNetT with a zero-initialised per-site spin embedding and a spin prediction head.

Design (verified against microsoft/mattergen, ``mattergen/common/gemnet/gemnet.py`` and
``mattergen/denoiser.py``):

* Upstream ``GemNetT.forward`` computes ``h = self.atom_emb(atomic_numbers)`` and *then*
  concatenates the per-crystal latent ``z`` (noise level / property embeddings) and mixes it
  through ``atom_latent_emb``. The spec's fusion ``h_i = atom_emb(Z_i) + spin_emb(s_i)`` is
  therefore implemented inside the atom-embedding module, i.e. at exactly that point.
* ``SpinAtomEmbedding`` *subclasses* upstream ``AtomEmbedding`` and keeps its
  ``embeddings`` parameter name, so every pretrained key
  (``...gemnet.atom_emb.embeddings.weight``) still loads. The only new parameter inside the
  backbone is ``...gemnet.atom_emb.spin_emb.weight`` (4 x emb_size), initialised to ZERO, so at
  fine-tuning step 0 the spin-augmented network computes *identically* the same function as
  ``mattergen_base`` (checked in ``tests/smoke_test.py``).
* Upstream ``GemNetT`` has no ``out_atom`` layer: atom-type logits come from
  ``GemNetTDenoiser.fc_atom``. The spin head is therefore ``GemNetTDenoiser.out_spin``
  (``Linear(hidden, 3)``) living next to ``fc_atom``.
* The D3PM machinery needs logits over all 4 classes (0,1,2 + [MASK]=3). The 3-way head is
  padded with a constant -1e10 logit for [MASK], so the model predicts a distribution over the
  clean states {0,1,2} only (p([MASK]) == 0 exactly), as in the spec.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.gemnet.gemnet import GemNetT, ModelOutput
from mattergen.common.gemnet.layers.embedding_block import AtomEmbedding
from mattergen.denoiser import GemNetTDenoiser, get_chemgraph_from_denoiser_output
from mattergen.property_embeddings import get_property_embeddings
from mattergen_patches.chemgraph_spin import SPIN_MASK

NUM_SPIN_STATES = 4  # 0 non-mag, 1 up, 2 down, 3 [MASK]
NUM_CLEAN_SPIN_STATES = 3
MASK_LOGIT = -1e10


class SpinAtomEmbedding(AtomEmbedding):
    """``h = atom_emb(Z) + spin_emb(s)`` with ``spin_emb`` zero-initialised."""

    def __init__(self, emb_size: int, with_mask_type: bool = False):
        super().__init__(emb_size, with_mask_type)
        # Discrete spin embedding: 0=non-mag, 1=up, 2=down, 3=[MASK]
        self.spin_emb = nn.Embedding(NUM_SPIN_STATES, emb_size)
        nn.init.zeros_(self.spin_emb.weight)  # preserves 100% of pretrained atom priors at step 0
        # Set by SpinGemNetT.forward for the duration of one forward pass (not a buffer).
        self._current_spin_types: torch.Tensor | None = None

    def set_spin_types(self, spin_types: torch.Tensor | None) -> None:
        self._current_spin_types = spin_types

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        h = super().forward(Z)
        if self._current_spin_types is not None:
            h = h + self.spin_emb(self._current_spin_types)
        return h


class SpinGemNetT(GemNetT):
    """``GemNetT`` whose forward additionally takes per-atom ``spin_types``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.atom_emb, SpinAtomEmbedding):
            raise TypeError(
                "SpinGemNetT requires atom_embedding to be "
                "mattergen_patches.gemnet_spin.SpinAtomEmbedding"
            )

    @property
    def spin_emb(self) -> nn.Embedding:
        return self.atom_emb.spin_emb

    def forward(  # type: ignore[override]
        self,
        z: torch.Tensor,
        frac_coords: torch.Tensor,
        atom_types: torch.Tensor,
        num_atoms: torch.Tensor,
        batch: torch.Tensor,
        spin_types: torch.Tensor | None = None,
        **kwargs,
    ) -> ModelOutput:
        if spin_types is not None:
            assert spin_types.shape == atom_types.shape, (spin_types.shape, atom_types.shape)
        self.atom_emb.set_spin_types(spin_types)
        try:
            return super().forward(
                z=z,
                frac_coords=frac_coords,
                atom_types=atom_types,
                num_atoms=num_atoms,
                batch=batch,
                **kwargs,
            )
        finally:
            self.atom_emb.set_spin_types(None)


class SpinGemNetTDenoiser(GemNetTDenoiser):
    """``GemNetTDenoiser`` that also denoises the discrete spin channel."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Output prediction head over the clean spin states {0, 1, 2}
        self.out_spin = nn.Linear(self.hidden_dim, NUM_CLEAN_SPIN_STATES)

    def forward(self, x: ChemGraph, t: torch.Tensor) -> ChemGraph:
        frac_coords, lattice, atom_types, num_atoms, batch = (
            x["pos"],
            x["cell"],
            x["atomic_numbers"],
            x["num_atoms"],
            x.get_batch_idx("pos"),
        )
        spin_types = x["spin_types"]

        z_per_crystal = self.noise_level_encoding(t).to(lattice.device)
        property_embedding_values = get_property_embeddings(
            batch=x, property_embeddings=self.property_embeddings
        )
        if len(property_embedding_values) > 0:
            z_per_crystal = torch.cat([z_per_crystal, property_embedding_values], dim=-1)

        output = self.gemnet(
            z=z_per_crystal,
            frac_coords=frac_coords,
            atom_types=atom_types,
            num_atoms=num_atoms,
            batch=batch,
            spin_types=spin_types,
            lengths=None,
            angles=None,
            lattice=lattice,
            edge_index=None,  # graph is built on the fly (otf_graph=True)
            to_jimages=None,
            num_bonds=None,
        )
        pred_atom_types = self.fc_atom(output.node_embeddings)
        denoised = get_chemgraph_from_denoiser_output(
            pred_atom_types=pred_atom_types,
            pred_lattice_eps=output.stress,
            pred_cart_pos_eps=output.forces,
            training=self.training,
            element_mask_func=self.element_mask_func,
            x_input=x,
        )
        spin_logits = self.out_spin(output.node_embeddings)  # (N, 3) over {0,1,2}
        # Pad the absorbing [MASK] class with a -inf-like logit so p([MASK]) = 0.
        spin_logits = F.pad(spin_logits, (0, 1), value=MASK_LOGIT)  # (N, 4)
        return denoised.replace(spin_types=spin_logits)


assert SPIN_MASK == NUM_SPIN_STATES - 1  # mask index must be the last class (D3PM convention)
