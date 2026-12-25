#!/usr/bin/env python
"""Sample (L, X, A, S) jointly from the spin-augmented model and export .mcif files.

Reverse diffusion starts from S_T = [MASK] (3) for every site and denoises lattice, fractional
coordinates, chemical species and spins together. Each sample is written as
``<out-dir>/mcif/gen_<i>.mcif`` with initial site moments +3.0 / -3.0 / 0.0 mu_B for
s = 1 / 2 / 0 (pymatgen ``CifWriter(..., write_magmoms=True)``), plus ``manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import mattergen_patches  # noqa: F401
from mattergen.common.data.collate import collate
from mattergen.common.data.dataset import NumAtomsCrystalDataset
from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS
from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
from mattergen.common.utils.eval_utils import load_model_diffusion
from mattergen.common.utils.globals import get_device
from mattergen_patches.chemgraph_spin import add_spin_placeholder
from mattergen_patches.export import batch_to_structures

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
from common import write_mcif  # noqa: E402


def load_num_atoms_distribution(spec: str) -> dict[int, float]:
    if spec.lower() == "alex":
        return NUM_ATOMS_DISTRIBUTIONS["ALEX_MP_20"]
    with open(spec) as fh:  # dataset_stats.json written by data_pipeline/04
        dist = json.load(fh)["num_atoms_distribution"]
    d = {int(k): float(v) for k, v in dist.items()}
    z = sum(d.values())
    return {k: v / z for k, v in d.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="fine-tuning output_dir (has config.yaml + checkpoints/)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-atoms-dist", default="datasets/cache/altermagnets/dataset_stats.json",
                    help="path to dataset_stats.json (training-set atom-count distribution) or 'alex'")
    ap.add_argument("--num-atoms-range", nargs=2, type=int, metavar=("MIN", "MAX"), default=None,
                    help="draw the cell size uniformly from MIN..MAX atoms instead of the training histogram "
                         "(use this when the histogram is dominated by one size, e.g. a pile-up at the atom limit)")
    ap.add_argument("--sampling-config", default="configs/sampling_spin.yaml")
    ap.add_argument("--load-epoch", default="last", help="'last', 'best' or an epoch number")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    load_epoch = int(args.load_epoch) if args.load_epoch.isdigit() else args.load_epoch
    info = MatterGenCheckpointInfo(Path(args.model_dir).resolve(), load_epoch)
    model = load_model_diffusion(info).to(get_device())
    model.eval()

    scfg = OmegaConf.load(args.sampling_config)
    # N must equal the number of discrete (D3PM) steps the model was trained with (1000 in
    # mattergen_base; the sampler asserts this), so it is read from the model, not a CLI flag.
    n_steps = {c.N for c in model.diffusion_module.corruption.discrete_corruptions.values()}
    assert len(n_steps) == 1, f"atomic_numbers and spin_types must share one schedule, got {n_steps}"
    n_steps = int(n_steps.pop())
    scfg.sampler_partial.N = n_steps
    scfg.sampler_partial.eps_t = 1.0 / n_steps
    print(f"reverse diffusion with N = {n_steps} steps")
    sampler = instantiate(scfg.sampler_partial)(pl_module=model)

    if args.num_atoms_range:
        lo, hi = args.num_atoms_range
        dist = {k: 1.0 / (hi - lo + 1) for k in range(lo, hi + 1)}
    else:
        dist = load_num_atoms_distribution(args.num_atoms_dist)
    dataset = NumAtomsCrystalDataset.from_num_atoms_distribution(dist, args.num_samples, transforms=[add_spin_placeholder])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: (collate(b), None))

    out = Path(args.out_dir)
    (out / "mcif").mkdir(parents=True, exist_ok=True)
    rows, idx, n_mask = [], 0, 0
    for conditioning, mask in loader:
        _, mean = sampler.sample(conditioning, mask)  # 'mean' = argmax / noise-free final step, as upstream
        for struct, spin, masked in batch_to_structures(mean):
            n_mask += masked
            name = f"gen_{idx}"
            write_mcif(struct, spin.tolist(), out / "mcif" / f"{name}.mcif")
            rows.append({"sample": name, "formula": struct.composition.reduced_formula, "n_atoms": len(struct),
                         "spin_types": ",".join(map(str, spin.tolist())), "n_mask_sites": masked})
            idx += 1
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {idx} magnetic CIFs to {out/'mcif'} ({n_mask} masked sites reset to 0)")


if __name__ == "__main__":
    main()
