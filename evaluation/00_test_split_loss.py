#!/usr/bin/env python
"""Evaluate a fine-tuned model on a held-out split (default: test) of the altermagnet cache.

The diffusion loss is stochastic (random noise level t and random noise per draw), so the script
averages it over --repeats passes through the split and reports every term:
  pos, cell, atomic_numbers, spin_types (spin D3PM loss), spin_comp (compensation regulariser), total.
Compare the test numbers with the train/val numbers of the same run (use --split train / val):
a test loss far above val signals over-fitting. Writes <model-dir>/eval_<split>.json.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import mattergen_patches  # noqa: F401
from mattergen.common.data.collate import collate
from mattergen.common.data.transform import symmetrize_lattice
from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
from mattergen.common.utils.eval_utils import load_model_diffusion
from mattergen.common.utils.globals import get_device
from mattergen_patches import SpinCrystalDataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", default="datasets/cache/altermagnets")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--load-epoch", default="last", help="'last', 'best' or an epoch number")
    ap.add_argument("--repeats", type=int, default=20, help="noise draws per structure")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    load_epoch = int(args.load_epoch) if args.load_epoch.isdigit() else args.load_epoch
    device = get_device()
    model = load_model_diffusion(MatterGenCheckpointInfo(Path(args.model_dir).resolve(), load_epoch)).to(device).eval()
    ds = SpinCrystalDataset.from_spin_cache(str(Path(args.cache_dir) / args.split), [symmetrize_lattice], is_train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    sums, weight = defaultdict(float), 0
    with torch.no_grad():
        for _ in range(args.repeats):
            for batch in loader:
                batch = batch.to(device)
                loss, metrics = model.diffusion_module.calc_loss(batch)
                n = batch.get_batch_size()
                sums["loss"] += float(loss) * n
                for k, v in metrics.items():
                    sums[k] += float(v) * n
                weight += n
    result = {k: v / weight for k, v in sums.items()}
    result.update({"split": args.split, "n_structures": len(ds), "repeats": args.repeats})
    out = Path(args.model_dir) / f"eval_{args.split}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
