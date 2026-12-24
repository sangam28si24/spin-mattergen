#!/usr/bin/env python
"""Fine-tune ``mattergen_base`` into the native spin-augmented MatterGen.

    python finetune_spin.py --config configs/finetune_spin_mattergen.yaml [dotlist overrides]

What it does
  1. loads the pretrained model config (+ checkpoint) of mattergen_base
  2. rewrites the config: SpinGemNetT (zero-init spin_emb) + out_spin head, a 2nd D3PM
     corruption for spin_types, SpinMaterialsLoss (L_spin + L_comp), differential-LR AdamW
  3. instantiates it and loads the pretrained weights with strict=False (only the spin layers
     may be new; asserted)
  4. trains on datasets/cache/altermagnets/{train,val}
  5. writes <output_dir>/config.yaml (needed for sampling) and <output_dir>/checkpoints/*.ckpt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

import mattergen_patches  # noqa: F401  (applies the ChemGraph patch)
from mattergen.common.data.transform import symmetrize_lattice
from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
from mattergen_patches import SpinCrystalDataset
from mattergen_patches.datamodule_spin import SpinDataModule
from mattergen_patches.load_pretrained_spin import (
    build_spin_lightning_module_cfg,
    is_spin_param,
    load_pretrained_weights,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_spin_mattergen.yaml")
    args, overrides = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))

    pl.seed_everything(int(cfg.train.seed), workers=True)
    torch.set_float32_matmul_precision("high")
    out = Path(cfg.output_dir).resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    # ---- 1. pretrained config + checkpoint --------------------------------------------
    if cfg.pretrained.model_dir:
        info = MatterGenCheckpointInfo(Path(cfg.pretrained.model_dir).resolve(), cfg.pretrained.load_epoch)
    else:
        info = MatterGenCheckpointInfo.from_hf_hub(cfg.pretrained.name)
    pretrained_cfg = OmegaConf.load(Path(info.model_path) / "config.yaml")
    ckpt_path = info.checkpoint_path
    print(f"pretrained checkpoint: {ckpt_path}")

    # ---- 2./3. spin model + checkpoint surgery ---------------------------------------
    lm_cfg = build_spin_lightning_module_cfg(
        pretrained_cfg.lightning_module,
        lr_spin=cfg.model.lr_spin, lr_backbone=cfg.model.lr_backbone,
        weight_decay=cfg.model.weight_decay, warmup_fraction=cfg.model.warmup_fraction,
        min_lr_ratio=cfg.model.min_lr_ratio,
        lambda_spin=cfg.model.lambda_spin, lambda_comp=cfg.model.lambda_comp,
    )
    module = instantiate(lm_cfg)
    report = load_pretrained_weights(module, ckpt_path)
    print("newly initialised keys (strict=False):")
    for k in report["new_keys"]:
        print("   ", k)
    n_new = sum(p.numel() for n, p in module.named_parameters() if is_spin_param(n))
    n_all = sum(p.numel() for p in module.parameters())
    print(f"parameters: {n_all/1e6:.2f} M total, {n_new} new spin parameters, rest pretrained")

    # config.yaml next to the checkpoints: what evaluation/01_generate_mcifs.py loads
    full_cfg = OmegaConf.create({"lightning_module": lm_cfg, "finetune": OmegaConf.to_container(cfg, resolve=True)})
    OmegaConf.save(full_cfg, out / "config.yaml", resolve=True)

    # ---- 4. data ----------------------------------------------------------------------
    cache = Path(cfg.data.cache_dir)
    transforms = [symmetrize_lattice]  # same lattice parametrisation as mattergen_base
    train_ds = SpinCrystalDataset.from_spin_cache(str(cache / "train"), transforms, is_train=bool(cfg.data.z2_spin_flip))
    val_ds = SpinCrystalDataset.from_spin_cache(str(cache / "val"), transforms, is_train=False)
    test_ds = SpinCrystalDataset.from_spin_cache(str(cache / "test"), transforms, is_train=False)
    bs = int(cfg.train.batch_size)
    weights = None
    w_file = cache / "train" / "sample_weight.npy"
    if cfg.data.get("family_balanced_sampling", False):
        if w_file.exists():
            import numpy as np
            weights = np.load(w_file)
            print(f"family-balanced sampling ON: weights {weights.min():.2f}..{weights.max():.2f} (mean {weights.mean():.2f}) from {w_file}")
        else:
            print(f"family-balanced sampling requested but {w_file} is missing (re-run data_pipeline/04): using uniform sampling")
    datamodule = SpinDataModule(
        train_weights=weights,
        train_dataset=train_ds, val_dataset=val_ds, test_dataset=test_ds,
        num_workers=OmegaConf.create(OmegaConf.to_container(cfg.data.num_workers)),
        batch_size=OmegaConf.create({"train": bs, "val": min(bs, 64), "test": min(bs, 64)}),
    )
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)} structures")

    # ---- trainer ----------------------------------------------------------------------
    if cfg.train.logger == "wandb":
        from pytorch_lightning.loggers import WandbLogger
        logger = WandbLogger(project=cfg.train.wandb_project, save_dir=str(out), name=out.name)
    elif cfg.train.logger == "csv":
        logger = CSVLogger(save_dir=str(out), name="logs")
    else:
        logger = False
    trainer = pl.Trainer(
        max_epochs=int(cfg.train.max_epochs), accelerator=cfg.train.accelerator, devices=cfg.train.devices,
        strategy=cfg.train.strategy, precision=cfg.train.precision,
        gradient_clip_val=float(cfg.train.gradient_clip_val), gradient_clip_algorithm="value",
        log_every_n_steps=int(cfg.train.log_every_n_steps),
        check_val_every_n_epoch=int(cfg.train.check_val_every_n_epoch),
        default_root_dir=str(out), logger=logger,
        callbacks=[
            ModelCheckpoint(dirpath=str(out / "checkpoints"), monitor="loss_val", mode="min", save_top_k=1,
                            save_last=True, every_n_epochs=1, filename="{epoch}-{loss_val:.2f}"),
            LearningRateMonitor(logging_interval="step"),
        ],
    )
    trainer.fit(module, datamodule=datamodule, ckpt_path=cfg.train.resume_from)
    print(f"done. last checkpoint: {out/'checkpoints'/'last.ckpt'}")
    print(f"sample with:  python evaluation/01_generate_mcifs.py --model-dir {out} --out-dir <dir>")


if __name__ == "__main__":
    sys.exit(main())
