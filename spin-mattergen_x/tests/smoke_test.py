#!/usr/bin/env python
"""End-to-end smoke test (CPU, ~3-5 min). Run from the repository root:

    python tests/smoke_test.py

It needs NO real data and NO pretrained checkpoint: it builds toy altermagnets, runs the four
data-pipeline steps, creates a randomly initialised stand-in for ``mattergen_base`` from the
real MatterGen config (20 diffusion steps instead of 1000), and checks

  1. data pipeline steps 01-04 produce a valid cache (spins aligned with atoms, Z2 flip works)
  2. checkpoint surgery: ONLY the 3 spin parameter tensors are new (strict=False load)
  3. zero-init equivalence: the spin model reproduces the base model's pos / cell / atom outputs
  4. one training step: all 5 loss terms finite, gradients reach spin_emb and out_spin
  5. a 2-epoch fine-tune run writes config.yaml + checkpoints
  6. the fine-tuned checkpoint reloads with MatterGen's own loader (strict) and the full
     reverse process for (species, spin) runs from all-[MASK] to valid labels in {0,1,2}
     (lattice/coordinates are held fixed with MatterGen's inpainting mask, because a *random*
     stand-in model cannot denoise a lattice stably - a trained model can)
  7. export (batch -> structures -> .mcif -> parse) round-trips the spin labels
  8. evaluation/02 + 03 accept the toy altermagnets and reject the negatives
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_pipeline"))

PASSED: list[str] = []


def ok(msg: str) -> None:
    PASSED.append(msg)
    print(f"  [PASS] {msg}", flush=True)


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temporary working directory (checkpoints are ~0.5 GB each)")
    ap.add_argument("--base-config", default=None, help="mattergen_base config.yaml (default: <mattergen repo>/checkpoints/mattergen_base/config.yaml)")
    args = ap.parse_args()

    import mattergen
    base_cfg_path = Path(args.base_config) if args.base_config else Path(mattergen.__file__).resolve().parent.parent / "checkpoints" / "mattergen_base" / "config.yaml"
    if not base_cfg_path.exists():
        raise SystemExit(f"{base_cfg_path} not found - pass --base-config /path/to/mattergen/checkpoints/mattergen_base/config.yaml")

    tmp = Path(tempfile.mkdtemp(prefix="spin_smoke_"))
    print(f"working directory: {tmp}")
    py = sys.executable

    # ---------------------------------------------------------------- 1. data pipeline
    print("[1] data pipeline")
    cfg = OmegaConf.load(ROOT / "configs/data_altermagnets.yaml")
    for k in cfg.paths:
        cfg.paths[k] = str(tmp / k)
    cfg_path = tmp / "data_cfg.yaml"
    OmegaConf.save(cfg, cfg_path)
    toy = tmp / "toy"
    run([py, "tests/make_toy_sources.py", str(toy)])
    run([py, "data_pipeline/01_fetch_sources.py", "--config", str(cfg_path), "--local", f"S3={toy}"])
    run([py, "data_pipeline/02_standardize_and_verify.py", "--config", str(cfg_path)])
    run([py, "data_pipeline/03_deduplicate_and_split.py", "--config", str(cfg_path)])
    run([py, "data_pipeline/04_build_mattergen_cache.py", "--config", str(cfg_path)])
    import mattergen_patches
    from mattergen_patches import SpinCrystalDataset
    from mattergen.common.data.collate import collate
    from mattergen.common.data.transform import symmetrize_lattice
    cache = tmp / "cache_dir"
    ds = SpinCrystalDataset.from_spin_cache(str(cache / "train"), [symmetrize_lattice], is_train=True)
    batch = collate([ds[i] for i in range(min(4, len(ds)))])
    assert batch["spin_types"].shape == batch["atomic_numbers"].shape
    assert batch.get_batch_idx("spin_types").shape == batch["atomic_numbers"].shape
    flips = {tuple(ds[0].spin_types.tolist()) for _ in range(60)}
    assert len(flips) == 2, "Z2 flip augmentation did not produce both spin orientations"
    ok(f"cache built ({len(ds)} train structures), spins aligned with atoms, Z2 flip active")

    w = np.load(cache / "train" / "sample_weight.npy")
    assert len(w) == len(ds) and abs(float(w.mean()) - 1.0) < 1e-6 and (w > 0).all()
    from mattergen_patches.datamodule_spin import SpinDataModule
    dm = SpinDataModule(train_dataset=ds, val_dataset=ds, train_weights=w,
                        num_workers=OmegaConf.create({"train": 0, "val": 0, "test": 0}), batch_size=OmegaConf.create({"train": 2, "val": 2, "test": 2}))
    b2 = next(iter(dm.train_dataloader()))
    assert b2["spin_types"].shape == b2["atomic_numbers"].shape
    run([py, "data_pipeline/05_audit_dataset.py", "--config", str(cfg_path), "--cache-dir", str(cache)])
    assert (cache / "audit.json").exists()
    ok("family-balanced sampler yields batches with spins; dataset audit runs")

    # ---------------------------------------------------------------- 2./3./4. model
    print("[2-4] model surgery, zero-init equivalence, loss/gradients")
    from hydra.utils import instantiate
    from mattergen.common.data.chemgraph import ChemGraph
    from mattergen_patches.load_pretrained_spin import build_spin_lightning_module_cfg, load_pretrained_weights

    torch.manual_seed(0)
    base_cfg = OmegaConf.load(base_cfg_path)
    for v in base_cfg.lightning_module.diffusion_module.corruption.discrete_corruptions.values():
        v.d3pm.schedule.num_steps = 20  # fast test; the real run keeps 1000
    pre_dir = tmp / "fake_pretrained"
    (pre_dir / "checkpoints").mkdir(parents=True)
    OmegaConf.save(base_cfg, pre_dir / "config.yaml")
    base = instantiate(base_cfg.lightning_module)
    torch.save({"state_dict": base.state_dict()}, pre_dir / "checkpoints" / "last.ckpt")

    spin = instantiate(build_spin_lightning_module_cfg(base_cfg.lightning_module))
    report = load_pretrained_weights(spin, str(pre_dir / "checkpoints" / "last.ckpt"))
    expected = {"diffusion_module.model.gemnet.atom_emb.spin_emb.weight",
                "diffusion_module.model.out_spin.weight", "diffusion_module.model.out_spin.bias"}
    assert set(report["new_keys"]) == expected, report["new_keys"]
    ok("strict=False load: only spin_emb.weight, out_spin.weight, out_spin.bias are new")

    base.eval(); spin.eval()
    noisy = batch.replace(atomic_numbers=torch.where(torch.rand(len(batch["atomic_numbers"])) < 0.5,
                                                     batch["atomic_numbers"], torch.full_like(batch["atomic_numbers"], 101)),
                          spin_types=torch.where(torch.rand(len(batch["atomic_numbers"])) < 0.5, 0, 3))
    t = torch.full((batch.get_batch_size(),), 0.5)
    with torch.no_grad():
        ob, os_ = base.diffusion_module.model(noisy, t), spin.diffusion_module.model(noisy, t)
    for k in ("pos", "cell", "atomic_numbers"):
        assert torch.allclose(ob[k], os_[k], atol=1e-6), f"{k} differs at init"
    assert (os_["spin_types"][:, 3] < -1e9).all()
    ok("zero-init equivalence: spin model == mattergen_base on pos / cell / atom logits")

    table = spin.diffusion_module.model.magnetic_table
    known = noisy["atomic_numbers"] <= 100
    nonmag = known & ~table[noisy["atomic_numbers"]]
    assert nonmag.any() and (os_["spin_types"][nonmag, 1:3] < -1e9).all()
    assert torch.allclose(os_["spin_types"][nonmag, 0], torch.zeros(int(nonmag.sum())), atol=1e-6)
    spun = noisy.replace(atomic_numbers=torch.full_like(noisy["atomic_numbers"], 101),
                         spin_types=torch.ones_like(noisy["spin_types"]))
    with torch.no_grad():
        atom_logits = spin.diffusion_module.model(spun, t)["atomic_numbers"]
    assert table[atom_logits.argmax(-1) + 1].all() and (atom_logits[:, ~table[1:102]] < -1e9).all()
    ok("element constraint: no up/down on non-magnetic species; spin-carrying sites only magnetic species")

    spin.train()
    loss, metrics = spin.diffusion_module.calc_loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    assert set(metrics) >= {"pos", "cell", "atomic_numbers", "spin_types", "spin_comp"}
    grads = {n: p.grad.abs().sum().item() for n, p in spin.diffusion_module.named_parameters() if p.grad is not None and ("spin_emb" in n or "out_spin" in n)}
    assert grads and all(g > 0 for g in grads.values()), grads
    ok(f"loss finite {float(loss):.3f}; terms {sorted(metrics)}; gradients reach spin layers")

    # ---------------------------------------------------------------- 5. fine-tune run
    print("[5] 2-epoch fine-tune (CPU)")
    out = tmp / "run"
    run([py, "finetune_spin.py", f"pretrained.model_dir={pre_dir}", f"data.cache_dir={cache}", "train.batch_size=4",
         "train.max_epochs=2", "train.accelerator=cpu", f"output_dir={out}"])
    assert (out / "config.yaml").exists() and (out / "checkpoints" / "last.ckpt").exists()
    ok("fine-tune finished: config.yaml + checkpoints/last.ckpt written")

    # ---------------------------------------------------------------- 6./7. sampling + export
    print("[6-7] reload with MatterGen's loader, reverse diffusion, export")
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.common.utils.eval_utils import load_model_diffusion
    from mattergen_patches.chemgraph_spin import add_spin_placeholder
    from mattergen_patches.export import batch_to_structures
    from common import parse_mcif, write_mcif, magmom_vectors, neel_axis_projection, discretize_spins

    model = load_model_diffusion(MatterGenCheckpointInfo(out, "last")).eval()
    scfg = OmegaConf.load(ROOT / "configs/sampling_spin.yaml")
    n_steps = {c.N for c in model.diffusion_module.corruption.discrete_corruptions.values()}
    assert n_steps == {20}, n_steps
    scfg.sampler_partial.N, scfg.sampler_partial.eps_t, scfg.sampler_partial.n_steps_corrector = 20, 1 / 20, 0
    sampler = instantiate(scfg.sampler_partial)(pl_module=model)
    ds_eval = SpinCrystalDataset.from_spin_cache(str(cache / "train"), [symmetrize_lattice], is_train=False)
    cond = collate([add_spin_placeholder(ds_eval[i]) for i in range(3)])
    mask = {"pos": torch.ones_like(cond["pos"]), "cell": torch.ones_like(cond["cell"])}
    _, mean = sampler.sample(cond, mask)
    vals = set(mean["spin_types"].tolist())
    assert vals <= {0, 1, 2}, vals
    assert torch.allclose(mean["cell"], cond["cell"]) and torch.allclose(mean["pos"], cond["pos"])
    ok(f"reverse diffusion from all-[MASK]: spin labels {sorted(vals)}, no [MASK] left")

    # species AND spins sampled jointly (lattice / positions fixed): the constraint must never break
    table = model.diffusion_module.model.magnetic_table
    cond = collate([add_spin_placeholder(ds_eval[i % len(ds_eval)]) for i in range(12)])
    mask = {"pos": torch.ones_like(cond["pos"]), "cell": torch.ones_like(cond["cell"])}
    n_atoms = n_spins = 0
    for seed in range(10):
        torch.manual_seed(seed)
        for out_batch in sampler.sample(cond, mask):  # both 'sample' and 'mean'
            spinful = (out_batch["spin_types"] == 1) | (out_batch["spin_types"] == 2)
            Z_out = out_batch["atomic_numbers"]
            assert not (spinful & (Z_out <= 100) & ~table[Z_out]).any(), Z_out[spinful]
        n_atoms += len(Z_out)
        n_spins += int(spinful.sum())
    ok(f"joint species+spin sampling: 0 spins on non-magnetic sites ({n_spins} spins on {n_atoms} sites)")

    structs = batch_to_structures(mean)
    assert len(structs) == 3
    for i, (s, spins, masked) in enumerate(structs):
        p = tmp / f"rt_{i}.mcif"
        write_mcif(s, spins.tolist(), p)
        s2 = parse_mcif(p)
        back = discretize_spins(neel_axis_projection(magmom_vectors(s2)))
        # CifWriter groups sites by species, so compare (Z, spin) pairs, not raw order; the Neel
        # projection fixes the global sign, so accept either orientation (Z2 equivalence).
        orig = sorted(zip(s.atomic_numbers, spins.tolist()))
        flip = sorted(zip(s.atomic_numbers, np.where(spins == 1, 2, np.where(spins == 2, 1, 0)).tolist()))
        got = sorted(zip(s2.atomic_numbers, back.tolist()))
        assert got == orig or got == flip, (orig, got)
        assert len(s2) == len(s)
    ok("export round trip: structure -> .mcif -> parse keeps site count and spin pattern (up to Z2)")

    # ---------------------------------------------------------------- 8. evaluation scripts
    print("[8] evaluation scripts on toy altermagnets")
    ev = tmp / "eval"
    run([py, "evaluation/02_filter_and_verify_ssg.py", "--mcif-dir", str(toy), "--out-dir", str(ev)])
    passed = sorted(p.stem for p in (ev / "passed").glob("*.mcif"))
    assert passed == ["CoF2", "CrSb", "MnF2", "MnTe", "RuO2"], passed
    run([py, "evaluation/03_export_vasp_dft.py", "--passed-dir", str(ev / "passed"), "--out-dir", str(tmp / "dft")])
    assert (tmp / "dft" / "MnTe" / "INCAR").exists() and (tmp / "dft" / "MnTe" / "POSCAR").exists()
    ok("evaluation/02 keeps 5 true altermagnets, drops FM + translation-AFM; evaluation/03 writes VASP inputs")
    run([py, "evaluation/04_analyze_generated.py", "--mcif-dir", str(ev / "passed"), "--cache-dir", str(cache)])
    assert (ev / "analysis.csv").exists()
    ok("evaluation/04 (novelty / prototype / charge-balance analysis) runs on the passed structures")

    print(f"\nALL {len(PASSED)} CHECK GROUPS PASSED")
    if args.keep:
        print(f"artifacts kept in {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
