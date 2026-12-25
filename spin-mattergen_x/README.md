# Spin-augmented MatterGen

Native joint generation of **(lattice L, fractional coordinates X, chemical species A, per-site spin S)**
for collinear altermagnets, by fine-tuning Microsoft's `mattergen_base` with one extra discrete
(D3PM) diffusion channel for spins.

Spin label per atom site: `0` non-magnetic, `1` spin-up, `2` spin-down, `3` = `[MASK]` (the
absorbing state of the discrete diffusion, never present in data).

```
data (S1-S6) --> 01 fetch --> 02 standardize+verify --> 03 dedup+split --> 04 MatterGen cache
                                                                               |
              mattergen_base checkpoint ------> finetune_spin.py <-------------+
                                                       |
                  evaluation/01 generate .mcif --> 02 verify spin space group --> 03 VASP inputs
```

**New here? Start with `GUIDE.md`**: the ordered runbook (fetch → prepare → install → train / tune / test).
This README is the reference: every step in detail, hyper-parameter table, troubleshooting.

---

## 0. Read this first: what is verified and what is not

Everything below was developed against the **real MatterGen source** (commit
`45a7a56240f4dfc323f692f0e838b9c6d47f4874`, package version 1.0.3) and tested on a CPU machine
with torch 2.13.0, pytorch-lightning 2.6.6, pymatgen 2026.10.24, findspingroup 0.16.5.

| Part | Status |
|---|---|
| Data pipeline steps 02, 03, 04 (standardize, dedup/split, cache) | **Tested** on toy altermagnets + real S6 data |
| Step 01 for **S6** (GitHub repo) | **Tested** against the real repository (8 of its 9 structures; see 5.2) |
| Step 01 for **S2** (OPTIMADE download) | **Not testable offline.** Written from the server's source code; has a manual fallback |
| Ingestion of **S1, S3, S4, S5** | Generic ingester **tested**, but I could not inspect those datasets' real file layouts. You supply `.mcif` (or POSCAR+INCAR, converter included) |
| Model surgery (`strict=False` load, zero-init spin embedding) | **Tested**: only 3 new tensors; output identical to the base model at init (max diff 0.0) |
| Loss (5 terms), backward pass, gradients into spin layers | **Tested** |
| Fine-tune loop, checkpointing, `config.yaml`, reload with MatterGen's own loader (strict) | **Tested** (CPU, tiny data) |
| Reverse diffusion of (species, spin) from all-`[MASK]` to labels in {0,1,2} | **Tested** (with lattice/coords held fixed, see below) |
| Export to `.mcif`, SSG verification, VASP input export | **Tested** |
| **Real `mattergen_base` weights** | **Not available to me** (Hugging Face is unreachable from my sandbox). I used a randomly initialised stand-in built from the real config |
| Full unconditional 1000-step sampling of lattice+coords+species+spin | **Not run to completion.** A randomly initialised model cannot denoise a lattice stably, so I could only run it with lattice/coords fixed. With the real pretrained weights it is the same code path MatterGen uses |
| GPU runs, HPC/SLURM, DFT | **Not tested** (templates provided) |

`tests/smoke_test.py` (step 4) re-runs all the tested items on your machine in a few minutes.
**Run it before anything else.**

### Where this differs from the specification, and why

The specification described MatterGen's internals from memory; the real code differs in places.
I followed the real code and kept the intent.

| Spec said | Real MatterGen | What I did |
|---|---|---|
| `ChemGraph.atom_types` | field is `atomic_numbers` | new field `spin_types`; patched `ChemGraph.get_batch_idx` so the diffusion library knows it is per-atom (upstream raises `NotImplementedError` otherwise) |
| `spin_emb` added to `GemNetT`; `out_spin` next to `out_atom` | `GemNetT` has no `out_atom`; atom logits come from `GemNetTDenoiser.fc_atom`; the atom embedding is added *before* the noise-level latent is concatenated | `spin_emb` lives inside `SpinAtomEmbedding` (subclass of upstream `AtomEmbedding`, so pretrained keys still load); `out_spin` lives in `SpinGemNetTDenoiser` next to `fc_atom` |
| `out_spin`: emb x 3 | D3PM needs logits over all 4 classes incl. `[MASK]` | 3-way head, padded with a constant -1e10 logit for `[MASK]` (probability exactly 0) |
| `magnetic_phase == "altermagnetic"` | findspingroup returns `"AFM(Altermagnet)"` | substring test on "altermagnet" |
| a spin-space-group symbol | findspingroup's basic API has no single SSG string | label = `acc_symbol` + `\|` + `msg_symbol` |
| `max_atoms` in the MatterGen config | no such setting in this MatterGen version | enforced in step 03 (`dedup.max_atoms`, default 20) and via the atom-count distribution used for sampling |
| fine-tune with `mattergen-finetune ... adapter.full_finetuning=True` | that adapter path builds its own model and cannot swap in a custom denoiser/corruption | own launcher `finetune_spin.py` (same `key=value` override syntax, via OmegaConf) |
| sampling steps free | the sampler asserts `N` = trained D3PM steps (1000) | `N` is read from the model automatically |
| CIF ingestion via MatterGen | upstream reduces every CIF to a **primitive** cell and has no spin field | step 04 writes MatterGen's cache files directly, keeps the magnetic cell, adds `spin_types.npy` |

**Not implemented** (so you are not surprised): optional conditioning on wave type /
electronic type (spec 4.7: needs new MatterGen property-embedding classes), MLIP pre-relaxation
(spec 5.2 stage 3), and band-structure calculations. The evaluation stops at SSG-verified
candidates plus ready-to-run VASP inputs.

---

## 1. Repository layout

```
spin-mattergen/
├── GUIDE.md                          # ordered end-to-end runbook
├── AUDIT_REPORT.md                   # findings of the first dataset + generation audit, recommended settings
├── README.md                         # reference
├── pyproject.toml
├── finetune_spin.py                  # training launcher
├── configs/
│   ├── data_altermagnets.yaml        # paths, thresholds, dedup/split settings
│   ├── data_dryrun.yaml              # same, but all paths under dryrun/ (for toy data)
│   ├── finetune_spin_mattergen.yaml  # learning rates, loss weights, epochs, ...
│   └── sampling_spin.yaml            # reverse-diffusion sampler (adds the spin predictor)
├── data_pipeline/
│   ├── common.py                     # shared helpers (Neel projection, spin discretisation, findspingroup wrapper)
│   ├── 00_inspect_download.py        # what did I download, and how do I ingest it?
│   ├── 01_fetch_sources.py           # S6 (GitHub), S2 (OPTIMADE), --local ingestion of any folder
│   ├── 01b_fetch_remote_archives.py  # Zenodo records, GitHub repos, data links found inside arXiv papers
│   ├── 01c_standardize_downloads.py  # S1 (FINDSYM logs) / S2 (mCIF+JSON) / any folder -> canonical data/raw/<S>/*.mcif + meta.csv
│   ├── 02_standardize_and_verify.py
│   ├── 03_deduplicate_and_split.py
│   ├── 04_build_mattergen_cache.py
│   ├── 05_audit_dataset.py           # bias audit of the cache (families, truncation, leakage, spin motifs, lattice exactness)
│   ├── symmetry_snap.py              # in-place symmetry snapping (exact angles / a=b / Wyckoff positions), triclinic filter
│   └── convert_vasp_to_mcif.py       # POSCAR+INCAR(MAGMOM) -> .mcif helper
├── mattergen_patches/
│   ├── chemgraph_spin.py             # spin_types field, dataset, Z2 flip
│   ├── gemnet_spin.py                # SpinAtomEmbedding, SpinGemNetT, SpinGemNetTDenoiser
│   ├── d3pm_spin_diffusion.py        # spin D3PM config, SpinMaterialsLoss, L_comp
│   ├── load_pretrained_spin.py       # config surgery, strict=False loading, LR groups
│   └── export.py                     # sampled batch -> pymatgen structures
├── evaluation/
│   ├── 00_test_split_loss.py         # loss on the held-out test split
│   ├── compare_runs.py               # hyper-parameters vs validation / test loss of all runs
│   ├── 01_generate_mcifs.py
│   ├── 02_filter_and_verify_ssg.py
│   ├── 02b_mlip_relax.py             # symmetry-constrained relaxation (MACE-MP-0 / MatterSim, FixSymmetry + FrechetCellFilter)
│   ├── 03_export_vasp_dft.py
│   ├── 04_analyze_generated.py
│   ├── 05_novelty_check.py           # StructureMatcher novelty vs training / reference CIFs / Materials Project
│   └── 06_to_conventional.py         # generated cell -> standard conventional cell (spins carried), keeps both copies       # novelty / copies / prototype bias / charge balance of generated structures
├── scripts/setup_workspace.sh        # clone MatterGen at the tested commit, create venv, install everything
├── scripts/reset_pipeline.sh         # delete derived data from a chosen step on (never inputs / downloads / checkpoints)
├── scripts/show_knobs.sh             # list every setting you may change with its file and current line number
├── slurm/                            # HPC templates (untested on a real cluster)
└── tests/
    ├── make_toy_sources.py
    ├── smoke_test.py                 # model / training / sampling / evaluation checks
    ├── test_fetchers.py              # download + link-discovery + ingestion checks (offline)
    ├── test_standardize.py           # S1 / S2 standardizer checks (synthetic fixtures)
    └── test_symmetry_tools.py        # snapping, constrained relaxation, novelty checks
```

---

## 2. Requirements

* Linux (or macOS for the CPU dry run), **Python 3.12 or 3.13**, `git`, `git-lfs` (only for the LFS download route).
* For real training: one NVIDIA GPU (>= 16 GB recommended; compute capability >= 7.5). The CPU path exists only for testing.
* ~5 GB free disk for the environment, **plus ~0.6 GB per saved checkpoint** (each run keeps `last.ckpt` and one best checkpoint, ~1.2 GB).
* Internet access on the machine that downloads data and the checkpoint.

All commands assume the workspace folder below (the MatterGen clone, this project and your downloads live side by side in it):

```bash
export SPIN_WORK=/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work
echo 'export SPIN_WORK=/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work' >> ~/.bashrc
mkdir -p $SPIN_WORK/downloads
```

---

## 3. Step-by-step

### Step 1. Install MatterGen (the upstream package)

```bash
mkdir -p $SPIN_WORK
cd $SPIN_WORK

# (only if you want the Git-LFS download route for checkpoints in step 3; skip otherwise)
git lfs install

git clone https://github.com/microsoft/mattergen.git
cd mattergen

pip install uv
uv venv .venv --python 3.12
source .venv/bin/activate
```

Now install it. **Choose exactly one** of these lines:

```bash
# (a) modern NVIDIA GPU, driver >= 580 (PyTorch default is CUDA 13.0)
uv pip install -e .

# (b) older GPU / driver < 580 (e.g. V100)
uv pip install -e . --torch-backend=cu126

# (c) CPU only (testing)
uv pip install -e . --torch-backend=cpu
```

Check it works:

```bash
python -c "import mattergen, torch; print('mattergen OK | torch', torch.__version__, '| cuda', torch.cuda.is_available())"
```

Expected: a line starting with `mattergen OK`. (`cuda False` is fine on CPU-only machines.)

> I tested with commit `45a7a56`. If a later MatterGen commit changes internals, check out that commit:
> `git checkout 45a7a56240f4dfc323f692f0e838b9c6d47f4874` (run before the `uv pip install` line).

### Step 2. Install this project into the same virtual environment

Unpack the archive next to `mattergen` and install it:

```bash
cd $SPIN_WORK
unzip spin-mattergen.zip          # creates $SPIN_WORK/spin-mattergen
cd spin-mattergen
source ../mattergen/.venv/bin/activate    # skip if the venv is already active
uv pip install -e .
```

Check:

```bash
python -c "import mattergen_patches, findspingroup; print('spin-mattergen OK')"
```

All commands from here on are run **from `$SPIN_WORK/spin-mattergen`** with the venv active.

### Step 3. Get the `mattergen_base` checkpoint

Pick one route.

**Route A: Hugging Face (simplest).** Download once and print the folder:

```bash
python -c "from mattergen.common.utils.data_classes import MatterGenCheckpointInfo as M; print(M.from_hf_hub('mattergen_base').model_path)"
```

It prints a directory (inside your Hugging Face cache). Copy it into a variable:

```bash
export MATTERGEN_BASE="<paste the printed directory here>"
ls "$MATTERGEN_BASE" "$MATTERGEN_BASE/checkpoints"
```

You must see `config.yaml` and `checkpoints/last.ckpt`. On a cluster whose compute nodes have no
internet, run this step on the login node and use the printed path in your jobs.

**Route B: Git LFS (from the cloned repository).**

```bash
cd $SPIN_WORK/mattergen
git lfs pull -I checkpoints/mattergen_base --exclude=""
cd $SPIN_WORK/spin-mattergen
export MATTERGEN_BASE=$SPIN_WORK/mattergen/checkpoints/mattergen_base
ls -la "$MATTERGEN_BASE/checkpoints"
```

`last.ckpt` must be tens/hundreds of MB. If it is only ~130 bytes it is an LFS pointer and the
pull did not work (loading it later fails with `invalid load key, 'v'`).

### Step 4. Smoke test (do this before anything else)

```bash
python tests/smoke_test.py
```

It takes about 2-5 minutes on a CPU, needs no data and no checkpoint, and deletes its temporary
files. Expected ending:

```
  [PASS] cache built (...)
  [PASS] strict=False load: only spin_emb.weight, out_spin.weight, out_spin.bias are new
  [PASS] zero-init equivalence: spin model == mattergen_base on pos / cell / atom logits
  [PASS] loss finite ...; gradients reach spin layers
  [PASS] fine-tune finished: config.yaml + checkpoints/last.ckpt written
  [PASS] reverse diffusion from all-[MASK]: ...
  [PASS] export round trip: ...
  [PASS] evaluation/02 keeps 5 true altermagnets, ...
ALL 8 CHECK GROUPS PASSED
```

If it cannot find the MatterGen base config it tells you; pass it explicitly:

```bash
python tests/smoke_test.py --base-config $SPIN_WORK/mattergen/checkpoints/mattergen_base/config.yaml
```

Do **not** continue if any check fails; see section 5.

### Step 5. Build the dataset

#### 5.1 Optional dry run of the data pipeline on toy data (1 minute)

Uses 7 textbook structures (MnTe, CrSb, RuO2, MnF2, CoF2 + a ferromagnet and a translation-AFM as
negatives) and writes only under `dryrun/`:

```bash
python tests/make_toy_sources.py dryrun/toy
python data_pipeline/01_fetch_sources.py --config configs/data_dryrun.yaml --local S3=dryrun/toy
python data_pipeline/02_standardize_and_verify.py --config configs/data_dryrun.yaml
python data_pipeline/03_deduplicate_and_split.py --config configs/data_dryrun.yaml
python data_pipeline/04_build_mattergen_cache.py --config configs/data_dryrun.yaml
cat dryrun/data/interim/rejected.csv
```

Expected: `kept 5 / 7`; `rejected.csv` lists `NEG_FM` and `NEG_translation_AFM`. (You may see
harmless pymatgen messages "No magnetic symmetry detected, using primitive symmetry.")

You can also dry-run the fine-tuning on a laptop (needs step 3 done):

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" data.cache_dir=dryrun/cache \
  train.batch_size=2 train.max_epochs=2 train.accelerator=cpu output_dir=outputs/dryrun
```

Delete the dry-run files afterwards: `rm -rf dryrun outputs/dryrun`.

#### 5.2 Source S6: MatAltMag generative-discovery data (automatic, tested)

```bash
python data_pipeline/01_fetch_sources.py --sources s6
```

This clones `github.com/jiwon23213/altermagnet-discovery-data` into `data/external/` and writes
`data/raw/S6/*.mcif` + `meta.csv`.

Expected: `[S6] wrote 8 magnetic CIFs`. The specification says 27 structures, but the public repository only
ships site moments for 9 structures (the 8 final candidates + `gen_10_108`), and one of them
(`gen_37_193`) is skipped on purpose because its CSV atom order differs from its CIF atom order,
so moments cannot be matched safely. Step 02 will later reject one more (`gen_13_374`):
findspingroup classifies its relaxed geometry as a plain antiferromagnet at every tolerance I tried.

#### 5.3 Source S2: Anyterial altermagnet database (automatic attempt, **untested**)

```bash
python data_pipeline/01_fetch_sources.py --sources s2
```

This asks the database's OPTIMADE API for all structure ids and downloads each `structure.mcif`.
I could not reach that server from my sandbox, so this part is written from the server's source code and
may need adjusting. If it prints an error, download the `.mcif` files manually from the website
(each material page offers `structure.mcif`) into a folder, e.g. `$SPIN_WORK/downloads/S2/`, and ingest
that folder as in 5.4:

```bash
python data_pipeline/01_fetch_sources.py --local S2=$SPIN_WORK/downloads/S2
```

You can point to a different server address with `--s2-base https://.../optimade/amdb`.

#### 5.4 Sources S1, S3, S4, S5 (and S2's Zenodo record): download, inspect, ingest

First try the download helper (it reads the paper / Zenodo record, see `GUIDE.md` Phase C for the full procedure):

```bash
python data_pipeline/01b_fetch_remote_archives.py --source S5
python data_pipeline/00_inspect_download.py data/external/S5 --label S5
```

Note: the S4 GitHub URL in the specification (`ARGO-SISSA/AiiDA-altermagnets`) returned HTTP 404 when checked.
If you prefer to download by hand, the manual route follows.

For each of the four datasets, download the data from the paper's data link (Zenodo, GitHub, or
supporting information) into a separate folder, for example:

```
$SPIN_WORK/downloads/S1/   (Zhou/Wan high-throughput set)
$SPIN_WORK/downloads/S3/   (metallic d-wave set)
$SPIN_WORK/downloads/S4/   (2D AiiDA set)
$SPIN_WORK/downloads/S5/   (Cui unconventional AFM set)
```

The pipeline needs **one `.mcif` file per material** (a magnetic CIF containing site moments).

* If you have `.mcif` files: put them in the folder (sub-folders are fine).
* If you have VASP folders (one folder per material with `POSCAR`/`CONTCAR` and an `INCAR` whose
  `MAGMOM` lists one moment per atom in POSCAR order), convert them:

  ```bash
  python data_pipeline/convert_vasp_to_mcif.py --in-dir $SPIN_WORK/downloads/S1_vasp --out-dir $SPIN_WORK/downloads/S1
  ```

* Optional metadata: put a `meta.csv` in the folder with the columns
  `file,wave_type,electronic_type,band_gap_ev,dimensionality`, where `file` is the file name without `.mcif`,
  `wave_type` is `d-wave`/`g-wave`/`i-wave`, and `dimensionality` is `3D` or `2D`. Missing
  values are fine: the wave type is then determined by findspingroup, the electronic type becomes `unknown`.

Ingest each folder (use the source label the dataset has in `configs/data_altermagnets.yaml`;
S4 is registered as 2D automatically):

```bash
python data_pipeline/01_fetch_sources.py --local \
    S1=$SPIN_WORK/downloads/S1 \
    S3=$SPIN_WORK/downloads/S3 \
    S4=$SPIN_WORK/downloads/S4 \
    S5=$SPIN_WORK/downloads/S5
```

Each folder lands in `data/raw/<S>/`. Files that cannot be parsed are listed and skipped.
You can run step 01 several times; later runs add to `data/raw/`.

> Do **not** use `S3=dryrun/toy` here: that was only for the dry run.

#### 5.5 Standardize and verify the spin space group

```bash
python data_pipeline/02_standardize_and_verify.py
# many structures? use several CPU cores:
# python data_pipeline/02_standardize_and_verify.py --workers 8
```

For each structure this (1) parses the magnetic cell without reducing it to a primitive cell,
(2) projects the moment vectors onto the principal Néel axis, (3) labels sites 0/1/2 with the
0.3 µB threshold, (4) runs **findspingroup** on the idealised ±3/0 µB structure and keeps only
altermagnets, recording the spin-space-group label and the wave class. It takes a few seconds per
structure. Output: `data/interim/standardized.parquet` and **`data/interim/rejected.csv`**
(every dropped entry with the reason: read it).

If many structures fail with a symmetry-tolerance error, raise `standardize.space_tol` (e.g. 0.05)
in `configs/data_altermagnets.yaml` and re-run.

#### 5.6 Deduplicate, Niggli-reduce, split

```bash
python data_pipeline/03_deduplicate_and_split.py
```

Duplicates across sources are removed by (reduced formula, space group, spin space group, atom
count), so magnetic polymorphs with different spin space groups are kept. The lattice is
Niggli-reduced (basis change only; the script asserts that species, spins and volume are
unchanged). Structures with more than `dedup.max_atoms` (20) atoms are dropped. The split is
80/10/10 **by formula**, so polymorphs of one material never leak between train and test.
Output: `data/processed/altermagnets_master.parquet` and `split_summary.json` (read it: counts per
source, wave type and atom number).

Expected size: the specification anticipates ~750 structures; **your actual number depends on what
you ingested**, and the script prints it. You need at least 3 distinct formulas.

#### 5.7 Build MatterGen's cache

```bash
python data_pipeline/04_build_mattergen_cache.py
```

Writes `datasets/cache/altermagnets/{train,val,test}/` (`pos.npy cell.npy atomic_numbers.npy
num_atoms.npy structure_id.npy spin_types.npy`) and `dataset_stats.json` (mean atom density and
the atom-count distribution used when sampling). Confirm:

```bash
ls datasets/cache/altermagnets/train
cat datasets/cache/altermagnets/dataset_stats.json
```

### Step 6. Fine-tune

#### 6.1 First real run (single GPU)

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_001
```

(Leave out `pretrained.model_dir=...` to let the script download from Hugging Face itself.)

What you should see at the start:

```
newly initialised keys (strict=False):
    diffusion_module.model.gemnet.atom_emb.spin_emb.weight
    diffusion_module.model.out_spin.weight
    diffusion_module.model.out_spin.bias
parameters: 44.57 M total, 3587 new spin parameters, rest pretrained
```

If any *other* key is listed, or the script raises "Pretrained checkpoint has keys the spin model
does not use", stop: the checkpoint and config do not match (see section 5).

Per epoch it logs `loss_val` and one value per term: `pos`, `cell`, `atomic_numbers`,
`spin_types` (spin diffusion loss) and `spin_comp` (the compensation regulariser).
Outputs in `outputs/spin_finetune/run_001/`:

```
config.yaml                      # required for sampling
checkpoints/last.ckpt            # latest epoch
checkpoints/epoch=...-loss_val=....ckpt   # best validation loss
logs/version_0/metrics.csv       # all metrics
```

Resume an interrupted run:

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_001 \
  train.resume_from=outputs/spin_finetune/run_001/checkpoints/last.ckpt
```

Use Weights & Biases instead of CSV logging: `pip install wandb`, `wandb login`, then add `train.logger=wandb`.
Multi-GPU: `train.devices=4 train.strategy=ddp_find_unused_parameters_true`.

#### 6.2 On an HPC cluster (SLURM)

Edit the marked lines (partition, modules, venv path) in `slurm/finetune.sbatch`, then:

```bash
sbatch slurm/finetune.sbatch
# a second run with another name and a changed hyper-parameter:
RUN_NAME=run_002 sbatch slurm/finetune.sbatch model.lr_spin=1e-4
squeue -u $USER
tail -f slurm-spin-mattergen-ft-<jobid>.out
```

Recommended workflow: run steps 4 and 5.1 on your laptop first, then the same commands on the cluster.

#### 6.3 Comparing runs when you change hyper-parameters

Every run writes its metrics to its own folder, so change one value at a time and give each run its own `output_dir`:

```bash
for LR in 1e-4 3e-4 1e-3; do
  python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" \
    model.lr_spin=$LR output_dir=outputs/spin_finetune/lrspin_${LR}
done
```

Then compare the best validation loss of all runs:

```bash
python - <<'EOF'
import pandas as pd, glob
for f in sorted(glob.glob("outputs/spin_finetune/*/logs/version_*/metrics.csv")):
    d = pd.read_csv(f); v = d.dropna(subset=["loss_val"])
    i = v["loss_val"].idxmin()
    print(f"{f.split('/')[2]:<28} best loss_val {v.loc[i,'loss_val']:.3f}  (spin {v.loc[i,'spin_types_val']:.3f}, comp {v.loc[i,'spin_comp_val']:.4f})  epoch {int(v.loc[i,'epoch'])}")
EOF
```

Validation loss alone does not decide quality; the real test is the **fraction of generated
structures that pass the spin-space-group check** (step 8) for each run.

#### 6.4 What you can tune (all in `configs/finetune_spin_mattergen.yaml`, override on the command line)

| Key | Default | Effect |
|---|---|---|
| `model.lr_spin` | 3e-4 | learning rate of the new layers (`spin_emb`, `out_spin`) |
| `model.lr_backbone` | 5e-5 | learning rate of all pretrained weights; lower = more pretrained knowledge kept |
| `model.lambda_spin` | 1.0 | weight of the spin diffusion loss relative to the chemistry loss |
| `model.lambda_comp` | 0.25 | weight of the sublattice-compensation penalty; `0` disables it |
| `model.warmup_fraction`, `model.min_lr_ratio` | 0.05, 0.01 | linear warm-up then cosine decay |
| `model.weight_decay` | 0.0 | AdamW weight decay |
| `train.batch_size` | 32 | 32 or 64; lower it if the GPU runs out of memory |
| `train.max_epochs` | 200 | spec suggests 150-300 for ~750 structures |
| `train.gradient_clip_val` | 0.5 | clip by value |
| `data.z2_spin_flip` | true | 50% global up/down swap on training samples |
| `train.seed` | 42 | seed |
| `standardize.spin_threshold_mub` (data config) | 0.3 | moment below which a site counts as non-magnetic |
| `standardize.include_dimensionality` (data config) | `["3D","2D"]` | set `["3D"]` to drop the 2D monolayers (vacuum cells) |
| `dedup.max_atoms` (data config) | 20 | largest cell kept (rerun steps 03 and 04 after changing) |
| `split.seed` (data config) | 42 | train/val/test split seed |

Fixed by the pretrained model (do not change): the 1000 diffusion steps, the GemNet architecture
(hidden size 512), the lattice parametrisation.

### Step 7. Generate candidates

```bash
python evaluation/01_generate_mcifs.py \
  --model-dir outputs/spin_finetune/run_001 \
  --out-dir results/run_001 \
  --num-samples 64 --batch-size 16
```

Start with 64 to check things, then raise `--num-samples` (e.g. 1024). Options: `--load-epoch best`
(or an epoch number) to use another checkpoint, `--seed`, `--num-atoms-dist alex` to use MatterGen's
generic atom-count distribution instead of the training set's.

Output: `results/run_001/mcif/gen_<i>.mcif` (initial moments +3 / -3 / 0 µB for spin 1 / 2 / 0) and
`manifest.csv`. The number of reverse-diffusion steps (1000) is read from the model.

### Step 8. Verify the spin space group (the headline metric)

```bash
python evaluation/02_filter_and_verify_ssg.py \
  --mcif-dir results/run_001/mcif --out-dir results/run_001/verified --workers 4
```

Prints a funnel, for example:

```
generated                      : 1024
+ geometry (min dist >= 1.0 A) : ...
+ sublattice-balanced          : ...
+ spin-space-group altermagnet : ...   (xx.x% of generated)
  of which unique by SSG key   : ...
```

`results/run_001/verified/candidates.csv` has one row per structure (all flags, wave type, spin-space-group
label); `results/run_001/verified/passed/` holds the structures that passed every stage.
Use `--min-dist 0` to disable the geometry check, `--space-tol 0.05` for a looser symmetry tolerance.

### Step 8b. Snap, relax, check novelty (recommended before any DFT)

Step 8 now **snaps every generated structure to exact symmetry first** (angles 90/90/120, a = b, Wyckoff positions; triclinic parents rejected)
and classifies the snapped structure; its `passed/` folder contains the snapped structures. Then:

```bash
pip install mace-torch                                  # once; weights download automatically on first use
python evaluation/02b_mlip_relax.py --passed-dir results/run_001/verified/passed --out-dir results/run_001/relaxed --model mace
python evaluation/05_novelty_check.py --mcif-dir results/run_001/relaxed/passed --cache-dir datasets/cache/altermagnets \
    --out-dir results/run_001/novelty --candidates results/run_001/verified/candidates.csv --master data/processed/altermagnets_master.parquet
```

Lattice lengths/angles of the snapped and relaxed structures are written with **4 decimals** (equal values unified first, so `a = b` is identical in the file; angles exactly 90 / 120),
fractional coordinates that are k/2, k/3, k/4, k/6, k/8, k/12, k/24 stay exact rationals and the rest are rounded to 6 decimals (`--decimals-lattice`, `--decimals-frac`, `--no-round`).

Conventional cells (keeps both the generated cell and the standard conventional cell, spins carried over):

```bash
python evaluation/06_to_conventional.py --in-dir results/run_001/novelty/novel --out-dir results/run_001/cells
# -> cells/primitive/ (as generated)   cells/conventional/   cells/conversion.csv
```

Full explanation, options, measured behaviour and limits: `GUIDE.md` section E4c. Step 9 below should then use `results/run_001/novelty/novel` (or `results/run_001/cells/conventional`).

### Step 9. Export VASP inputs (optional, for DFT validation)

```bash
python evaluation/03_export_vasp_dft.py \
  --passed-dir results/run_001/verified/passed \
  --out-dir results/run_001/dft --ldau
# add --static for single points instead of a full relaxation
```

For each structure a folder with `POSCAR`, `INCAR` (spin-polarised, `MAGMOM` = +-3 / 0 µB in POSCAR
order, PBE, ENCUT 520, ISIF 3 relaxation), `KPOINTS` (Gamma-centred, 1000 k-points per reciprocal atom) and
`POTCAR_ORDER.txt`. **POTCAR files are licensed and are not generated.** Build one per structure
from your own VASP pseudopotential library, in the order listed:

```bash
cd results/run_001/dft/gen_17                   # one structure folder
cat $VASP_PP_PATH/Mn_pv/POTCAR $VASP_PP_PATH/Te/POTCAR > POTCAR    # elements in POTCAR_ORDER.txt order
```

(`$VASP_PP_PATH` and the pseudopotential names are specific to your installation.) `--ldau` adds
Materials-Project-style Hubbard U values (Co 3.32, Cr 3.7, Fe 5.3, Mn 3.9, Mo 4.38, Ni 6.2, V 3.25, W 6.2) for
structures containing O or F. Check these settings against your own DFT protocol before using the results.

A cluster template for steps 7-9 in one job is `slurm/generate.sbatch`
(`RUN_NAME=run_001 NUM_SAMPLES=1024 sbatch slurm/generate.sbatch`).

---

## 4. How the method is implemented (short)

* **Data:** each structure is `(lattice, frac coords, atomic numbers, spin_types)`; spins come from the Néel-axis
  projection of the moments, discretised with 0.3 µB. Magnetic supercells are kept (no primitive-cell reduction).
* **Model:** `h_i = atom_emb(Z_i) + spin_emb(s_i)`, `spin_emb` zero-initialised so the fine-tuned model *starts as*
  `mattergen_base`; extra head `out_spin` (3 logits, `[MASK]` logit fixed to -1e10).
* **Diffusion:** a second absorbing-state D3PM (`dim = 4`, mask = 3, same schedule and 1000 steps as the atom types), so chemistry and spin
  are denoised jointly with lattice and coordinates.
* **Loss:** MatterGen's three terms + `lambda_spin` * spin D3PM loss + `lambda_comp` * L_comp, where
  `L_comp = mean over crystals of sum over elements ( sum_sites [p_up - p_down] )^2`, which pushes every element's
  up and down site counts to balance (compensated, altermagnet-like order).
* **Augmentation:** every training sample is globally spin-flipped (1<->2) with probability 0.5 (time-reversal equivalence).
* **Optimiser:** AdamW, `lr_spin` for new layers and `lr_backbone` for pretrained weights, 5% warm-up then cosine decay.

---

## 4b. Changing settings, iterating, starting over

Full tables with file and line numbers: **`GUIDE.md` Phase G**. The three things you will touch most:

| What | Where (shipped line numbers; `bash scripts/show_knobs.sh` prints the current ones) |
|---|---|
| **atom cap of the dataset** | `configs/data_altermagnets.yaml` line **37** `max_atoms`; then `python data_pipeline/03_deduplicate_and_split.py` and `python data_pipeline/04_build_mattergen_cache.py` |
| training: batch size / epochs / learning rates / loss weights | `configs/finetune_spin_mattergen.yaml` lines 27 / 28 / 19 (`lr_backbone`) and 18 (`lr_spin`) / 23 and 24, or command-line overrides such as `model.lr_backbone=2e-5` |
| generation: number, checkpoint, cell sizes | `python evaluation/01_generate_mcifs.py ... --num-samples 1000 --load-epoch best --num-atoms-range 6 32` (defaults at lines 52, 60, 56 of that script) |

Recommended values for the next run: `batch_size=16`, `max_epochs=100`, `lr_backbone=2e-5`, `lambda_comp=0.1`, `max_atoms=32`, `balance.alpha=0.5` (reasoned from the audit, not benchmarked: `AUDIT_REPORT.md` section 5).

Start over with the `mattergen_base` checkpoint: `bash scripts/reset_pipeline.sh dataset` deletes the derived dataset, all trainings and all generation/novelty results (and asks first; `--dry-run` lists
without deleting; `generation`, `training`, `dataset`, `everything` choose how deep). It never touches `$SPIN_WORK/downloads`, `data/external`, MatterGen or its checkpoint. Then re-run steps 02-04, 05, training and generation (`GUIDE.md` G5).

---

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: mattergen_patches` | run `uv pip install -e .` inside this folder with the venv active (step 2) |
| `ModuleNotFoundError: mattergen` | the MatterGen venv is not active; `source $SPIN_WORK/mattergen/.venv/bin/activate` |
| `invalid load key, 'v'` when loading the checkpoint | `last.ckpt` is a Git-LFS pointer; redo step 3 |
| `Pretrained checkpoint has keys the spin model does not use` / `... non-spin keys missing` | the checkpoint is not the `mattergen_base` that matches the config next to it, or the MatterGen commit differs (see step 1 note) |
| `OSError: No space left on device` during training | each checkpoint is ~0.6 GB; free disk or point `output_dir` to a bigger volume |
| CUDA out of memory | lower `train.batch_size` (16, 8) |
| `split 'val' is empty` / `need >= 3 distinct formula groups` | too little data after filtering; check `data/interim/rejected.csv` and `split_summary.json` |
| Step 02 rejects almost everything as "not an altermagnet" | read `rejected.csv`; for relaxed (noisy) geometries raise `standardize.space_tol` to ~0.05; check that moments are collinear and in the file |
| `AssertionError` at sampler construction | `N` must equal the model's trained step count; do not edit `num_steps` in `config.yaml` of a pretrained-based run |
| `RuntimeError: max(): Expected reduction dim ...` or `index 0 is out of bounds` while sampling | a sampled lattice diverged so the GemNet neighbour graph became empty. I only saw this with *untrained* stand-in weights; with a trained model try another `--seed` or a smaller `--batch-size`, and if it persists keep the log |
| `SpaceToleranceDegeneracyError` in the `error` column of `candidates.csv` | findspingroup could not settle the symmetry at that tolerance; try `--space-tol 0.05` |
| Every generated structure fails the balance check | train longer, raise `model.lambda_comp`, or check that the training data really is compensated (`split_summary.json`, step 03 prints the count) |

---

## 6. Data formats (reference)

`data/processed/altermagnets_master.parquet` columns: `am_id, source, formula_reduced, dimensionality, wave_type,
electronic_type, band_gap_ev, space_group_number, spin_space_group, n_atoms, lattice_matrix (3x3),
atomic_numbers, species, frac_coords (n x 3), magmoms_scalar, spin_types, split`.

MatterGen cache per split: `pos.npy` (total_atoms x 3, fractional), `cell.npy` (n x 3 x 3), `atomic_numbers.npy`,
`num_atoms.npy`, `structure_id.npy`, `spin_types.npy` (total_atoms, values 0/1/2, aligned with `atomic_numbers.npy`).

Spin labels in generated `.mcif` files are written as collinear moments +3.0 / -3.0 / 0.0 µB along z.
