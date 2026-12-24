# End-to-end guide: data → MatterGen → spin changes → train / tune / test

This is the ordered runbook for your plan. Each phase says **which file does the work**, the
exact commands, what you should see, and what to do if it does not match. Reference tables
(hyper-parameters, troubleshooting, formats) live in `README.md`.

## Your workspace (set this once)

Everything lives in one folder, `/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work`:

```
/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work/
├── mattergen/          # the MatterGen clone + its virtual environment (.venv) + checkpoints   (Phase A)
├── spin-mattergen/     # this project: scripts, configs, data/, datasets/, outputs/, results/
└── downloads/          # your manual downloads: S1/, S2/ ...   (never deleted by scripts/reset_pipeline.sh)
```

```bash
export SPIN_WORK=/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work
echo 'export SPIN_WORK=/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work' >> ~/.bashrc      # so every new shell knows it
mkdir -p $SPIN_WORK/downloads
```

All commands below use `$SPIN_WORK`. Every shell for this project starts with:

```bash
source $SPIN_WORK/mattergen/.venv/bin/activate
cd $SPIN_WORK/spin-mattergen
export MATTERGEN_BASE="<folder printed by README step 3>"     # the mattergen_base checkpoint (add it to ~/.bashrc as well)
```

All commands are run from the project folder `$SPIN_WORK/spin-mattergen` with the MatterGen virtual
environment active, unless a step says otherwise.

---

## 0. How your plan maps onto this project (read once)

| Your step | Where it happens | Notes |
|---|---|---|
| Fetch data with a script per source | `data_pipeline/01_fetch_sources.py`, `data_pipeline/01b_fetch_remote_archives.py`, `data_pipeline/00_inspect_download.py` | S6 is fully automatic and tested. S1-S5 are located inside Zenodo records / arXiv papers; the scripts download them, but **I could not see those files**, so an inspection step decides how to ingest them (Phase C) |
| Prepare a MatterGen-ready dataset | `data_pipeline/02`, `03`, `04` | all tested |
| Clone the MatterGen repo | `scripts/setup_workspace.sh` (or README step 1) | pinned to the tested commit `45a7a56` |
| Make the spin changes in MatterGen | `mattergen_patches/` + `finetune_spin.py` + `configs/` | **MatterGen's own files are not edited**, see below |
| Train / tune / test | `finetune_spin.py`, `evaluation/00_test_split_loss.py`, `evaluation/compare_runs.py`, `evaluation/01-03` | train, tune, test loss and generation quality |

### Why the MatterGen repository stays unmodified

The spin changes are small *extensions* of MatterGen classes, applied at run time:

| MatterGen behaviour that had to change | Where the change lives |
|---|---|
| `ChemGraph.get_batch_idx` must know the new per-atom field `spin_types` | `mattergen_patches/chemgraph_spin.py` (`apply_chemgraph_patch`, applied automatically on `import mattergen_patches`) |
| atom embedding gets `+ spin_emb(s)` (zero-initialised) | `mattergen_patches/gemnet_spin.py` (`SpinAtomEmbedding`, `SpinGemNetT`) |
| new head `out_spin` next to `fc_atom` | `mattergen_patches/gemnet_spin.py` (`SpinGemNetTDenoiser`) |
| second discrete (D3PM) diffusion for spins | `mattergen_patches/d3pm_spin_diffusion.py` (`spin_corruption_config`) + config surgery in `load_pretrained_spin.py` |
| loss = old terms + spin loss + compensation penalty | `mattergen_patches/d3pm_spin_diffusion.py` (`SpinMaterialsLoss`) |
| dataset with spin labels, Z2 flip augmentation | `mattergen_patches/chemgraph_spin.py` (`SpinCrystalDataset`) |
| checkpoint loading (`strict=False`), differential learning rates | `mattergen_patches/load_pretrained_spin.py` |
| sampler needs a spin predictor | `configs/sampling_spin.yaml` |

Keeping upstream untouched means you can `git pull` / switch MatterGen versions without merge
conflicts, and `git -C $SPIN_WORK/mattergen status` proving "no local edits" makes your results
easy to reproduce. Hydra `_target_` entries in the saved `config.yaml` point at `mattergen_patches`, so
sampling and evaluation work from any folder once the project is installed (`uv pip install -e .`).
If you still want the changes *inside* a MatterGen fork (for example to submit them upstream), say so and
I will produce a patch file against commit `45a7a56`.

---

## Phase A: workspace and installation

**Option 1: automatic** (runs the same commands as README steps 1-2; not run end-to-end by me because it
downloads gigabytes):

```bash
mkdir -p $SPIN_WORK && cd $SPIN_WORK
unzip spin-mattergen.zip
cd spin-mattergen
bash scripts/setup_workspace.sh            # modern GPU (driver >= 580)
# bash scripts/setup_workspace.sh cu126    # older GPU / driver
# bash scripts/setup_workspace.sh cpu      # CPU only
```

**Option 2: manual**: follow README **Step 1** and **Step 2**.

Either way, afterwards in every new shell:

```bash
source $SPIN_WORK/mattergen/.venv/bin/activate
cd $SPIN_WORK/spin-mattergen
```

Verify MatterGen is untouched and the project is importable:

```bash
git -C $SPIN_WORK/mattergen status --short        # prints nothing
python -c "import mattergen_patches; print('patches active')"
```

## Phase B: checkpoint and smoke test

1. Get `mattergen_base`: README **Step 3** (Hugging Face route prints a folder; export it):

   ```bash
   export MATTERGEN_BASE="<folder printed by README step 3>"
   ls "$MATTERGEN_BASE" "$MATTERGEN_BASE/checkpoints"      # config.yaml + checkpoints/last.ckpt
   ```

2. Run the tests (no data or checkpoint needed):

   ```bash
   python tests/smoke_test.py          # model + training + sampling + evaluation (8 check groups)
   python tests/test_fetchers.py       # download / link-discovery / ingestion logic (offline)
   ```

   Expected: `ALL 8 CHECK GROUPS PASSED` and `ALL FETCHER TESTS PASSED`. **Stop and fix before continuing if not.**

## Phase C: fetch the data (one command block per source)

### How the fetching works

* `01b_fetch_remote_archives.py` downloads and unpacks into `data/external/<S>/` (Zenodo files with md5 check,
  GitHub clones, or, for papers, it **reads the paper, extracts every data link and downloads the Zenodo/GitHub
  ones**; Materials Cloud / figshare / OSF links are printed for manual download).
* `00_inspect_download.py` reports what you got and prints the exact ingestion command.
* `01_fetch_sources.py --local S?=<folder>` copies every **magnetic** CIF (`.mcif`, or a `.cif` containing site
  moments) into `data/raw/<S>/`.

The locators (taken from your specification) are registered in `configs/data_altermagnets.yaml`.

| Source | Locator used | Fetch command | Status |
|---|---|---|---|
| S1 Zhou/Wan | arXiv 2601.01617, website magdatabase.nju.edu.cn | **manual download**, then C0 | files are FINDSYM logs; handled by `01c` (tested on your samples) |
| S2 amdb | website altermagnets.anyterial.se | **manual download**, then C0 | handled by `01c` (tested on your samples + JSON dumps) |
| S3 metallic d-wave | arXiv 2609.14051 | `--source S3` | untested against the real paper |
| S4 AiiDA 2D | arXiv 2608.02925 | `--source S4` | **the GitHub URL in your spec, `ARGO-SISSA/AiiDA-altermagnets`, returned HTTP 404 when I checked**; the Materials Cloud entry in the spec is only the site homepage. The paper's data-availability section is the way to the real location |
| S5 Cui | Zenodo 10.5281/zenodo.21205959, arXiv 2606.00409 | *(nothing to fetch)* | **checked on a real download: the Zenodo record is only figure source data (OriginLab `.opju` files), no structures. S5 (36 of ~871 structures) must come from the paper's supplementary information or another source; skip it for now** |
| S6 MatAltMag | GitHub `jiwon23213/altermagnet-discovery-data` | `01_fetch_sources.py --sources s6` | **tested on the real repository** |

I could only test the download logic against a local imitation of Zenodo/arXiv (the real hosts are blocked
in my environment). If a real fetch fails, the script prints the reason; the manual fallback is always the
same: download the files in a browser into `data/external/<S>/` and continue at the inspect step.

### C0. Your actual plan: S6 (done) + S1 and S2 (manual downloads)

S1 (`magdatabase.nju.edu.cn`) and S2 (`altermagnets.anyterial.se`) are downloaded by hand; the other sources are
not available (see the table above). The two sites deliver **different file formats**, so one script,
`data_pipeline/01c_standardize_downloads.py`, converts both into the single format the rest of the pipeline reads
(`data/raw/<S>/*.mcif` + `meta.csv`):

| | What the files really are | What the script does |
|---|---|---|
| **S1** | FINDSYM output: a text log with the complete atom list and a moment vector per atom, followed by a symmetrised CIF. They are **not** plain CIFs | reads the atom table (and cross-checks it against the CIF section), keeps **one Hubbard-U variant per magnetic configuration** (preference `U_LR`, then `U_LR_half`, then `U_0`), takes electronic type and band gap from `manifest.csv` |
| **S2** | regular P1 magnetic CIFs, one per material | matches files to `manifest_amdb.csv`, skips entries without structure / with partial occupancy, takes wave class, electronic type and band gap from `amdb_entries.json`, and **cross-checks every file against `amdb_structures.json`** (rejects any disagreement) |

Expected layout (paths exactly as in your manifests; the folder names are the `local_path` / `mcif_path` columns):

```
$SPIN_WORK/downloads/S1/manifest.csv
$SPIN_WORK/downloads/S1/altermagnet_mcifs/icsd_000017_K2CoH8C2O10/14_U_0_GM1_P_1.mcif   ...
$SPIN_WORK/downloads/S2/manifest_amdb.csv  amdb_entries.json  amdb_structures.json
$SPIN_WORK/downloads/S2/amdb_mcifs/mcifs_from_amdb/anyt_am-1-1_CrSb.mcif   ...        (dot or underscore after "anyt" both work)
```

```bash
python data_pipeline/01c_standardize_downloads.py --source S1 \
    --in-dir $SPIN_WORK/downloads/S1 --manifest $SPIN_WORK/downloads/S1/manifest.csv

python data_pipeline/01c_standardize_downloads.py --source S2 \
    --in-dir $SPIN_WORK/downloads/S2 --manifest $SPIN_WORK/downloads/S2/manifest_amdb.csv \
    --entries $SPIN_WORK/downloads/S2/amdb_entries.json --structures $SPIN_WORK/downloads/S2/amdb_structures.json
```

Each run prints how many files were written and why others were skipped, and writes `data/raw/<S>/standardize_report.csv`
(one line per manifest row). Then **continue with Phase D** (steps 02-04); no `--local` call is needed for S1/S2.

Things worth knowing about this data:

* **S1 has many rows per material** (your manifest: 1433 files for 509 materials): the same configuration is stored at up to three
  Hubbard-U values, and *the spin pattern can differ between U variants* (for one real example, U_0 had moments on Ni and Nb,
  U_LR only on Nb). The default keeps the self-consistent U (`U_LR`). Use `--keep-all-u` to keep every variant (more data, more
  near-duplicates; step 03 removes exact duplicates by spin space group), or `--u-priority U_0,U_LR,U_LR_half` to change the preference.
* **S2 is already collinear** for all 168 structures (also the "noncollinear-derived" ones), so the collinearity check
  of step 02 removes none of them.
* **The wave class** (d / g / i) is recomputed by findspingroup for *all* sources so labels are consistent; the source's own label is
  kept in the column `wave_type_source` (e.g. amdb calls MnTe "d-wave", findspingroup says g-wave; 3 of 75 tested S2 entries differ).
* **Cell size is the main limit on dataset size.** Step 03 drops structures above `dedup.max_atoms`. Measured on your S2 set
  (168 structures, median 28 atoms):

  | `max_atoms` | 20 (default) | 24 | 28 | 32 | 40 | 48 |
  |---|---|---|---|---|---|---|
  | S2 structures kept | 66 (39%) | 77 (46%) | 90 (54%) | 114 (68%) | 135 (80%) | 138 (82%) |

  `mattergen_base` was trained on cells of at most 20 atoms, so larger cells are outside its pretraining range and cost more
  memory per step. A reasonable first choice is 32; set it in `configs/data_altermagnets.yaml` (`dedup.max_atoms`) **before**
  step 03 and keep sampling consistent (step 04 stores the atom-count distribution that generation uses).

### C1. S6 (automatic, tested)

```bash
python data_pipeline/01_fetch_sources.py --sources s6
```

Expect `[S6] wrote 8 magnetic CIFs` (see README 5.2 for why not 27).

### C2. S2, S1, S3, S4: repeat this block for each source (S5 is skipped, see the table above)

Replace `S5` by the source label (the examples use `S5` only as a placeholder). Run them one at a time and read the output of each.

```bash
# 1) download + unpack
python data_pipeline/01b_fetch_remote_archives.py --source S5

# 2) look at what arrived
python data_pipeline/00_inspect_download.py data/external/S5 --label S5
```

Read the last lines of the inspection ("recommended next step"):

* **"Magnetic CIFs found"** → run the printed command, i.e.

  ```bash
  python data_pipeline/01_fetch_sources.py --local S5=data/external/S5
  ```

* **"VASP folders with MAGMOM found"** → run the two printed commands (`convert_vasp_to_mcif.py`, then `--local`).
* **"No ready-made route matches"** → the moments are in a table / JSON / database file. Copy the full
  inspection report to me; with the real layout in front of me I can write an exact parser for that source.
  (If a dataset only exists as a table inside a PDF, it cannot be used automatically.)

For S2 you can additionally try the live database download (untested, falls back with a clear message):

```bash
python data_pipeline/01_fetch_sources.py --sources s2
```

For S4, if the first `--source S4` run did not find a repository or archive, open
`data/external/S4/links_from_arxiv_2608.02925.json`: it lists everything the script found in the paper. Download any
Materials Cloud record it lists in the browser into `data/external/S4/`, then run the inspect step. S4 is registered as
2D, so those structures are tagged 2D automatically (README 6.4 explains how to exclude them).

### C3. Check what you have

```bash
for s in data/raw/*/; do echo "$s  $(ls $s | grep -c mcif) mcif files"; done
```

Compare with the counts your specification expects (S1 392, S2 180, S3 157, S4 79, S5 36, S6 27, total 871).
**Counts below those are normal** (e.g. S6 gives 8); anything *far* lower for a source means its ingestion
route needs attention before you continue.

## Phase D: build the MatterGen dataset

```bash
python data_pipeline/02_standardize_and_verify.py --workers 4
python data_pipeline/03_deduplicate_and_split.py
python data_pipeline/04_build_mattergen_cache.py
```

What each does (details: README 5.5-5.7):

| Step | Output | Check |
|---|---|---|
| 02 | `data/interim/standardized.parquet`, `rejected.csv` | open `rejected.csv`: every drop has a reason. Most rejections should be "not an altermagnet" or "no site above the moment threshold" |
| 03 | `data/processed/altermagnets_master.parquet`, `split_summary.json` | the script prints counts after dedup; expect roughly the ~750 anticipated in your specification **if all sources were ingested** |
| 04 | `datasets/cache/altermagnets/{train,val,test}/`, `dataset_stats.json` | `ls datasets/cache/altermagnets/train` lists 6 `.npy` files including `spin_types.npy` |

**Audit the result before training** (`AUDIT_REPORT.md` explains the findings of the first audit):

```bash
python data_pipeline/05_audit_dataset.py            # fast; prints WARNING lines for biases
python data_pipeline/05_audit_dataset.py --ssg      # + wave-type / spin-space-group distribution (slow)
```

It flags: too few structures, a pile-up at the atom limit (truncation), one prototype family dominating, narrow spin motifs
(few magnetic sites, single magnetic species), spin-carrier concentration, validation/test leakage, rare wave classes. Rebuild
(steps 03 and 04) after changing `dedup.max_atoms`, `split.group_by` or `balance.alpha` in `configs/data_altermagnets.yaml`
and audit again. Defaults now are `max_atoms: 32`, `group_by: family`, `balance.alpha: 0.5`.

Sanity checks worth doing once:

```bash
cat data/processed/split_summary.json                    # per-source / per-wave-type / per-atom-count tallies
python - <<'EOF'
import numpy as np
c = "datasets/cache/altermagnets/train/"
s, z, n = np.load(c+"spin_types.npy"), np.load(c+"atomic_numbers.npy"), np.load(c+"num_atoms.npy")
print("atoms", len(z), "| structures", len(n), "| spin labels", dict(zip(*np.unique(s, return_counts=True))))
assert len(s) == len(z) == n.sum()
print("OK: one spin label per atom")
EOF
```

## Phase E: train, tune, test

### E1. Laptop dry run (a couple of minutes, validates your real checkpoint and your real data)

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" \
  train.batch_size=2 train.max_epochs=2 train.accelerator=cpu output_dir=outputs/dryrun
```

You must see the three new keys listed (`spin_emb.weight`, `out_spin.weight`, `out_spin.bias`) and no other
new key. Then:

```bash
rm -rf outputs/dryrun
```

### E2. First real training run (GPU)

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_001
```

On a cluster: edit and submit `slurm/finetune.sbatch` (README 6.2). Resume: README 6.1.

### E3. Test the run

```bash
python evaluation/00_test_split_loss.py --model-dir outputs/spin_finetune/run_001 --split val
python evaluation/00_test_split_loss.py --model-dir outputs/spin_finetune/run_001 --split test
```

Each prints the averaged loss and its terms (`pos, cell, atomic_numbers, spin_types, spin_comp`) and writes
`eval_<split>.json` into the run folder. A test loss clearly above the validation loss means over-fitting
(fewer epochs, lower `model.lr_backbone`, or more data).

The loss alone does not tell you whether the generated materials are altermagnets. The decisive test
is generation followed by the spin-space-group check:

```bash
python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/run_001 --out-dir results/run_001 --num-samples 256 --batch-size 32
python evaluation/02_filter_and_verify_ssg.py --mcif-dir results/run_001/mcif --out-dir results/run_001/verified --workers 4
```

The last lines of step 02 give the funnel; **"% of generated that are verified altermagnets"** is the headline
number to compare between runs.

### E4. Tune (change one thing at a time)

Typical order of knobs (full list in README 6.4): `model.lr_spin`, `model.lr_backbone`, `model.lambda_comp`,
`model.lambda_spin`, then `train.max_epochs` / `train.batch_size`.

```bash
for LR in 1e-4 3e-4 1e-3; do
  python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" \
    model.lr_spin=$LR output_dir=outputs/spin_finetune/lrspin_${LR}
done

python evaluation/compare_runs.py --csv results/comparison.csv      # hyper-parameters next to best validation loss

for RUN in lrspin_1e-4 lrspin_3e-4 lrspin_1e-3; do
  python evaluation/00_test_split_loss.py --model-dir outputs/spin_finetune/$RUN --split test
  python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/$RUN --out-dir results/$RUN --num-samples 256 --batch-size 32
  python evaluation/02_filter_and_verify_ssg.py --mcif-dir results/$RUN/mcif --out-dir results/$RUN/verified --workers 4 | tee results/$RUN/funnel.txt
done
```

Choose the run with the best **verified-altermagnet fraction** among runs with a healthy test loss.
Use the same `--seed` and `--num-samples` when you compare runs.

### E4b. What the audit of the first dataset recommends for re-training

See `AUDIT_REPORT.md` section 5 for the reasoning. Starting values for a small dataset:

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_small \
  train.batch_size=16 train.max_epochs=100 model.lr_backbone=2e-5 model.lr_spin=3e-4 model.lambda_comp=0.1
```

Family-balanced sampling is on by default (`data.family_balanced_sampling`, weights from step 04). Generate from the **best**
checkpoint and analyse novelty / prototype bias, not only the altermagnet pass rate:

```bash
python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/run_small --out-dir results/run_small \
  --load-epoch best --num-samples 1000 --batch-size 32
python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/run_small --out-dir results/run_small_u \
  --load-epoch best --num-samples 1000 --batch-size 32 --num-atoms-range 6 32      # cell sizes uniform instead of training histogram
python evaluation/02_filter_and_verify_ssg.py --mcif-dir results/run_small/mcif --out-dir results/run_small/verified --workers 4
python evaluation/04_analyze_generated.py --mcif-dir results/run_small/verified/passed --cache-dir datasets/cache/altermagnets
```

### E4c. Post-generation pipeline: snap → relax → novelty

Generated lattices are never exact: a hexagonal cell comes out as e.g. (89.4°, 90.7°, 120.8°) with a ≠ b, atoms a few hundredths of an Å off
their Wyckoff positions. That hides the true symmetry from strict tools, can change the spin-space-group *label* (measured on your
`gen_54`: space group 186 / `Cmc2_1` before snapping, 194 / `Cm'c'm` after), and makes jittered copies of known crystals look new. Three
steps fix this, in this order:

```bash
RUN=results/run_small

# 1) snap to exact symmetry, reject triclinic parents, verify the altermagnet (replaces the old step-8 verification)
python evaluation/02_filter_and_verify_ssg.py --mcif-dir $RUN/mcif --out-dir $RUN/verified --workers 4 --also-unsnapped

# 2) symmetry-constrained relaxation with a universal potential (pip install mace-torch once; add --device cuda on a GPU)
python evaluation/02b_mlip_relax.py --passed-dir $RUN/verified/passed --out-dir $RUN/relaxed --model mace

# 3) novelty against training data (+ reference CIFs and/or Materials Project), jitter- and strain-invariant
python evaluation/05_novelty_check.py --mcif-dir $RUN/relaxed/passed --cache-dir datasets/cache/altermagnets \
    --out-dir $RUN/novelty --candidates $RUN/verified/candidates.csv --master data/processed/altermagnets_master.parquet \
    --reference-dir $SPIN_WORK/downloads/reference_cifs
#    Materials Project: export MP_API_KEY=<your key>; pip install mp-api   (then the same command also matches against MP)

python evaluation/04_analyze_generated.py --mcif-dir $RUN/novelty/novel --cache-dir datasets/cache/altermagnets

# 4) conventional cells: keeps BOTH the generated (primitive / supercell) cells and the standard conventional cells
python evaluation/06_to_conventional.py --in-dir $RUN/novelty/novel --out-dir $RUN/cells
#    -> $RUN/cells/primitive/*.mcif  (as generated/snapped/relaxed)   $RUN/cells/conventional/*.mcif   $RUN/cells/conversion.csv

python evaluation/03_export_vasp_dft.py --passed-dir $RUN/novelty/novel --out-dir $RUN/dft --ldau     # or --passed-dir $RUN/cells/conventional
```

**4. Conventional cells** (`evaluation/06_to_conventional.py`). spglib idealises the structure and returns the standard conventional cell of its parent space group: a centred
primitive cell grows (2-4× the atoms: tested 4 → 8 for a body-centred cell), a supercell shrinks (tested 12 → 6). Spins are carried over through spglib's atom mappings, which is
only meaningful if no translation of the parent crystal flips spins; that holds for every verified altermagnet (a spin-flipping translation would make it a conventional
antiferromagnet), otherwise the structure is skipped with a reason. Both copies are kept: `primitive/` (the cells exactly as produced by the previous step; "primitive" is the
name of the folder, check the column `input_is_primitive`: generated cells can be supercells) and `conventional/`. `conversion.csv` lists atoms in / primitive / conventional,
space group, lattice parameters and a findspingroup re-check of the conventional cell (still an altermagnet, same wave class).

**1. Snapping** (`data_pipeline/symmetry_snap.py`, used by `evaluation/02`). spglib finds the space group within `--snap-symprec`
(a maximum, default 0.1 Å; 0.02 and 0.05 are tried first and the highest-symmetry group wins) and `--snap-angle-tol` (5°). The lattice
metric tensor and the atomic positions are then averaged over the group **in place**: angles become exactly 90/90/120 where the group
demands it, a = b exactly, atoms sit on exact Wyckoff positions. Details worth knowing:

* *Atom order is untouched, so the spin labels stay attached to their atoms.* spins are never passed through spglib, so Mn↑ and Mn↓ cannot
  be merged. The default `--snap-group parent` ignores spin when finding the group: that is the crystallographic symmetry that *relates* the
  up and down sublattices of an altermagnet, and it is what enforces a = b for rutile-type structures (their spin-labelled group is only
  orthorhombic). `--snap-group labelled` treats every (element, spin) pair as its own species instead (smaller group, weaker snapping).
* *Triclinic filter:* P1 / P-1 contain only the identity and inversion, so no rotation/mirror/glide/screw can relate opposite-spin sublattices:
  they cannot be altermagnets. The test uses the **parent** group; applying it to the spin-labelled group would wrongly discard valid
  altermagnets whose labelled group is lower than their parent.
* *Limits:* snapping only helps if the noise is below the tolerance. Above it spglib honestly finds a lower group (e.g. hexagonal → monoclinic) and the
  structure then usually fails the altermagnet check, which is the right outcome. A structure that would have to move atoms by more than
  `--max-snap-disp` (0.25 Å) is rejected as "not close to a symmetric structure". Tested: with ~0.3-0.5° angle noise and ~0.3% length noise,
  19/20 (MnTe) and 20/20 (RuO₂) random jitters snapped to the exact metric.
* *How noisy is your output?* The funnel prints the median/max atom move and angle change. On your two samples they were ≤ 0.03 Å and ≤ 0.08°, much
  smaller than the example numbers above, so there snapping is a cheap safeguard rather than a big correction. Your **training data are already
  exact** (median angle correction 0.000°, max 0.95°; `05_audit_dataset.py` reports this), so the model is not learning lattice noise from them.
* `--also-unsnapped` also classifies the raw structure, to show how many passes depend on snapping.

**Exact and rounded numbers: what is guaranteed in the written files.** Snapping gives *exact* equalities (a = b to machine precision, angles
exactly 90/90/120 where the group demands it, atoms on exact special positions). Floating-point noise such as `6.78799857` vs `6.78799847` is therefore
gone, and to make the files themselves unambiguous the snapped (and the relaxed, and the conventional) structures are also written with fixed precision:

* lattice lengths and angles are rounded to **4 decimals** (`--decimals-lattice 4`); values that are equal within 1e-5 (angles 1e-4) are **unified before
  rounding**, so two equal lengths can never land on different sides of a rounding boundary; angles within 1e-4° of 60/90/120 become exactly that. Example from
  the tests: input a = 6.78799857, b = 6.78799847, angles 89.9999/90.0003/120.0004 → file lines `_cell_length_a 6.78800000`, `_cell_length_b 6.78800000`,
  `_cell_angle_gamma 120.00000000`;
* fractional coordinates that are k/2, k/3, k/4, k/6, k/8, k/12 or k/24 are kept **exactly** (1/3 stays 1/3, written 0.33333333), all other coordinates are rounded to
  **6 decimals** (`--decimals-frac 6`). I deliberately did *not* round coordinates to 4 decimals: that would turn 1/3 into 0.3333 (an error of 3e-5, i.e. 2e-4 Å in a 7 Å
  cell), which damages exactly the exact symmetry we just created. If you insist: `--decimals-frac 4`;
* the rounded structure is only used if spglib still finds the same number of symmetry operations at tolerance 1e-3 (otherwise the unrounded symmetrised
  structure is kept; column `canonical_rounding` in `candidates.csv`);
* `--no-round` (step 02) or `--decimals-lattice -1` (steps 02b, 06) keep full precision.
* The raw generated `mcif/` files are never modified; the exact numbers are in `verified/snapped`, `verified/passed`, `relaxed/` and `cells/`.
* Your **training data** are not rounded: they are already exact (median correction 0.000°), and a diffusion model works on continuous values, so differences of
  1e-7 are irrelevant to it. Rounding or snapping the training set is deliberately off, because snapping can also erase small *real* distortions (up to ~0.05 Å).

**2. Constrained relaxation** (`evaluation/02b_mlip_relax.py`). ASE `FixSymmetry` keeps the space group fixed (forces and stress are symmetrised)
while `FrechetCellFilter` relaxes the cell, so only the free parameters (a and c of a hexagonal cell, internal coordinates of free Wyckoff
positions) move; angles and a = b stay exact. Structures are rejected if not converged, if |ΔV/V| > 30 %, if the space group changes or if they
stop being altermagnets. Tested with real MACE-MP-0 on your snapped `gen_54` (CsNiBr₃): converged in 31 steps (~5 s on one CPU core), space group 194
kept, angles exactly 120/90/90, a = b = 7.6851, c relaxed 6.286 → 6.365 Å, still a g-wave altermagnet. **Caveats:** (i) MACE-MP-0 and MatterSim are not
spin-polarised: they relax the geometry for these atoms and know nothing about the moments, so this removes noise and gives sensible lattice constants
but does not say whether the assigned magnetic order is the ground state (only DFT does); (ii) universal potentials usually overestimate volumes
slightly (+5 % here); (iii) `--model mattersim` is implemented from MatterSim's documented interface but **not tested** by me; `--model mace` is tested;
(iv) the spin-space-group *label* can change between snapped and relaxed structure at the same symmetry (observed `Cm'c'm` → `Cmcm`), so do not
treat it as a stable identifier.

**3. Novelty** (`evaluation/05_novelty_check.py`). pymatgen `StructureMatcher` with `ltol=0.2, stol=0.3, angle_tol=5` (both cells reduced to primitive) matches
modulo lattice strain, angle perturbation, origin shift and primitive/supercell choice, so jittered copies are caught. It compares the *parent crystal
structure only*: "matches a training/MP crystal" means a known crystal structure, not a known magnetic order. A known structure carrying a new spin pattern can still
be a new magnetic structure; `--candidates` + `--master` add a column telling whether the spin space group also equals that of a training match.
Materials Project matching needs `pip install mp-api` and an API key; I could not test it offline (written against the documented `MPRester` interface), so
test it on a handful of structures first. For fully offline use, put MP/Alexandria/MAGNDATA CIFs into a folder and pass `--reference-dir` (tested).
`novel/` contains only structures with no known match that are also unique among the generated ones.

### E5. Final model → candidates → DFT

```bash
python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/<best_run> --out-dir results/final --num-samples 2048 --batch-size 32
python evaluation/02_filter_and_verify_ssg.py --mcif-dir results/final/mcif --out-dir results/final/verified --workers 8
python evaluation/03_export_vasp_dft.py --passed-dir results/final/novelty/novel --out-dir results/final/dft --ldau   # after E4c: snapped, relaxed, novel
```

POTCAR assembly and DFT settings: README **Step 9**.

---

## Phase F: if something does not match, send me this

| Problem area | Send |
|---|---|
| A source cannot be ingested | the full output of `00_inspect_download.py data/external/<S>` |
| Many structures rejected | first 40 lines of `data/interim/rejected.csv` and `data/processed/split_summary.json` |
| Training error or bad loss | the first 60 lines and the last 40 lines of the training output, plus `outputs/<run>/config.yaml` |
| Generated structures all fail | `results/<run>/verified/candidates.csv` (first 30 rows) and the funnel |
| Anything with install / checkpoint | the exact command and the full error text |

## What is tested vs not (short)

Tested end-to-end on CPU with toy data and a random stand-in for the pretrained model: everything in Phases B, D, E
(mechanics), and the local imitation of the fetchers. **Not tested:** real downloads from S1-S5 hosts, the real
`mattergen_base` weights, GPU / SLURM runs, DFT. Phase E1 on your real data and checkpoint is the cheapest way to
find a mismatch early.


---

## Phase G: where to change what, what to try when results are poor, and how to start over

### G0. All settings with their current line numbers

```bash
bash scripts/show_knobs.sh            # data | train | generate | all : prints file, CURRENT line number and value of every setting below
```

Line numbers shift when files are edited, so use that command rather than trusting the numbers in this guide (they are the ones of the shipped files).
For training and generation you do **not** have to edit a file at all: every training setting can be overridden on the command line
(`python finetune_spin.py model.lr_backbone=2e-5 train.batch_size=16 ...`), and generation settings are command-line options.

### G1. Dataset: the atom cap (and the other dataset settings)

File **`configs/data_altermagnets.yaml`**, line **37**: `max_atoms: 32` (maximum atoms per cell kept in the dataset; MatterGen was pretrained on cells of at most 20 atoms).
After fetching/standardizing (steps 01/01c/02) change it and rebuild:

```bash
nano +37 configs/data_altermagnets.yaml                   # set max_atoms (e.g. 20, 24, 32, 40)
python data_pipeline/03_deduplicate_and_split.py          # applies the cap (step 02 does not need to be repeated)
python data_pipeline/04_build_mattergen_cache.py          # rebuilds datasets/cache/altermagnets (also the atom-count histogram used by generation)
python data_pipeline/05_audit_dataset.py                  # check: share of structures at the cap, families, leakage
```

Measured on the S2 set: ≤20 atoms keeps 39 %, ≤24 46 %, ≤28 54 %, ≤32 68 %, ≤40 80 %. Larger caps give more data and larger magnetic motifs but are outside what the pretrained
weights saw (an empirical question: compare runs at 20 / 24 / 32) and cost more memory.

| Setting | File : line | Default | Effect |
|---|---|---|---|
| `max_atoms` | `configs/data_altermagnets.yaml` : 37 | 32 | atom cap of the dataset |
| `group_by` | same : 44 | `family` | split by prototype family (honest validation) or by `formula_reduced` |
| `fractions` | same : 43 | 0.8 / 0.1 / 0.1 | train / val / test |
| `balance.alpha` | same : 48 | 0.5 | family-balanced sampling strength (0 off, 1 every family equal) |
| `source_priority` | same : 36 | S5, S2, S1, S3, S4, S6 | which source survives a duplicate |
| `include_dimensionality` | same : 33 | 3D, 2D | drop 2D by setting `["3D"]` |
| `spin_threshold_mub` | same : 29 | 0.3 | moment below which a site counts as non-magnetic |
| `collinear_tol` | same : 31 | 0.01 | reject non-collinear entries |
| `space_tol` | same : 30 | 0.02 | findspingroup tolerance when building the data (raise to ~0.05 for noisy cells) |
| `require_altermagnet` | same : 32 | true | keep only verified altermagnets |

Changing `spin_threshold_mub`, `collinear_tol`, `space_tol`, `require_altermagnet` or `include_dimensionality` needs step **02** to be repeated as well (then 03, 04).

### G2. Training: the settings I recommend changing first

File **`configs/finetune_spin_mattergen.yaml`** (or the command-line override in the last column; the override does not touch the file). Recommended starting values for a small dataset are explained in `AUDIT_REPORT.md` section 5 (reasoned, **not benchmarked**).

| Setting | File : line | Shipped default | Suggested first run | Command-line override |
|---|---|---|---|---|
| `train.batch_size` | 27 | 32 | **16** | `train.batch_size=16` |
| `train.max_epochs` | 28 | 200 | **100** (the best-validation checkpoint is kept) | `train.max_epochs=100` |
| `model.lr_backbone` | 19 | 5e-5 | **2e-5** (also try 1e-5, 5e-5) | `model.lr_backbone=2e-5` |
| `model.lr_spin` | 18 | 3e-4 | 3e-4 (try 1e-4, 1e-3) | `model.lr_spin=1e-3` |
| `model.lambda_spin` | 23 | 1.0 | 1.0 (try 3 if spin labels look random) | `model.lambda_spin=3` |
| `model.lambda_comp` | 24 | 0.25 | **0.1** (data are already balanced) | `model.lambda_comp=0.1` |
| `model.warmup_fraction` | 21 | 0.05 | 0.05 | |
| `data.family_balanced_sampling` | 14 | true | true | `data.family_balanced_sampling=false` |
| `data.z2_spin_flip` | 13 | true | true | |
| `train.seed` | 36 | 42 | run 3 seeds | `train.seed=1` |
| `train.accelerator` | 29 | auto | gpu | `train.accelerator=gpu` |
| `output_dir` | 41 | `outputs/spin_finetune/run_001` | one folder per run | `output_dir=outputs/spin_finetune/run_002` |

```bash
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_002 \
    train.batch_size=16 train.max_epochs=100 model.lr_backbone=2e-5 model.lambda_comp=0.1
python evaluation/compare_runs.py                       # all runs side by side
```

### G3. Generation: the settings for more and better structures

Command-line options (the shipped defaults are in the scripts; `bash scripts/show_knobs.sh generate` prints their lines):

| Option | Script : line | Default | Suggested | Effect |
|---|---|---|---|---|
| `--num-samples` | `evaluation/01_generate_mcifs.py` : 52 | 64 | **1000+** | more structures (every later stage filters heavily) |
| `--batch-size` | same : 53 | 16 | 32 (lower on GPU out-of-memory) | speed |
| `--load-epoch` | same : 60 | last | **best** | use the checkpoint with the best validation loss |
| `--num-atoms-range MIN MAX` | same : 56 | off | `6 32` | cell size uniform instead of the training histogram |
| `--seed` | same : 61 | 0 | vary | different samples |
| `n_steps_corrector` | `configs/sampling_spin.yaml` : 40 | 1 | 1 (2 = slower, may clean geometry; untested) | Langevin corrector steps per diffusion step |
| `guidance_scale` | same : 9 | 0.0 | 0.0 | unconditional (no property conditioning is trained) |
| `--snap-symprec` | `evaluation/02_filter_and_verify_ssg.py` : 105 | 0.1 | 0.05-0.1 | snapping tolerance |
| `--max-snap-disp` | same : 108 | 0.25 | 0.25 | refuse to move atoms further |
| `--decimals-lattice` | same : 109 | 4 | 4 | rounding of lattice numbers |
| `--fmax` | `evaluation/02b_mlip_relax.py` : 118 | 0.02 | 0.02-0.05 | relaxation convergence (eV/Å) |
| `--max-volume-change` | same : 122 | 0.30 | 0.30 | reject strongly changed volumes |
| `--ltol` | `evaluation/05_novelty_check.py` : 57 | 0.2 | 0.2 | matcher length tolerance (the other tolerances are the lines right after it) |

On a cluster: `slurm/generate.sbatch` line 19 holds the generation command (`NUM_SAMPLES` environment variable).

### G4. Generation is poor: what to look at, what to try (hypotheses, not benchmarked)

First read where the funnel loses structures: the printout of `evaluation/02` and `candidates.csv` (`balanced`, `triclinic_rejected`, `snap_fail_reason`, `is_altermagnet`), then `evaluation/04_analyze_generated.py`.

| Symptom | Likely cause | What to change |
|---|---|---|
| very few structures balanced (up = down per element) | spin head not learned / too little training | more epochs, `model.lambda_spin=3`, `model.lr_spin=1e-3`, keep `lambda_comp` ≥ 0.1 |
| many `triclinic_rejected` or "not close to a symmetric structure" | lattice/positions too noisy to be any crystal class | more epochs or a lower `lr_backbone` (less drift from the pretrained weights); `n_steps_corrector=2`; check `--load-epoch best` |
| passes symmetry check but few are altermagnets | right geometry, wrong spin patterns | `lambda_spin=3`, more data with diverse spin motifs, `balance.alpha=1` |
| many copies of training structures / few novel formulas | over-fitting | `max_epochs` lower or `lr_backbone=1e-5`, `family_balanced_sampling` on, more data |
| almost everything is the same prototype (e.g. Pnma) | data bias | `balance.alpha=1`, more diverse data, `--num-atoms-range 6 32` |
| every structure has the same number of atoms | cell-size histogram of the data | `--num-atoms-range 6 32`, raise `max_atoms` and rebuild |
| implausible volumes / short bonds | under-trained denoiser | more epochs; check relaxation results (`02b`) before judging |

Change **one** thing at a time, give every run its own `output_dir`, keep `--seed` and `--num-samples` equal when comparing, and compare the funnel numbers and `evaluation/04` output.

### G5. Start over: delete everything from the dataset step to the generated / novelty outputs

```bash
bash scripts/reset_pipeline.sh generation   # delete results/      (generated, snapped, relaxed, novelty, conventional cells, DFT inputs)
bash scripts/reset_pipeline.sh training     # + outputs/           (all fine-tuned runs); add  --keep-run run_003  to keep one run
bash scripts/reset_pipeline.sh dataset      # + data/interim, data/processed, datasets/cache   (rebuilt from data/raw by steps 02-04)
bash scripts/reset_pipeline.sh everything   # + data/raw           (rebuilt from your downloads with 01c)
```

Options: `--dry-run` (list only), `--yes` (no confirmation question). It **never** deletes `$SPIN_WORK/downloads`, `data/external`, the MatterGen clone and its venv, the Hugging Face cache
(the `mattergen_base` checkpoint) or any code/config. Training always begins from the pretrained `mattergen_base` checkpoint (`finetune_spin.py` loads it at the start of every run),
so nothing from an earlier run can leak into the new one.

Complete restart from the dataset step, with the base checkpoint:

```bash
cd $SPIN_WORK/spin-mattergen
source $SPIN_WORK/mattergen/.venv/bin/activate
bash scripts/reset_pipeline.sh dataset                    # asks for confirmation; lists what will be deleted
nano +37 configs/data_altermagnets.yaml                   # (optional) change the atom cap or other dataset settings
python data_pipeline/02_standardize_and_verify.py --workers 4
python data_pipeline/03_deduplicate_and_split.py
python data_pipeline/04_build_mattergen_cache.py
python data_pipeline/05_audit_dataset.py
python finetune_spin.py pretrained.model_dir="$MATTERGEN_BASE" output_dir=outputs/spin_finetune/run_001 \
    train.batch_size=16 train.max_epochs=100 model.lr_backbone=2e-5 model.lambda_comp=0.1
RUN=results/run_001
python evaluation/01_generate_mcifs.py --model-dir outputs/spin_finetune/run_001 --out-dir $RUN --load-epoch best --num-samples 1000 --batch-size 32
python evaluation/02_filter_and_verify_ssg.py --mcif-dir $RUN/mcif --out-dir $RUN/verified --workers 4 --also-unsnapped
python evaluation/02b_mlip_relax.py --passed-dir $RUN/verified/passed --out-dir $RUN/relaxed --model mace
python evaluation/05_novelty_check.py --mcif-dir $RUN/relaxed/passed --cache-dir datasets/cache/altermagnets --out-dir $RUN/novelty \
    --candidates $RUN/verified/candidates.csv --master data/processed/altermagnets_master.parquet
python evaluation/04_analyze_generated.py --mcif-dir $RUN/novelty/novel --cache-dir datasets/cache/altermagnets
python evaluation/06_to_conventional.py --in-dir $RUN/novelty/novel --out-dir $RUN/cells
```
