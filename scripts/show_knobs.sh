#!/usr/bin/env bash
# Print every setting you are likely to change, with the file and the CURRENT line number (line numbers shift when files are edited; this
# always shows the real ones).   Usage: bash scripts/show_knobs.sh [data|train|generate|all]
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
show() {  # file  regex  label
  local line; line=$(grep -n -m1 -E "$2" "$1" | head -1)
  if [ -n "$line" ]; then printf "  %-42s line %-4s %s\n" "$1" "${line%%:*}" "$(echo "${line#*:}" | sed 's/^ *//' | cut -c1-110)"; else printf "  %-42s (not found: %s)\n" "$1" "$3"; fi
}
WHAT="${1:-all}"
if [ "$WHAT" = data ] || [ "$WHAT" = all ]; then
  echo "== DATASET  (after changing any of these re-run: 03_deduplicate_and_split.py, 04_build_mattergen_cache.py, 05_audit_dataset.py)"
  C=configs/data_altermagnets.yaml
  show $C '^  max_atoms:' "maximum atoms per cell kept in the dataset  <-- THE ATOM CAP"
  show $C '^  group_by:' "split by prototype family or formula"
  show $C '^    train:|fractions:' "train/val/test fractions"
  show $C '^  alpha:' "family-balanced sampling strength (0 = off, 1 = every family equal)"
  show $C '^  source_priority:' "which source wins a duplicate"
  show $C '^  include_dimensionality:' "keep 2D structures or not"
  show $C '^  spin_threshold_mub:' "moment below which a site is non-magnetic"
  show $C '^  collinear_tol:' "non-collinearity rejection threshold"
  show $C '^  space_tol:' "findspingroup tolerance when building the data"
  show $C '^  require_altermagnet:' "keep only verified altermagnets"
fi
if [ "$WHAT" = train ] || [ "$WHAT" = all ]; then
  echo "== TRAINING  (or override on the command line:  python finetune_spin.py model.lr_backbone=2e-5 ...)"
  T=configs/finetune_spin_mattergen.yaml
  show $T '^  batch_size:' "batch size"
  show $T '^  max_epochs:' "number of epochs"
  show $T '^  lr_backbone:' "learning rate of the pretrained weights"
  show $T '^  lr_spin:' "learning rate of the new spin layers"
  show $T '^  lambda_spin:' "weight of the spin loss"
  show $T '^  lambda_comp:' "weight of the sublattice-compensation penalty"
  show $T '^  weight_decay:' "weight decay"
  show $T '^  warmup_fraction:' "warm-up fraction"
  show $T '^  family_balanced_sampling:' "family-balanced sampling on/off"
  show $T '^  z2_spin_flip:' "spin-flip augmentation"
  show $T '^  seed:' "training seed"
  show $T '^  accelerator:' "gpu / cpu"
  show $T '^output_dir:' "where the run is written"
fi
if [ "$WHAT" = generate ] || [ "$WHAT" = all ]; then
  echo "== GENERATION  (command-line options of the scripts, shown with their defaults; the sampler itself is configs/sampling_spin.yaml)"
  show evaluation/01_generate_mcifs.py '"--num-samples"' "number of structures to generate"
  show evaluation/01_generate_mcifs.py '"--batch-size"' "samples per batch"
  show evaluation/01_generate_mcifs.py '"--load-epoch"' "which checkpoint: last / best / epoch number"
  show evaluation/01_generate_mcifs.py '"--num-atoms-range"' "uniform cell-size range instead of the training histogram"
  show evaluation/01_generate_mcifs.py '"--seed"' "random seed"
  show configs/sampling_spin.yaml 'n_steps_corrector:' "Langevin corrector steps per diffusion step"
  show configs/sampling_spin.yaml 'guidance_scale:' "property guidance (0 = unconditional)"
  show evaluation/02_filter_and_verify_ssg.py '"--snap-symprec"' "snapping tolerance (A)"
  show evaluation/02_filter_and_verify_ssg.py '"--max-snap-disp"' "largest allowed snapping move (A)"
  show evaluation/02_filter_and_verify_ssg.py '"--decimals-lattice"' "decimals of lattice lengths/angles"
  show evaluation/02b_mlip_relax.py '"--fmax"' "relaxation force convergence"
  show evaluation/02b_mlip_relax.py '"--max-volume-change"' "reject relaxations that change the volume more than this"
  show evaluation/05_novelty_check.py '"--ltol"' "StructureMatcher length tolerance"
  show slurm/generate.sbatch 'NUM_SAMPLES' "samples on the cluster"
fi
