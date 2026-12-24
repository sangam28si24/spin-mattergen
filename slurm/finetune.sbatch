#!/bin/bash
# Template - adapt partition / account / modules to your cluster (not tested on a real cluster).
#SBATCH --job-name=spin-mattergen-ft
#SBATCH --partition=gpu            # <-- your GPU partition
#SBATCH --gres=gpu:1               # 1 GPU is plenty for ~750 structures; use more only with strategy=ddp...
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
export SPIN_WORK="${SPIN_WORK:-/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work}"
cd "$SLURM_SUBMIT_DIR"                      # run: sbatch slurm/finetune.sbatch   from the repo root
# module load cuda/12.6 python/3.12         # <-- if your cluster uses modules
source "$SPIN_WORK/mattergen/.venv/bin/activate"   # <-- the venv from README step 1

RUN_NAME="${RUN_NAME:-run_001}"
python finetune_spin.py \
  pretrained.model_dir="$SPIN_WORK/mattergen/checkpoints/mattergen_base" \
  data.cache_dir=datasets/cache/altermagnets \
  train.accelerator=gpu train.devices=1 train.batch_size=32 train.max_epochs=200 \
  data.num_workers.train=4 \
  output_dir="outputs/spin_finetune/${RUN_NAME}" \
  "$@"                                      # extra overrides, e.g.  model.lr_spin=1e-4
