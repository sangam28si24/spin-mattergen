#!/bin/bash
# Template - generate + verify candidates from a fine-tuned run (not tested on a real cluster).
#SBATCH --job-name=spin-mattergen-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/spin-work/mattergen/.venv/bin/activate"

RUN_NAME="${RUN_NAME:-run_001}"
OUT="results/${RUN_NAME}"
python evaluation/01_generate_mcifs.py --model-dir "outputs/spin_finetune/${RUN_NAME}" \
  --out-dir "$OUT" --num-samples "${NUM_SAMPLES:-1024}" --batch-size 32
python evaluation/02_filter_and_verify_ssg.py --mcif-dir "$OUT/mcif" --out-dir "$OUT/verified" --workers "$SLURM_CPUS_PER_TASK"
python evaluation/03_export_vasp_dft.py --passed-dir "$OUT/verified/passed" --out-dir "$OUT/dft" --ldau
