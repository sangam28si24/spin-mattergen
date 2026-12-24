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
export SPIN_WORK="${SPIN_WORK:-/home/cryoem_iiserbpr/Soumyojit/mat/spingen/spin-work}"
cd "$SLURM_SUBMIT_DIR"
source "$SPIN_WORK/mattergen/.venv/bin/activate"

RUN_NAME="${RUN_NAME:-run_001}"
OUT="results/${RUN_NAME}"
python evaluation/01_generate_mcifs.py --model-dir "outputs/spin_finetune/${RUN_NAME}" \
  --out-dir "$OUT" --load-epoch best --num-samples "${NUM_SAMPLES:-1024}" --batch-size 32
# snap to exact symmetry (parent group), reject triclinic, verify altermagnet
python evaluation/02_filter_and_verify_ssg.py --mcif-dir "$OUT/mcif" --out-dir "$OUT/verified" --workers "$SLURM_CPUS_PER_TASK" --also-unsnapped
# symmetry-constrained relaxation with MACE-MP-0 (pip install mace-torch once)
python evaluation/02b_mlip_relax.py --passed-dir "$OUT/verified/passed" --out-dir "$OUT/relaxed" --model mace --device cuda
# novelty vs training data (+ optional --reference-dir / Materials Project via MP_API_KEY)
python evaluation/05_novelty_check.py --mcif-dir "$OUT/relaxed/passed" --cache-dir datasets/cache/altermagnets --out-dir "$OUT/novelty" \
  --candidates "$OUT/verified/candidates.csv" --master data/processed/altermagnets_master.parquet
python evaluation/04_analyze_generated.py --mcif-dir "$OUT/novelty/novel" --cache-dir datasets/cache/altermagnets
python evaluation/03_export_vasp_dft.py --passed-dir "$OUT/novelty/novel" --out-dir "$OUT/dft" --ldau
python evaluation/06_to_conventional.py --in-dir "$OUT/novelty/novel" --out-dir "$OUT/cells"
