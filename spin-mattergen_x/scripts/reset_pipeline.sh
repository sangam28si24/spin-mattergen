#!/usr/bin/env bash
# Start over: delete everything that is DERIVED, from a chosen point on, and keep everything that is an input.
#
#   bash scripts/reset_pipeline.sh generation          # delete results/   (generated .mcif, snapped, relaxed, novelty, conventional cells, DFT inputs)
#   bash scripts/reset_pipeline.sh training            # + outputs/        (all fine-tuned runs: checkpoints, logs, config.yaml)
#   bash scripts/reset_pipeline.sh dataset             # + data/interim data/processed datasets/cache   (rebuilt by steps 02-04 from data/raw)
#   bash scripts/reset_pipeline.sh everything          # + data/raw        (rebuilt from your downloads with 01 / 01c)
#
# Options:  --yes             do not ask for confirmation
#           --dry-run         only list what would be deleted
#           --keep-run NAME   with training/dataset/everything: keep outputs/spin_finetune/NAME (e.g. a good earlier run for comparison)
#
# NEVER touched: $SPIN_WORK/downloads, data/external (cloned / downloaded raw archives), the MatterGen clone and its virtual environment,
#                the Hugging Face cache (the mattergen_base checkpoint), configs/, code, tests/, README/GUIDE.
# Training always starts from the pretrained mattergen_base checkpoint (finetune_spin.py loads it at the start of every run), so after
# "training" or deeper you simply re-run the steps of GUIDE.md from the matching phase. Run this script from anywhere; it works on the
# project folder that contains it.
set -euo pipefail

LEVEL="${1:-}"
shift || true
YES=0; DRY=0; KEEP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes) YES=1 ;;
    --dry-run) DRY=1 ;;
    --keep-run) KEEP="${2:?--keep-run needs a run name}"; shift ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f finetune_spin.py ] && [ -d data_pipeline ] || { echo "not inside the spin-mattergen project folder"; exit 1; }

case "$LEVEL" in
  generation) TARGETS=(results) ;;
  training)   TARGETS=(results outputs) ;;
  dataset)    TARGETS=(results outputs datasets/cache data/processed data/interim) ;;
  everything) TARGETS=(results outputs datasets/cache data/processed data/interim data/raw) ;;
  *) sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac

TO_DELETE=()
for t in "${TARGETS[@]}"; do
  case "$t" in /*|*..*|"") echo "refusing unsafe path '$t'"; exit 1 ;; esac
  [ -e "$t" ] || continue
  if [ "$t" = "outputs" ] && [ -n "$KEEP" ] && [ -d "outputs/spin_finetune" ]; then
    # delete every run except the kept one (and the other things in outputs/)
    for item in outputs/* outputs/spin_finetune/*; do
      [ -e "$item" ] || continue
      [ "$item" = "outputs/spin_finetune" ] && continue
      [ "$(basename "$item")" = "$KEEP" ] && [ "$(dirname "$item")" = "outputs/spin_finetune" ] && continue
      TO_DELETE+=("$item")
    done
  else
    TO_DELETE+=("$t")
  fi
done

if [ ${#TO_DELETE[@]} -eq 0 ]; then echo "nothing to delete for level '$LEVEL'."; exit 0; fi
echo "project: $(pwd)"
echo "level '$LEVEL' will DELETE:"
for t in "${TO_DELETE[@]}"; do printf "   %-45s %s\n" "$t" "$(du -sh "$t" 2>/dev/null | cut -f1)"; done
echo "and will KEEP: data/external, \$SPIN_WORK/downloads, the MatterGen clone + venv, the Hugging Face cache (mattergen_base checkpoint), configs, code${KEEP:+, outputs/spin_finetune/$KEEP}"
[ "$DRY" -eq 1 ] && { echo "(dry run: nothing deleted)"; exit 0; }
if [ "$YES" -ne 1 ]; then
  read -r -p "type 'delete' to continue: " ANSWER
  [ "$ANSWER" = "delete" ] || { echo "aborted."; exit 1; }
fi
for t in "${TO_DELETE[@]}"; do rm -rf -- "$t"; done
echo "done. Next steps by level:"
case "$LEVEL" in
  generation) echo "  re-run generation: GUIDE.md section E4b/E4c" ;;
  training)   echo "  retrain from mattergen_base: GUIDE.md section E2 (python finetune_spin.py ...), then generation E4b/E4c" ;;
  dataset)    echo "  rebuild the dataset: python data_pipeline/02_standardize_and_verify.py && 03_... && 04_..., then training (E2) and generation" ;;
  everything) echo "  re-standardize your downloads: python data_pipeline/01c_standardize_downloads.py ... (GUIDE.md C0), then steps 02-04, training, generation" ;;
esac
