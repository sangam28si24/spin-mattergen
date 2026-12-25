#!/usr/bin/env bash
# Test scripts/reset_pipeline.sh on a throw-away copy of the project with fake data. Run:  bash tests/test_reset.sh
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/spin-work/downloads/S1"; cp -r "$SRC" "$T/spin-work/spin-mattergen"; cd "$T/spin-work/spin-mattergen"; rm -rf data results outputs datasets
mk() { mkdir -p results/run/mcif outputs/spin_finetune/run_a outputs/spin_finetune/run_b datasets/cache/altermagnets/train data/processed data/interim data/raw/S1 data/external/S6
       touch results/run/mcif/a.mcif outputs/spin_finetune/run_a/last.ckpt outputs/spin_finetune/run_b/last.ckpt datasets/cache/altermagnets/train/pos.npy data/processed/m.parquet data/interim/s.parquet data/raw/S1/x.mcif data/external/S6/keep.txt ../downloads/S1/original.mcif; }
has() { [ -e "$1" ]; }
mk; bash scripts/reset_pipeline.sh training --dry-run >/dev/null; has results && has outputs                                   # dry run deletes nothing
echo no | bash scripts/reset_pipeline.sh generation >/dev/null 2>&1 && exit 1 || true; has results                              # no confirmation -> nothing deleted
bash scripts/reset_pipeline.sh generation --yes >/dev/null; ! has results; has outputs/spin_finetune/run_a; has datasets/cache
mk; bash scripts/reset_pipeline.sh training --yes --keep-run run_b >/dev/null; ! has outputs/spin_finetune/run_a; has outputs/spin_finetune/run_b; ! has results; has datasets/cache
mk; bash scripts/reset_pipeline.sh dataset --yes >/dev/null; ! has outputs; ! has datasets/cache; ! has data/processed; ! has data/interim; has data/raw; has data/external
mk; bash scripts/reset_pipeline.sh everything --yes >/dev/null; ! has data/raw; has data/external; has ../downloads/S1/original.mcif
! bash scripts/reset_pipeline.sh bogus >/dev/null 2>&1
echo "ALL RESET-SCRIPT TESTS PASSED"
