#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source config/env.sh
PYTHON_BIN="${PYTHON_BIN:-python}"
batch="${1:-$(date +%Y%m%d_%H%M%S)}"
root=$("$PYTHON_BIN" -B -c 'from tools.runtime.config import settings; print(settings()["output"] / "TZSHML")')
for ds in mirflickr coco2017 nuswide; do
  folds=$("$PYTHON_BIN" -B -c "from tools.runtime.config import folds_for; print(*folds_for('$ds'))")
  for fold in $folds; do
    for bits in 16 32 64 128; do
      out="$root/$batch/${ds}_f${fold}_D${bits}_seed2026"
      "$PYTHON_BIN" -B methods/papers/TZSHML/run_experiment.py --mode train --dataset "$ds" --fold "$fold" --bits "$bits" --seed 2026 --device cuda:1 --output "$out"
    done
  done
done
"$PYTHON_BIN" -B -m methods.papers.TZSHML.summarize_runs --batch "$root/$batch"
