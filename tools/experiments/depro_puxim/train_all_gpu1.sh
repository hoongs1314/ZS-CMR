#!/usr/bin/env bash
set -euo pipefail
cd "${ZS_CMR_ROOT:-$HOME/codes/ZS-CMR}"
source config/env.sh
for method in DePro PuXIM; do
  for dataset in nuswide coco2017 mirflickr; do
    folds=$(python -B -c "from tools.runtime.config import folds_for; print(*folds_for('$dataset'))")
    for fold in $folds; do
      python "methods/papers/$method/run_experiment.py" --mode train --dataset "$dataset" --fold "$fold"
    done
  done
done
