#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-/home/gmn/miniconda3/envs/torch221/bin/python}"
# 固定物理 GPU 1；不设置 CUDA_VISIBLE_DEVICES，不自动切换设备。
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then echo 'Device remapping is not allowed'; exit 2; fi
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
batch="${1:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "logs/$batch" "runs/$batch"
"$PYTHON_BIN" -u prepare_existing_globals.py
for bits in 32 8 16 64 128; do
 case "$bits" in 8|16) active=1;;32) active=2;;64) active=3;;128) active=6;;esac
 sparsity=$("$PYTHON_BIN" -c "print($active/$bits)")
 for ds in mirflickr coco2017 nuswide; do
  for fold in 1 2 3; do
   tag="${ds}_f${fold}_D${bits}_seed2024"
   out="runs/$batch/$tag"
   if [[ -f "$out/evaluation_v112/results.json" ]]; then
    "$PYTHON_BIN" verify_run.py --run "$out" --bits "$bits" --fold "$fold" --dataset "$ds"
    echo "REUSED verified $tag"
    continue
   fi
   echo "START $tag $(date -Is)"
   "$PYTHON_BIN" -u run_fixed_fold.py --splits "/home/gmn/datasets/processed/${ds}_gzsl_v2" --features "/home/gmn/datasets/features/${ds}_global512_tzshml_v1" --attributes "attributes/${ds}_glove300.npz" --fold "$fold" --active-bits "$active" --sparsity "$sparsity" --seed 2024 --missing-rate 0 --output "$out" 2>&1 | tee "logs/$batch/${tag}_train.log"
   "$PYTHON_BIN" -u evaluate_codes.py --run "$out" --device cuda:1 2>&1 | tee "logs/$batch/${tag}_evaluate.log"
   echo "DONE $tag $(date -Is)"
  done
 done
done
"$PYTHON_BIN" summarize_runs.py --batch "runs/$batch"
echo "ALL_COMPLETED $(date -Is)"
