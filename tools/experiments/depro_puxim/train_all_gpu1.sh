#!/usr/bin/env bash
set -euo pipefail
cd /home/gmn/codes/ZS-CMR
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/gmn/miniconda3/envs/torch221/bin/python
batch=${1:-20261109_initial}
[[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] || { echo 'GPU remapping prohibited'; exit 1; }
# 不与当前 TZSHML GPU 评分并行；仅在完整批次汇总后继续。
[[ -f methods/papers/TZSHML/runs/20261109_initial/summary.json ]] || { echo 'TZSHML batch not complete'; exit 1; }
"$PY" -m unittest tools.experiments.depro_puxim.test_core -v
for method in DePro PuXIM; do
 mkdir -p "methods/papers/$method/logs/$batch" "methods/papers/$method/runs/$batch"
 for ds in mirflickr coco2017 nuswide; do
  for fold in 1 2 3; do
   tag="${ds}_f${fold}_seed2024"
   smoke="methods/papers/$method/runs/$batch/${tag}_smoke"
   out="methods/papers/$method/runs/$batch/$tag"
   # 已有目录需人工核查，绝不覆盖现场或把半成品当成功。
   [[ ! -e "$out" && ! -e "$smoke" ]] || { echo "Existing output: $tag"; exit 1; }
   "$PY" -u -m tools.experiments.depro_puxim.run --method "$method" --dataset "$ds" --fold "$fold" --smoke --output "$smoke" 2>&1 | tee "methods/papers/$method/logs/$batch/${tag}_smoke.log"
   "$PY" -u -m tools.experiments.depro_puxim.run --method "$method" --dataset "$ds" --fold "$fold" --output "$out" 2>&1 | tee "methods/papers/$method/logs/$batch/${tag}.log"
  done
 done
done
echo 'ALL_RECENT_METHODS_COMPLETE'
