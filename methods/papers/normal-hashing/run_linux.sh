#!/usr/bin/env bash
set -euo pipefail
# One method / dataset / fold / bit length / seed at a time, physical GPU 1.
method=${1:?method: IDGH/DPBE/DDSPH/KDPH}
dataset=${2:?dataset: nuswide/coco2017/mirflickr}
fold=${3:-1}
bits=${4:-32}
seed=${5:-0}
action=${6:-smoke}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=${DATA_ROOT:-/home/gmn/datasets/processed}/${dataset}_base_v1
splits=${DATA_ROOT:-/home/gmn/datasets/processed}/${dataset}_gzsl_v2
image_root=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["image_root"])' "$base/metadata.json")
checkpoint=${CLIP_PATH:-/home/gmn/datasets/model_weights/ViT-B-32.pt}
out=${OUTPUT_ROOT:-/home/gmn/outputs/normal-hashing}/${method}/${dataset}/fold${fold}/${bits}bit/seed${seed}/${action}
shift "$(( $# < 6 ? $# : 6 ))"
python "$here/run.py" "$action" --method "$method" --dataset "$dataset" \
  --base "$base" --splits "$splits" --image-root "$image_root" --clip-path "$checkpoint" \
  --fold "$fold" --bits "$bits" --seed "$seed" --device cuda:1 --output "$out" "$@"
