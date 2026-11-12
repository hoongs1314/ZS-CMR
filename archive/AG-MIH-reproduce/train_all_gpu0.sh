#!/usr/bin/env bash
# 单次后台启动三数据集、九折完整训练，日志和输出目录均带唯一时间戳。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-/home/gmn/miniconda3/envs/torch221/bin/python}"
log_root="${LOG_ROOT:-/home/gmn/logs/AG-MIH-reproduce}"
stamp="$(date +%Y%m%d_%H%M%S_%N)"
output_dir="$project_dir/runs/full_three_datasets_gpu0_$stamp"
log_file="$log_root/full_three_datasets_gpu0_$stamp.log"
mkdir -p -- "$log_root"
cd -- "$project_dir"
nohup "$python_bin" -B -u run_all_gzsl.py \
  --paths configs/paths.server.json --config configs/gzsl_alignment_repair.json \
  --device cuda:0 --seed 2026 --workers 0 \
  --output "$output_dir" --execute > "$log_file" 2>&1 < /dev/null &
run_pid=$!
printf 'PID=%s\nLOG=%s\nOUTPUT=%s\n' "$run_pid" "$log_file" "$output_dir"
