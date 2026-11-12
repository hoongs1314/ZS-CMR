#!/usr/bin/env bash
# 默认只预览恢复命令；明确传入 --execute 才后台启动，保留旧批次现场。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-/home/gmn/miniconda3/envs/torch221/bin/python}"
source_run="${1:?请提供已失败批次的绝对路径}"
mode="${2:---preview}"
if [[ "$mode" != "--preview" && "$mode" != "--execute" ]]; then
  printf '模式必须为 --preview 或 --execute\n' >&2
  exit 2
fi
stamp="$(date +%Y%m%d_%H%M%S_%N)"
output_dir="$project_dir/runs/recovery_three_datasets_gpu0_$stamp"
log_root="${LOG_ROOT:-/home/gmn/logs/AG-MIH-reproduce}"
log_file="$log_root/recovery_three_datasets_gpu0_$stamp.log"
cd -- "$project_dir"
command=("$python_bin" -X faulthandler -B -u run_all_gzsl.py
  --paths configs/paths.server.json --config configs/gzsl_alignment_repair.json
  --device cuda:0 --seed 2026 --workers 0
  --reuse-completed-from "$source_run" --output "$output_dir")
if [[ "$mode" == "--preview" ]]; then
  "${command[@]}"
else
  mkdir -p -- "$log_root"
  nohup "${command[@]}" --execute > "$log_file" 2>&1 < /dev/null &
  printf 'PID=%s\nLOG=%s\nOUTPUT=%s\n' "$!" "$log_file" "$output_dir"
fi
