#!/usr/bin/env bash
# 默认仅预览；显式添加 --launch 才在后台执行编码和评价。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/gmn/miniconda3/envs/zscmr_torch221/bin/python -u -B \
  "$project_dir/run_multibit.py" "$@"
