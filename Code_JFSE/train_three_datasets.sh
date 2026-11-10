#!/usr/bin/env bash
# 此入口会开始训练；仅预览时直接使用 Python 编排入口的 --plan。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/gmn/miniconda3/envs/jfse_tf215_gpu/bin/python -u -B \
  "$project_dir/run_full_experiments.py" --launch "$@"
