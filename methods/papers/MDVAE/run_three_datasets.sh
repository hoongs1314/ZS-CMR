#!/usr/bin/env bash
# 默认按三个数据集的固定三折执行正式训练，每折 50 轮。
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec nice -n 19 python -u -B run_experiments.py "$@"
