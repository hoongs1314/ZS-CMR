#!/usr/bin/env bash
# 默认 verify：三数据集第1折各1轮，随后全量评价。正式三折需显式 --mode full --epochs N。
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec nice -n 19 /home/gmn/miniconda3/envs/mdvae_torch221/bin/python -u -B run_experiments.py "$@"
