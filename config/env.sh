# 用 source config/env.sh 加载到当前 Bash；每次打开终端重新加载。
# 可先复制 env.local.example.sh 为 env.local.sh，一次设置该服务器的资源位置。
_zscmr_config_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$_zscmr_config_dir/env.local.sh" ]]; then
    source "$_zscmr_config_dir/env.local.sh"
fi
export ZS_CMR_ROOT="${ZS_CMR_ROOT:-$(cd -- "$_zscmr_config_dir/.." && pwd)}"
export ZS_CMR_DATA_ROOT="${ZS_CMR_DATA_ROOT:-$HOME/datasets}"
export ZS_CMR_WEIGHTS_ROOT="${ZS_CMR_WEIGHTS_ROOT:-$ZS_CMR_DATA_ROOT/weights}"
export ZS_CMR_CLIP_B16="${ZS_CMR_CLIP_B16:-$ZS_CMR_WEIGHTS_ROOT/ViT-B-16.pt}"
export ZS_CMR_OUTPUT_ROOT="${ZS_CMR_OUTPUT_ROOT:-$ZS_CMR_ROOT/runs}"
export ZS_CMR_SPLIT_SOURCE="${ZS_CMR_SPLIT_SOURCE:-$ZS_CMR_DATA_ROOT/fixed_splits}"
export ZS_CMR_CHECKS_ROOT="${ZS_CMR_CHECKS_ROOT:-$ZS_CMR_DATA_ROOT/checks}"
export ZS_CMR_ATTRIBUTES_ROOT="${ZS_CMR_ATTRIBUTES_ROOT:-$ZS_CMR_DATA_ROOT/attributes}"
export ZS_CMR_GLOVE_VECTORS="${ZS_CMR_GLOVE_VECTORS:-$ZS_CMR_WEIGHTS_ROOT/glove.840B.300d.txt}"
export ZS_CMR_DEVICE="${ZS_CMR_DEVICE:-cuda:0}"
export ZS_CMR_SEED="${ZS_CMR_SEED:-2024}"
export ZS_CMR_THREADS="${ZS_CMR_THREADS:-2}"
export OMP_NUM_THREADS="$ZS_CMR_THREADS"
export OPENBLAS_NUM_THREADS="$ZS_CMR_THREADS"
export MKL_NUM_THREADS="$ZS_CMR_THREADS"
export PYTHONPATH="$ZS_CMR_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset _zscmr_config_dir
