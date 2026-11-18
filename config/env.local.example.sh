# 路径可以写 "$HOME/..." 或 "~/..."；Python 读取时会展开 ~。
# ROOT 默认取当前仓库位置，标准部署位置为 ~/codes/ZS-CMR。
export ZS_CMR_ROOT="$HOME/codes/ZS-CMR"
export ZS_CMR_DATA_ROOT="$HOME/datasets"
export ZS_CMR_OUTPUT_ROOT="$ZS_CMR_ROOT/runs"
export ZS_CMR_RAW_NUSWIDE="$ZS_CMR_DATA_ROOT/raw/nuswide"
export ZS_CMR_RAW_COCO2017="$ZS_CMR_DATA_ROOT/raw/coco2017"
export ZS_CMR_RAW_MIRFLICKR="$ZS_CMR_DATA_ROOT/raw/mirflickr"
# 原始标注根目录和 samples.jsonl 中 image_path 的相对根目录分别设置。
export ZS_CMR_IMAGES_NUSWIDE="$ZS_CMR_RAW_NUSWIDE/Flickr"
export ZS_CMR_IMAGES_COCO2017="$ZS_CMR_RAW_COCO2017"
export ZS_CMR_IMAGES_MIRFLICKR="$ZS_CMR_RAW_MIRFLICKR/mirflickr"
export ZS_CMR_DEVICE="cuda:0"
export ZS_CMR_SEED="2024"
export ZS_CMR_THREADS="2"
# 可选：JFSE 的 TensorFlow 环境与评价所用 PyTorch 环境不同。
# export ZS_CMR_EVAL_PYTHON="$HOME/miniconda3/envs/evaluation/bin/python"
# export ZS_CMR_OCTAVE="octave"
# TZSHML 属性生成：使用实际取得的 GloVe 文本和明确的类别别名。
# export ZS_CMR_GLOVE_VECTORS="$ZS_CMR_DATA_ROOT/weights/glove.840B.300d.txt"
# export ZS_CMR_ATTRIBUTE_ALIASES_MIRFLICKR="$ZS_CMR_DATA_ROOT/attributes/mirflickr_aliases.json"
# export ZS_CMR_RESOURCE_MANIFEST="$ZS_CMR_ROOT/config/resources.local.json"
