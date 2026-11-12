# DPBE：ZS-CMR 接入说明

作者仓库：https://github.com/QinLab-WFU/DPBE.git  
固定提交：`fea14063735c7f17f62ce3f0333b32982e8f087f`

本目录作为主仓库普通源码目录。统一条件的 Linux 环境、数据契约、训练/评价命令、验证状态见 [上级 README](../README.md)，修改原因见 [REPAIRS](../REPAIRS.md)。默认不使用本目录原 main.py 进行统一零样本实验；请执行上级 `run.py` 或 `run_linux.sh`。作者预训练 CLIP ViT-B/32 保留并参与更新，训练只读固定纯已见5000样本，最终评价四口径。

以下保留作者原说明与论文链接。

---

# DPBE [paper](https://dl.acm.org/doi/10.1145/3746027.3754811)
Source code for ACM MM 2025 paper “Deep Probabilistic Binary Embedding via Learning Reliable Uncertainty for Cross-Modal Retrieval”

## Training

### Processing dataset
Refer to [DSPH](https://github.com/QinLab-WFU/DSPH)

### Download CLIP pretrained model
Pretrained model will be found in the 30 lines of [CLIP/clip/clip.py](https://github.com/openai/CLIP/blob/main/clip/clip.py). This code is based on the "ViT-B/32".

You should copy ViT-B-32.pt to this dir.

### Prepare Stochman
> cd ./train/DPBE/stochman/

> python setup.py install

### Start
> python main.py
