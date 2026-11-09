# DDSPH：ZS-CMR 接入说明

作者仓库：https://github.com/QinLab-WFU/DDSPH.git  
固定提交：`2720dde072fefc9b4325e1bf7424606180d7d256`

本目录作为主仓库普通源码目录。统一条件的 Linux 环境、数据契约、训练/评价命令、验证状态见 [上级 README](../README.md)，修改原因见 [REPAIRS](../REPAIRS.md)。默认不使用本目录原 main.py 进行统一零样本实验；请执行上级 `run.py` 或 `run_linux.sh`。作者预训练 CLIP ViT-B/32 保留并参与更新，训练只读固定纯已见5000样本，最终评价四口径。

以下保留作者原说明与论文链接。

---

# DDSPH 
Source code for ICML 2026 paper “Deep Discriminative Structure Proxy Hashing for Cross-modal Retrieval”

## Training

### Processing dataset
Refer to [DSPH](https://github.com/QinLab-WFU/DSPH)

### Download CLIP pretrained model
Pretrained model will be found in the 30 lines of [model/clip/clip.py](https://github.com/openai/CLIP/blob/main/clip/clip.py). This code is based on the "ViT-B/32".

You should copy ViT-B-32.pt to this dir.

### Start
> python main.py
