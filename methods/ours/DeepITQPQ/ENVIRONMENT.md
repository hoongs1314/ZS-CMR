# DeepITQPQ 配对监督基线

本项目对应 3090 归档的 `PuXIM-ML-hash-pq-paired`。图文 CLIP ViT-B/16 学生可训练，教师冻结。文字查询用原配图片作正例，用随机抽到的标签无交集图片作负例。预热 1 轮后，用本折训练图文校准共享 PCA、ITQ 旋转和 PQ 初始码本，随后联合训练五个码长。训练保留原有汉明辅助损失，压缩检索统一用 PQ-ADC 评价，另存连续余弦成绩。

## 从仓库根目录运行

复用仓库的 PyTorch CUDA 环境、支持 BF16 的 GPU、已配置的 OpenAI CLIP 权重、固定数据与检查名单。路径配置见 [公共运行说明](../../../docs/configuration/runtime_setup.md)。

```bash
python -m methods.ours.DeepITQPQ.run_experiment --datasets coco2017 --folds 1 2 3 --device cuda:0 --output runs/DeepITQPQ-coco
```

续跑同一目录时加 `--resume`。默认种子 2024，各折直接复用原配对基线的已选轮数。NUS-WIDE 为 10/10/20，COCO2017 和 MIRFlickr 为 10/10/10。轮数来自 3090 逐折配置中的 `selection.selected_epoch`。新入口可以独立启动，无需访问旧运行目录。

## 后续改造入口

- `backbone.py` 定义图像、文本编码和教师净化目标。训练与检索共用编码路径。
- `model.py` 组装模型并定义配对、局部交互与联合量化损失。
- `quantization.py` 定义 8、16、32、64、128 bit 的共享量化头。
- `training.py` 负责训练、校准和恢复，`scoring.py` 和 `summary.py` 负责按方向评分及三折汇总。

历史结果在实验统计目录的 `PuXIMH-paired_3090_20261123_三折完整指标.json`。32 bit PQ-ADC 未见语义 mAP@ALL 双向三折均值为 NUS-WIDE 44.31%、COCO2017 39.64%、MIRFlickr 52.22%。
