# PZSH 各折接入说明

> 本文中的 v2 数据划分和独立命令仅作规划参考，不执行。项目默认使用 [v1 固定三折](../../../docs/configuration/protocol_v1.md)，独立脚本不会自动适配 v1。
作者仓库 https://github.com/caoyuan618/PZSH ，固定提交
`3661fb194f55af48ec851aa1d9de65bf09f6a8e7`。原文件校验见 UPSTREAM.json。
作者文件保持原样，新增入口独立保存。依赖见原 README 和 requirements.txt；
BLIP_main、BLIP_base.pth、T2I-Adapter 以及原训练数据没有随代码下载。

## 当前范围

已接入v2 固定划分索引、原图像模型推理及公共哈希评分。任务明确为 **I2I**。
这是作者模型固定后的迁移测试接口，同一模型编码一次供各折复用。
**图文双向、多标签训练的方案尚待用户确认，尚未实现。**
没有将文本替换为配对图像，未修改原损失或用冻结 CLIP 特征替代 PZSH。

各折使用指南 1.1.3 的既有 query/gallery 和类别列；完整候选库、四口径、
tie-aware mAP@ALL、P@50、补充 mAP@50、每折 H 和逐查询数据均保存。
各折等权汇总；空查询组保持缺失，不补零。I2I 结果单独留档，不进入 I2T/T2I 方法排名。
seen/unseen 仅指目标测试分组；原训练类别/样本与目标数据的交集需要单独审计。
原始 AWA/CUB 训练和本项目每折全部纯已见训练是不同协议。

## 独立入口

- `train_with_checkpoints.py`：复制自当前作者 train.py，仅增加 seed 记录、原模型最佳及最终轮检查点保存；原优化器、损失、选轮和数据划分保持不变。最佳仍按作者测试
  mAP@topK 选择。
- `fixed_three_fold.py check`：只读检查数据集的各折，核对纯已见训练、独立查询、完整库和标签隔离。
- `fixed_three_fold.py encode`：加载上述检查点，用作者图像变换和 encoder_q 编码目标数据。调用 encoder_q，避免作者
  net.forward 在推理时更新动量分支；零值固定编码为+1。
- `fixed_three_fold.py evaluate`：检查行号和码值，用公共 evaluate_direction_v11 逐折 I2I 评分。
- `test_integration.py`：行号、二值码、并列与混合语义及等权汇总测试。

训练权重被删除时必须恢复已有完整检查点，或重新训练。作者原训练入口只保存二值码，
旧 AWA2 二值码无法编码三个新数据集。本次没有启动训练、生成图片或安装依赖。

## 命令

以下在本方法目录执行。服务器显式使用物理 GPU 1，不设置 CUDA_VISIBLE_DEVICES。
作者原默认设备 cuda:0；新增命令显式传入 cuda:1。GPU运行均待服务器实测。

只读核对（splits直接指向单个数据集的现有划分目录）：

```bash
python -B fixed_three_fold.py check --dataset mirflickr --splits ../../../tools/data_access/gzsl_splits_v2/mirflickr
```

原作者数据和 BLIP 准备齐全后，下面是带检查点保存的原始训练入口示例。
本次未执行；训练预算和是否使用该原始训练路线需与各折用途一起确认：

```bash
python train_with_checkpoints.py --dataset AWA --device cuda:1 --bits 32 --epochs 50 --seed 2024 --save_path outputs/awa_32_seed2024
```

对固定模型进行目标图像编码（路径必须替换为已核实的真实材料）：

```bash
python fixed_three_fold.py encode --dataset mirflickr \
  --splits ../../../tools/data_access/gzsl_splits_v2/mirflickr \
  --samples ~/datasets/processed/mirflickr_base/samples.jsonl \
  --image-root /path/to/mirflickr/images \
  --checkpoint outputs/awa_32_seed2024/AWA_final_bit32.pt \
  --blip-weights /path/to/BLIP_main/models/BLIP_base.pth \
  --med-config /path/to/BLIP_main/configs/med_config.json \
  --device cuda:1 --output outputs/mirflickr_awa32_codes

python fixed_three_fold.py evaluate --dataset mirflickr \
  --splits ../../../tools/data_access/gzsl_splits_v2/mirflickr \
  --codes outputs/mirflickr_awa32_codes/codes.npz \
  --metadata outputs/mirflickr_awa32_codes/metadata.json \
  --device cuda:1 --output outputs/mirflickr_awa32_three_folds
```

nuswide、coco2017 同样使用各自固定划分和基础清单；不重抽样。
输出目录必须不存在，避免覆盖历史产物。代码、输入、指南和评分文件均保存 SHA256。
编码文件为 rows 与 image_codes；metadata记录权重、训练来源和二值化规则。
results.json保存逐折及mean_three_folds；fold_*_per_query.npz保留每个查询的评分。

## 验证与未完成项

本地测试只覆盖协议与评分接口，不验证 BLIP 权重、原图推理或训练收敛。
执行 `python -B test_integration.py`。真实数据各折 check 不运行模型。
完整 BLIP 环境、SD生成材料、模型权重、训练与真实编码、GPU1验证尚未完成。
本目录保留新克隆的独立 .git；未提交主仓库，后续纳入父仓库时需明确采用普通目录或其他管理方式。

