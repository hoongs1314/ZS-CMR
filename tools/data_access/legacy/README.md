# dataset_extra：公共数据整理、固定划分与项目特征适配

本目录服务 `~/codes/ZS-CMR` 下的图文检索实验。原始图片、标签、缓存与训练结果保存在 `~/datasets` 或项目自己的输出目录；这里保存处理代码与协议说明。

## 目录与对应项目

| 目录                      | 作用与主要入口                                                                                        | 对应项目                                       | 输入 → 输出                                                           |
|-------------------------|------------------------------------------------------------------------------------------------|--------------------------------------------|-------------------------------------------------------------------|
| `crossmodal_data_prep/` | `prepare_datasets.py` 整理原始图片路径、文本、完整标签和样本 ID                                                   | 公共基础层，MSIH、JFSE、ZSDH-ACC 均复用；其他方法可按数据契约接入  | 原始 COCO/NUS-WIDE/MIRFlickr → `processed/*_base`                   |
| `gzsl_splits_v1.1/`     | `make_gzsl_splits.py` 定义类别级三折与训练/查询/图库                                                         | 公共实验协议；本次只读取已经生成的索引                        | `*_base` → `processed/*_splits`                                   |
| `msih_feature_prep/`    | 指向 `../ZS-CMR/MSIH/feature_prep` 的符号链接；`extract_msih_features.py` 提取冻结 CLIP 全局及逐头特征            | MSIH 原始用途；其中全局特征也用于本次 JFSE、ZSDH-ACC 统一特征适配 | 基础数据＋固定三折＋CLIP 权重 → `features/*_clip_heads`                       |
| `zscmr_common/`         | `prepare_common.py` 核验并导出已有全局特征；`extract_class_semantics.py` 提取类别名称语义；`evaluate_codes.py` 统一评价 | JFSE、ZSDH-ACC；评价沿用 MSIH 已有 GZSL 指标实现       | 既有 MSIH 缓存 → `processed/*_clip_global`；类别名称 → `*_class_semantics` |

`crossmodal_data_prep/` 内也保留过往划分脚本。当前后续实验以 `gzsl_splits_v1.1/` 的协议和服务器 `*_splits` 的**现有文件**
为准，不通过重新执行脚本替代原索引。

## 已有数据与固定三折

| 数据集标识       |   候选样本 | 类别 | 每折训练 | 每折查询 |   每折图库 |
|-------------|-------:|---:|-----:|-----:|-------:|
| `nuswide`   | 190421 | 21 | 5000 | 4000 | 186421 |
| `coco2017`  | 122218 | 80 | 5000 | 4000 | 118218 |
| `mirflickr` |  22483 | 24 | 5000 | 4000 |  18483 |

类别分组和列映射来自 `classes.json`，三折依次以 A/B/C 为未见组。训练只取纯已见样本；查询含 2000 个纯已见及 2000
个含未见样本。多标签混合样本保留全部标签，进入含未见池。图库是全部候选减查询，包含训练样本。没有单独验证集，不使用查询标签选模型。

原始全局 `row_index` 对应 `*_base/samples.jsonl`。本次导出的紧凑全局特征按 `row_indices.npy` 映射回原行号；不能把紧凑数组位置直接当原行号。NPZ
保留零基原行号，MAT 文件中的 `foldN_train/query/gallery` 是供 MATLAB 使用的一基紧凑下标；MAT 的 `row_indices` 仍为零基原行号。

## 使用现有材料

已有特征与划分已经完整，日常实验直接使用，不需要重新生成：

```bash
conda activate torch221
cd ~/codes/ZS-CMR/MSIH
python -B main_gzsl.py --mode check --fold 1 \
  --features ~/datasets/features/coco2017_clip_heads \
  --splits ~/datasets/processed/coco2017_splits
```

JFSE 的接入入口为 `../ZS-CMR/Code_JFSE/run_gzsl.py`，使用 `jfse_tf215_gpu`，默认物理 GPU 0；原 CPU 环境 `jfse_tf115`
保留。ZSDH-ACC 的入口为 `../ZS-CMR/ZSDH_ACC/run_gzsl.m`，使用 `zsdh_octave`。详细命令和适配差异见各项目 `README_GZSL.md`。

JFSE 所需真实全局特征和类别名称语义均已备好。新增零样本分支在后续训练批次中使用本折未见类别语义与噪声在线生成特征，不需要在本目录预生成伪图或伪特征。2026-11-06
先完成该分支静态核验，随后按用户要求适配 GPU；设备运算及模型构图检查见项目 `GPU_SETUP.md`。本次未执行 JFSE
前向或训练，此前烟雾记录对应旧的已见类路径。

后续已补齐 MIRFlickr 的 `mirflickr_clip_global`（22483 条既有特征导出）和 `mirflickr_class_semantics`（24
个类别名称向量）。类别映射、完整标签及三折数组与本地冻结基准逐项一致；没有重抽样。导出入口 `zscmr_common/prepare_common.py`
已支持 `--dataset mirflickr`。JFSE 三数据集的一键训练与日志说明见 `../ZS-CMR/Code_JFSE/FULL_TRAINING.md`，脚本已生成但未启动。

历史记录（2026-11-06，旧服务器）：`torch221` 在当时检查时存在 NumPy 2.2.6 与 SciPy 1.12.0 依赖冲突，因此复制为 `zscmr_torch221` 并在隔离环境中使用 NumPy
1.26.4；共享环境未改动。2026-11-06 本任务已获准使用物理 GPU 0，当前小规模 GPU 验证显式使用 `cuda:0`，不设置
`CUDA_VISIBLE_DEVICES` 重映射。

## 重新导出与特征选择

此前 COCO/NUS-WIDE 的 312639 条及后续 MIRFlickr 的 22483 条原特征均已逐项检查样本 ID、行号、标签、全局特征及头特征的形状、类型、有限值；
`report.json` 保存输出 SHA-256 与固定划分哈希。全局特征是原始 float32 CLIP ViT-B/16 512 维输出，未额外 L2 归一化；COCO
保留原有多 caption 编码均值。

若以后确需导出新版本，应使用新的空输出目录。例如：

```bash
conda activate torch221
cd /home/gmn/codes/dataset_extra/zscmr_common
python -B prepare_common.py --dataset coco2017 \
  --expected expected_server_splits.json \
  --output ~/datasets/processed/coco2017_zscmr_clip_global_NEW
```

此操作读取已有缓存，不运行图像编码器。CLIP 类别语义仅使用 `classes.json` 的类别名，模板为 `a photo of a {class}.`，输出 512
维原始向量；它是本项目统一语义输入，不标称论文原始人工属性或词向量。完整 token/patch 输入或其他骨干仍需另行提取，继续复用同一三折。

## 评价与核验记录

统一混合图库使用一次排名。已见语义和未见语义各按对应标签重合判断相关；混合查询参与两项。主要指标沿用 MSIH 的 MAP@50，AP 分母为
`min(完整图库相关项数, 50)`，零相关查询记 0；汉明距离并列按全局行号升序。若改用作者其他 AP 分母，应单独标记，不能混列。

服务器原始三折与本地备份逐数组一致。哈希差异来自 NPZ/JSON 保存格式，以及协议中路径、运行环境和部分来源文件哈希的差异。保留原件，不覆盖或重抽。对照结果在
`zscmr_common/split_comparison.json`。

此前安装、六组数据接入与小规模运行日志：`/home/gmn/logs/ZSCMR/setup_20261106/`。新增 JFSE 未见类分支的静态核验单独记录在
`/home/gmn/logs/ZSCMR/jfse_zero_shot_20261106/`，旧烟雾记录不验证新分支。用户明确仅准备后，未再训练或更新参数；没有启动完整训练或正式基准矩阵。
