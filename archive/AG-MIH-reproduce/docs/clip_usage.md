# Inception 区域与已有 CLIP 文本接入

默认方案：原图进入可微调的 Inception v3，产生 64×2048 空间区域；文本复用冻结 OpenAI CLIP ViT-B/16 的512维 `text_feat`
。CAR、TTA、ATH 和多实例细化沿用现有实现，TTA 输入维度自动从元数据读取。保留训练文本属性代理及固定三折协议，属于适配实验。

## 数据与模型材料

服务器项目目录：`/home/gmn/codes/ZS-CMR/AG-MIH-reproduce`。以下命令在该目录执行。

- 基础数据：`/home/gmn/datasets/processed/{dataset}_base_v1`。
- 固定划分：`/home/gmn/datasets/processed/{dataset}_gzsl_v2`。
- 现有缓存：`/home/gmn/datasets/features/{dataset}_msih_v1`。
- 本项目新文本目录：`/home/gmn/datasets/features/{dataset}_agmih_clip_text_v1`。
- 原图和预训练权重的路径在 `configs/paths.server.json`，迁移到其他机器时另存配置并调整路径。

原始文本仍用于每折仅5000条训练样本的属性词表拟合，不能只保留向量。COCO 使用全部 caption，CLIP
缓存已经取其均值，本步骤不再次池化或归一化。每折图像骨干独立初始化和训练；训练后图像表示不能跨折复用。

图像使用 Inception 官方权重预处理：短边342、中心裁剪299、ImageNet均值/标准差；输入 RGB，并启用骨干内部的
`transform_input=True`，将归一化结果转换到官方权重所用的输入尺度；训练与评价均保留此变换。Mixed_7c
输出8×8区域。该预处理是重建选择，未确认与作者历史实现完全一致。使用本地 `inception_v3_google-0cc3c7bd.pth`
初始化，不自动下载；权重下载需用户批准。现有 CLIP 图像全局/注意力头特征不接入此路径。

## 整理已有文本缓存

这一入口仅读取文件和复制 NumPy 数组，不导入 torch、不运行 BERT/CLIP，也不产生新的模型特征。原缓存、基础数据、划分保持只读。NPY
字典含 pickle，只处理本项目可信缓存。

```bash
python -B prepare_gzsl_clip_text.py --dataset mirflickr --base /home/gmn/datasets/processed/mirflickr_base_v1 --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2 --source /home/gmn/datasets/features/mirflickr_msih_v1 --output /home/gmn/datasets/features/mirflickr_agmih_clip_text_v1 --image-root /home/zjl/MYHDD2/public_datasets/flickr25k/mirflickr
python -B prepare_gzsl_clip_text.py --dataset coco2017 --base /home/gmn/datasets/processed/coco2017_base_v1 --splits /home/gmn/datasets/processed/coco2017_gzsl_v2 --source /home/gmn/datasets/features/coco2017_msih_v1 --output /home/gmn/datasets/features/coco2017_agmih_clip_text_v1 --image-root /home/zjl/MYHDD2/public_datasets/coco/coco2017
python -B prepare_gzsl_clip_text.py --dataset nuswide --base /home/gmn/datasets/processed/nuswide_base_v1 --splits /home/gmn/datasets/processed/nuswide_gzsl_v2 --source /home/gmn/datasets/features/nuswide_msih_v1 --output /home/gmn/datasets/features/nuswide_agmih_clip_text_v1 --image-root /home/zjl/MYHDD2/public_datasets/NUSWIDE/Flickr
```

已有完整输出时直接复用，不重复执行。输出目录必须尚不存在；中断或失败的目录没有完整元数据，不得当作可训练数据。重试另选新输出目录并同步配置，不覆盖已有目录。

处理会核验原缓存完成状态、骨干权重指纹、基础文件与三折指纹、manifest全量覆盖、样本ID、标签、全部文本ID、float32维度与有限值。图像检查覆盖候选原图的路径存在性，不解码全部图片。输出
`text.npy`、`rows.npy`、`sample_ids.npy`、`text_counts.npy`、逐文件来源指纹 `source_records.jsonl`、`metadata.json`、
`report.json`。同一文本目录三折共用。

## 环境和运行

本路径依赖 PyTorch、torchvision、NumPy、Pillow；无需安装 transformers 或下载 BERT。沿用兼容的现有 CUDA 环境，不因整理文本更换
PyTorch。

2026-11-06 经用户授权，服务器 `torch221` 已从被 pip 覆盖的 NumPy 2.2.6 恢复为 Conda NumPy 1.26.4。保持 torch
2.2.1+cu118、torchvision 0.17.1+cu118、Pillow 11.2.1 及其他依赖版本不变。`pip check` 无冲突，NumPy/PyTorch 双向数组转换和物理
GPU 1 的最小张量运算通过，13项数据与指标测试通过。未运行神经网络前向/反向、训练或正式评价。

服务器统一入口默认物理 `cuda:1`，参数是设备编号，不是GPU数量。不设置 CUDA_VISIBLE_DEVICES；不可用时停止，不回退CPU。

以下仅预览三折命令，不运行训练：

```bash
python run_gzsl.py --paths configs/paths.server.json --dataset mirflickr --output runs/mirflickr_clip_3fold --device cuda:1
```

在权重、环境和 CUDA 检查具备条件后，用户执行时追加 `--execute`；另外两套数据替换 `--dataset`
和独立输出目录。入口逐折训练、评价并汇总，训练种子默认2026，固定末轮权重，统一库双向mAP@50，不用查询标签选模型。训练相关命令尚未实际执行。

可选 BERT 对照继续使用 `prepare_gzsl_text.py`，另存输出；同一次三折汇总不得混用不同编码器或不同特征指纹。旧环境和原论文对照见
`gzsl_usage.md`、`legacy_usage.md`。

## 同步与保留

本地与服务器代码通过 Git 提交同步，只提交本项目改动。服务器已有未提交的 `requirements.txt` 保留；不提交特征、权重、原始数据或运行产物。数据转换输出留在
`/home/gmn/datasets`，不进入代码仓库。

2026-11-06 已核对本地/服务器三套类别映射和九折全部索引数组（含顺序、形状、类型）一致，任务标签文件也逐字节一致；NPZ/JSON
序列化与运行路径信息造成文件 SHA 差异。锁文件保留本地指纹并增加这套经过核验的服务器完整文件指纹，未知指纹仍拒绝。证据见
`protocol_equivalence.json`。NUS 的 `texts.jsonl` 指纹也不同，但实际使用的 `tags_1k.npy`、`tag_vocabulary.json`
指纹一致；本路径只从这两个结构化文件取得 NUS 文本，未替换原文件。COCO 缓存内部标识 `coco` 对应任务标识 `coco2017`
，同时严格核对年份对应的来源及划分指纹。

服务器 `torch221` 已有兼容 PyTorch，保留其本地 requirements.txt 中移除 torch/torchvision
固定版本的修改；不要用原论文对照环境的版本清单重装整个服务器环境。NumPy统一固定为1.26.4。
