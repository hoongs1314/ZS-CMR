# 普通跨模态哈希基线：IDGH / DPBE / DDSPH / KDPH

四个作者项目作为普通目录直接纳入 ZS-CMR，不使用子模块。训练保留各自 CLIP ViT-B/32、哈希头、主要损失与优化过程；统一入口只使用既定纯已见训练名单，并按实验指南 **1.1.1** 计算双向四口径结果。定位是“统一条件下的适配复现”。

作者版本固定在 [sources.json](sources.json)。原始完整 Git 克隆保存在仓库外 `E:\Master\文献阅读\阅读工作\临时处理\normal-hashing-20261109`。原版权说明、许可证、分词词表与 KDPH 码表均保留。各目录原始 README 内容仍在，**本项目实验请使用下面的统一入口，原 main.py 仍对应作者的数据与评价流程**。

## 已完成的验证

- 四种方法均已使用原始 OpenAI ViT-B/32 权重，在 MIRFlickr 第1折纯已见训练样本上完成 CPU 参数更新与独立图文编码。IDGH 额外执行全局协方差估计与生成分支；DPBE 实际执行5次后验采样及 Hessian 更新。
- 每种方法抽查的4张图片及4条文本分别产生4个不同的32位码，参数与梯度数值有效。记录见 [validation](validation)。这属于流程检查，未进行完整收敛实验。
- 小骨干单元检查覆盖四种方法的反向传播；评分检查包含并列组排列穷举、存储顺序不变性、128位码、混合语义、空查询组、无相关候选与小候选库。
- 本地九组固定划分均通过样本隔离与类别检查。原始 ViT-B/32 权重 SHA256 已核对。
- **Linux/CUDA 和作者默认大批量显存占用尚未实际运行。** Linux 上先执行下述 `preflight` 和 `smoke`，再逐个正式训练。小规模通过不等同于全部轮数收敛或全部配置的显存保证。

## Linux 环境与权重

建议每种方法使用独立 Python 3.11 环境。先按目标机器的驱动安装可用、版本匹配的 PyTorch/torchvision；不要直接套用 KDPH 原 requirements 中跨 Python 版本混杂的锁定列表。

```bash
cd /home/gmn/codes/ZS-CMR/normal-hashing
python3.11 -m venv .venv-idgh
source .venv-idgh/bin/activate
# 使用本机已验证的 CUDA 安装方式安装匹配的 torch 和 torchvision。
python -m pip install -r requirements-adapter.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
python test_protocol.py
python test_method.py --method IDGH
python prepare_clip.py /home/gmn/datasets/model_weights/ViT-B-32.pt
```

其他方法环境同样安装 `requirements-adapter.txt`。DPBE 统一入口直接加载其随仓库附带的 Stochman 源码，无需 `setup.py install`，也不会用 PyPI 同名包替代作者版本。`nvidia-ml-py` 提供 `pynvml` 导入。本地验证组合为 Python 3.11.8、torch 2.11.0+cpu、torchvision 0.26.0+cpu；完整包版本见验证目录。

模型权重约354 MB，不纳入 Git。原始下载地址来自作者附带 CLIP 实现，脚本会校验 SHA256；已有同名但不同内容的文件不会被覆盖。不得用现有 ViT-B/16 冻结特征替换这里的端到端 ViT-B/32。

## 数据是否需要处理

**不需要重新生成数据集或随机划分，也不需要把全部数据重新导出成作者的 MAT 格式。** 适配器直接读取：

| 输入 | 默认位置/内容 |
|---|---|
| 原始图像与文本索引 | `/home/gmn/datasets/processed/{dataset}_base_v1/{samples,texts}.jsonl` |
| 固定类别与样本名单 | `/home/gmn/datasets/processed/{dataset}_gzsl_v2/` 中 `labels_task.npy`、`classes.json`、`fold_1/2/3.npz` |
| 图像根目录 | 从基础数据 `metadata.json` 的 `image_root` 读取 |
| 权重 | `/home/gmn/datasets/model_weights/ViT-B-32.pt` |

`dataset` 为 `nuswide`、`coco2017`、`mirflickr`。保留原始全局行号；基础表包含未纳入实验的行，不得把 `eligible` 子集压缩后仍使用原行号。

- NUS-WIDE 只取 `:tags_1k` 用户标签文字；MIRFlickr 只取 `:tags`，不把 raw_tags 另当第二份文本；COCO 保留每图全部 caption。
- 训练沿用作者的随机 caption 选择、分词、图像变换，KDPH 的图文增强与 Hungarian 二值噪声机制保留。
- 测试每图所有 caption 独立编码，对**连续哈希输出**求均值后取符号；DPBE 先按作者方式平均后验样本输出，再聚合 caption。图像编码不读文本，文本编码不读图片或真实查询标签。零值统一映射到 +1。
- 训练标签只映射本折已见列，以配置代理/统计量的类别数；完整标签保留用于最终四口径计分。图文配对与所有最终名单不变。
- `preflight` 会核对全体 eligible 图像存在、文本关联、训练类别隔离、权重校验值，并实际读取少量图像及分词。损坏图像或路径变动须修正来源，不能自动跳过导致重排。

## 逐个运行

项目默认使用**物理 GPU 1**，不设置 `CUDA_VISIBLE_DEVICES`。作者脚本中的 GPU 0/3 或硬编码设备不用于统一入口。

```bash
# 参数依次为：方法 数据集 折 码长 训练种子 操作
bash run_linux.sh IDGH mirflickr 1 32 0 preflight
bash run_linux.sh IDGH mirflickr 1 32 0 smoke
bash run_linux.sh IDGH mirflickr 1 32 0 train

# 其他方法按同样顺序，先 preflight、smoke，再 train
bash run_linux.sh DPBE nuswide 1 32 0 smoke
bash run_linux.sh DDSPH nuswide 1 32 0 smoke
bash run_linux.sh KDPH nuswide 1 32 0 smoke
```

默认结果目录为 `/home/gmn/outputs/normal-hashing/{method}/{dataset}/fold{fold}/{bits}bit/seed{seed}/{action}`。新训练拒绝覆盖已有目录；重试请设置新的 `OUTPUT_ROOT`。可用 `DATA_ROOT`、`CLIP_PATH` 覆盖默认位置。`smoke` 用少量既定训练样本、较小批量，**不会输出正式测试成绩**，且不复用其模型启动正式训练。

正式训练默认沿用作者代码轮数与批量：IDGH 101轮/64，DPBE 200轮/300，DDSPH 100轮/128；KDPH 读取对应数据集、码长 YAML。8/128 bit 在 KDPH 中沿用该数据集32 bit配置，仅改变码长并读取对应码表阈值，明确属于配置适配。三数据集、三折、种子0/1/2及五种码长需分别运行，不由脚本自动扩展任务。

显存不足时可明确追加 `--batch-size N`，其实际值写入 manifest；这会影响批内损失与优化轨迹，应记录为必要配置适配。`--eval-batch-size` 仅改变独立编码批量。不要因为最终测试成绩低而反复调整参数或选轮数。

```bash
# 明确指定一次运行规模，不启动其他折、种子或方法
bash run_linux.sh DPBE nuswide 1 32 0 train --batch-size 64 --eval-batch-size 32
```

统一入口支持 `run.py --help`、`evaluate --checkpoint ...`。正式训练保存 `final.pt`（网络、代理/统计量及优化器状态），再编码和评分；若评价中断，可以加载该最终模型重新评价，无需重训。当前没有中途训练断点续训入口，训练中断应保留输出后从头重跑。

## 评价和记录

固定5000纯已见训练、4000最终查询和原完整 gallery。只在固定最后轮数评价，禁用作者基于最终查询的最佳模型选择。默认未使用额外检查标签选参。

保存图搜文/文搜图的 `seen_semantics`、`unseen_semantics`、`pure_unseen`、`mixed_unseen_semantics`：mAP@ALL、P@50、历史 mAP@50及H。统一解析 tie-aware 排序，不按样本编号打破汉明距离并列。另存 overall、pure_seen、mixed_any_label；本入口尚未自动生成指南第4.2节额外候选库/逐类补充分析，当前交付覆盖用户要求的四口径主比较。

`manifest.json` 保存输入 SHA256、作者配置、实际参数、指南/评分版本、种子和 Git 提交；`codes.npz` 保存全局样本行号及两模态二值码；`per_query.npz` 保存逐查询三类语义评分；`metrics.json` 保存汇总。真实未见查询标签只参与评分。

修复与保留边界详见 [REPAIRS.md](REPAIRS.md)。
