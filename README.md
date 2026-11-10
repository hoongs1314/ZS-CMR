# ZS-CMR：零样本跨模态检索实验复现

用于集中管理零样本跨模态检索相关论文的代码、复现适配与方法修改，以图文检索为主要研究落点。各论文保留独立目录和环境说明；可迁移的相关工作也收录在内，并在下表标明任务范围。

## 论文与代码目录

| 目录 | 对应论文 | 原始代码 / 实现来源 | 当前用途与入口 |
|---|---|---|---|
| [TZSHML](TZSHML/README.md) | Two-stage zero-shot sparse hashing with missing labels for cross-modal retrieval，PR，2024 | [szq0816/TZSHML](https://github.com/szq0816/TZSHML) 的 MATLAB 代码移植至 NumPy/SciPy | 固定三折入口 `run_fixed_fold.py`；训练和验证范围以子目录记录为准。实际码维度与有效位置数分别记录，完整方案见子目录。 |
| [MSIH](MSIH/README.md) | [Meta-Semantic Induction for Generalized Cross-Modal Hashing](https://doi.org/10.1109/TMM.2026.3718259)，IEEE TMM，2026 | [WangBowen7/MSIH](https://github.com/WangBowen7/MSIH) | 广义跨模态哈希；作者代码及本地 GZSL 适配。`feature_prep/` 提取特征，`main_gzsl.py` 单组实验，`run_experiments.py` 批量实验。 |
| [Code_JFSE](Code_JFSE/README.md) | Joint Feature Synthesis and Embedding: Adversarial Cross-modal Retrieval Revisited | [CFM-MSG/Code_JFSE](https://github.com/CFM-MSG/Code_JFSE) | 作者实现，涵盖标准、零样本及广义零样本跨模态检索；入口 `demo.py`。 |
| [CSD](CSD/README.md) | [Cross-Modal Retrieval with Cauchy-Schwarz Divergence](https://arxiv.org/abs/2509.21339)，ACM MM，2025 | [JiahaoZhang666/CSD](https://github.com/JiahaoZhang666/CSD) | 交叉借鉴：CS/GCS 散度分布对齐；当前代码包含 KIT-ML 多模态检索流程，入口 `train.py`。迁移到零样本图文检索仍需数据和评价协议适配。 |
| [AG-MIH-reproduce](AG-MIH-reproduce/README.md) | [Attribute-Guided Multiple Instance Hashing Network for Cross-Modal Zero-Shot Hashing](https://doi.org/10.1109/TMM.2022.3190222)，IEEE TMM，2023 | 本仓库依据论文重建的实现，非作者源码 | 历史复现与诊断；已退出当前对比计划。保留固定三折适配、原入口及旧结果重评，不继续训练或扩展。 |

论文及来源对应关系依据各目录 README、原论文和作者仓库核对。MSIH 与 AG-MIH 的 GZSL 适配复用项目固定三折数据与索引；AG-MIH 原论文类别文本查询入口仍单独保留。JFSE 等其他入口也有各自设定，跨方法比较仍需对齐监督信息、特征、检索域和指标定义。

## 使用方式

```bash
git clone https://github.com/hoongs1314/ZS-CMR.git
cd ZS-CMR
```

各论文源码由此仓库直接跟踪，普通克隆即可取得，不需要初始化子模块。

进入相应论文目录，按该目录 README 配置独立 Conda 环境、数据和运行参数。不同项目依赖不同，不在根目录维护统一训练环境。数据整理工具已经迁入 `data_access`，原 `dataset_extra` 目录已退役。

## 文件管理

- 提交源码、环境与依赖说明、共享配置模板、数据格式及划分说明、必要文档图件和整理后的结果表。
- 根目录 `.gitignore` 统一忽略任意层级的 `runs/`、`outputs/`、`logs/`、`__pycache__/`、虚拟环境、权重、检查点、大型特征文件和下载包。
- 原始数据、特征和训练产物保存在仓库外，或各项目已经忽略的目录内。`.gitignore` 不会自动取消对既有文件的跟踪。
- `data/`、`dataset/`、`datasets/`、`models/` 可能包含加载器或模型源码，避免整目录一律忽略；根目录 `/datasets/` 专门预留给本地数据。CSV、JSON、YAML 和 tokenizer 词表默认保留，提交前检查实际内容。
- 本机路径放入 `*.local.yaml`、`*.local.json` 等被忽略的配置，仓库只保留可填写的示例。MSIH 的具体规则见其 README 第 6 节。

## 新增论文

以方法简称创建普通目录，将源码放入其中；若来自另一个 Git 仓库，先在仓库外保存其来源与历史，再导入源码，避免把嵌套 `.git` 作为子仓库指针提交。

同时补充上表，并在子目录 README 记录论文链接、作者代码来源、原始版本、环境、数据契约、训练与评价入口。修改数据、特征、划分或方法时记录对应差异；实验结果随数据和评价设置一同保存。

各目录中的原有版权声明和第三方许可证继续保留。代码使用遵循对应来源的许可条件。

## 共享数据接入

原 dataset_extra 处理代码已纳入 [data_access](data_access/README.md)。支持按单个或多个模型、数据集规划和准备所需数据格式，复用既有三折与特征，不触发训练或重新划分。大型数据继续保存在仓库外。历史工具保留在 data_access/legacy，当前执行以统一指南 1.1.2 和新入口说明为准。

## 其他已接入项目与公共功能

- [MDVAE](MDVAE/README_GZSL.md)：第三方参考实现及连续表征、共享随机投影适配；未确认官方代码。入口 `run_experiments.py`、`run_mirflickr_v112.py`、`evaluate_v112.py`。
- [ZSDH_ACC](ZSDH_ACC/README_GZSL.md)：MATLAB/Octave 作者实现及固定数据接入，入口 `run_gzsl.m`。
- [DePro](DePro/ADAPTATION.md)、[PuXIM](PuXIM/ADAPTATION.md)：作者源码保留在各自 `author/`，必要适配在方法目录；共用 [recent_a_common](recent_a_common/README.md)。
- [normal-hashing](normal-hashing/README.md)：IDGH、DPBE、DDSPH、KDPH 四种跨模态哈希及统一接入，入口 `run.py`。
- [simple-baselines-v112](simple-baselines-v112/README.md)：冻结 CLIP 连续检索、随机超平面和训练集拟合的共享 PCA/ITQ。
- [evaluation](evaluation/README.md)：迁移后的历史评分接口；新版四口径评分继续由各项目评价模块实现。
- [metric_comparison_20261108](metric_comparison_20261108/README.md)：历史指标比较工具，生成的结果不提交。

JFSE 的固定三折适配和环境说明见 [README_GZSL](Code_JFSE/README_GZSL.md)、[GPU_SETUP](Code_JFSE/GPU_SETUP.md)。各项目运行范围、设备及指标以 [统一指南 1.1.2](零样本跨模态检索固定实验指导方案.md) 和实际授权为准；历史脚本中的设备默认值需在运行前核对。

## 本次 Git 整理规则

运行锁、部署快照、批次输出清单 `plan_v11.json`、自动检查报告和本机配置不纳入 Git；已有磁盘文件保留。历史重评需要原机器保留的批次清单，异地运行需按实际输出另行提供。AG-MIH 的 `configs/paths.server.json` 可从共享的 `configs/paths.example.json` 复制后填写。

论文 PDF 在文献库维护。模型必需的 CLIP `.txt.gz` 词表、KDPH `codetable.xlsx`、作者源码与文档图件继续跟踪；不整体忽略 `data/` 或 `models/`。依赖清单和环境版本文件保留。源码整理及提交不触发训练，也不代表已经完成全部实验。
