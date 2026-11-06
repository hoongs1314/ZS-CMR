# ZS-CMR：零样本跨模态检索实验复现

用于集中管理零样本跨模态检索相关论文的代码、复现适配与方法修改，以图文检索为主要研究落点。各论文保留独立目录和环境说明；可迁移的相关工作也收录在内，并在下表标明任务范围。

## 论文与代码目录

| 目录 | 对应论文 | 原始代码 / 实现来源 | 当前用途与入口 |
|---|---|---|---|
| [MSIH](MSIH/README.md) | [Meta-Semantic Induction for Generalized Cross-Modal Hashing](https://doi.org/10.1109/TMM.2026.3718259)，IEEE TMM，2026 | [WangBowen7/MSIH](https://github.com/WangBowen7/MSIH) | 广义跨模态哈希；作者代码及本地 GZSL 适配。`feature_prep/` 提取特征，`main_gzsl.py` 单组实验，`run_experiments.py` 批量实验。 |
| [Code_JFSE](Code_JFSE/README.md) | Joint Feature Synthesis and Embedding: Adversarial Cross-modal Retrieval Revisited | [CFM-MSG/Code_JFSE](https://github.com/CFM-MSG/Code_JFSE) | 作者实现，涵盖标准、零样本及广义零样本跨模态检索；入口 `demo.py`。 |
| [CSD](CSD/README.md) | [Cross-Modal Retrieval with Cauchy-Schwarz Divergence](https://arxiv.org/abs/2509.21339)，ACM MM，2025 | [JiahaoZhang666/CSD](https://github.com/JiahaoZhang666/CSD) | 交叉借鉴：CS/GCS 散度分布对齐；当前代码包含 KIT-ML 多模态检索流程，入口 `train.py`。迁移到零样本图文检索仍需数据和评价协议适配。 |
| [AG-MIH-reproduce](AG-MIH-reproduce/README.md) | [Attribute-Guided Multiple Instance Hashing Network for Cross-Modal Zero-Shot Hashing](https://doi.org/10.1109/TMM.2022.3190222)，IEEE TMM，2023 | 本仓库依据论文重建的实现，非作者源码 | 属性引导零样本哈希；入口 `train.py`、`evaluate.py`。实现假设及数据契约见该目录文档；当前 README 记录为静态检查阶段。 |

论文及来源对应关系依据各目录 README、原论文和作者仓库核对。MSIH 的自定义 GZSL、JFSE 的零样本检索、AG-MIH 的类别文本查询具有不同输入与评价设定，比较结果前需对齐类别划分、监督信息、特征与指标。

## 使用方式

```bash
git clone https://github.com/hoongs1314/ZS-CMR.git
cd ZS-CMR
```

各论文源码由此仓库直接跟踪，普通克隆即可取得，不需要初始化子模块。

进入相应论文目录，按该目录 README 配置独立 Conda 环境、数据和运行参数。不同项目依赖不同，不在根目录维护统一训练环境。MSIH 的部分数据整理工具位于仓库外，详情见其 README。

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
