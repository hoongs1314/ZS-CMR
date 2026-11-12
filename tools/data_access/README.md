# 统一数据接入

在仓库根目录执行，依赖 numpy；MAT 导出还需要 scipy。模型环境各自保留。

```bash
python -B -m tools.data_access plan --models IDGH MDVAE TZSHML --datasets mirflickr nuswide
python -B -m tools.data_access prepare --models IDGH MDVAE TZSHML --datasets mirflickr nuswide --report /home/gmn/datasets/access_reports/batch_001.json
```

`plan` 只读列出所需任务。`prepare` 顺序核验、复用或生成模型所需格式，同一批次共享任务仅执行一次。数据根目录可通过 `--data-root` 指定。报告必须使用新文件名。不会训练、重抽划分、执行 PCA/ITQ 拟合或修改模型网络。

| 模型 | 接入数据 |
|---|---|
| IDGH、DPBE、DDSPH、KDPH、DePro、PuXIM | 基础图文清单及固定索引；图像变换与 tokenizer 继续使用模型原入口 |
| MSIH | 既有全局＋注意力头缓存；检查元数据和划分签名，张量由原加载器检查 |
| MDVAE、CLIP-cosine/RH/PCA-ITQ | 共享冻结 B/16 全局 NPY，完整标签及原行号映射 |
| JFSE、ZSDH_ACC | 共享全局 NPY/MAT、CLIP 类名语义 |
| TZSHML | 共享全局 NPY 的链接与专用 manifest；GloVe/作者属性仍由 TZSHML 自己处理 |

固定输入仍位于 `processed/{dataset}_base_v1`、`processed/{dataset}_gzsl_v2`。全局输出仍位于 `processed/{dataset}_zscmr_clip_global_v1`，兼容已有训练入口，无须移动既有数据。MAT 仅在模型声明需要时生成。TZSHML 的 `features/{dataset}_global512_tzshml_v1` 使用链接，不复制矩阵。

原始图片路径需在各模型原入口指定；这里检查图文 ID、文本和划分，不读取共享原图目录，也不保证训练权重或模型环境已经就绪。缺少基础清单或 MSIH 头特征时会停止，不自动进行大规模原图整理或 GPU 特征提取。历史准备工具已经保存在 legacy，可供明确指定新数据版本时使用。当前固定数据禁止重新运行划分脚本。

缺少类别语义时，指定 `--checkpoint /path/to/ViT-B-16.pt --device cuda:1`，仅编码类别名，不读取测试样本拟合。此语义不能替代 TZSHML 的 GloVe 属性。大数据导出保留至少 2 GiB 余量；已有不完整目录须先人工检查，不自动覆盖或删除。

## 文件组织

- `catalog.py`：模型需求声明，新增方法优先添加需求组合。
- `cli.py`：任务去重、固定索引验证、输出复用和报告。
- `export_globals.py`：从已有 MSIH 缓存导出全局数组，支持数据根路径，默认不额外写 MAT。
- `extract_class_semantics.py`：类名编码，修复迁移后的模块路径，默认物理 GPU 1。
- `legacy/`：dataset_extra 工作区源码快照，保留历史协议、工具及验证记录；不由新入口调用旧评价或重新划分。
- `SOURCE.json`：源仓库提交及快照文件哈希。历史说明中的 GPU 0、旧评价方式不作为当前执行依据。

采用指南 1.1.2。固定三折逐文件签名使用已核验的服务器版本；异地文件只是 NPZ 封装不同也会明确停止，应先核对内部数组，不能以重新抽样解决。主指标及四口径评分继续使用各项目已接入的新版评分入口。本模块不生成实验分数。

运行测试：`python -B -m unittest tools.data_access.test_core -v`。

## 旧目录退役（2026-11-10）

服务器 `/home/gmn/codes/dataset_extra` 已在完成迁移验证后删除。基础整理和划分工具保留在 `legacy/`，其合成数据测试可独立运行；`MSIH/feature_prep` 是原外链目标，继续保留。`legacy/zscmr_common/validation` 及安装脚本仅作历史留档，仍保留当时路径，不作为当前执行入口。

原评价程序迁移至 `evaluation/legacy/evaluate_codes_legacy.py`，仅用于保持历史接口；JFSE 两种编排的快照路径已修复，当前四口径正式评价沿用各项目新版入口。旧源码和独立 Git 历史已在本地研究工作目录归档，来源与功能映射见 `validation/retirement_completed_20261110.json`。这次迁移不重训、不重抽正式索引、不修改历史成绩。
