# 零样本图文检索 v2 数据使用说明

> 本页为 v2 历史技术资料，仅供规划，不执行下列命令。当前实验使用 [v1 固定三折](../../../docs/configuration/protocol_v1.md)。

## 快速使用

在这两个目录的共同父目录执行，依赖 Python 3.10+ 和 NumPy。正式索引可直接使用，读取时不需要旧版索引。

```bash
python -B -m gzsl_v2
```

该命令核对冻结签名、类别轮换、同源图片、内外层训练排除、查询和候选的互斥与支持度。需要核对原始图文时加 `--processed /path/to/processed`，目录下放 `{dataset}_base` 或 `{dataset}_base_v1`。如需另查 `{dataset}_clip_global` 的映射、形状和全量数值，再加 `--features`。可用 `--report 新文件.json` 保存新报告，已有文件不会覆盖。

```python
from gzsl_v2 import load_fold, evaluation_view, load_pairs, open_features

# 折号从 1 开始 A/B/C/D 对应 1/2/3/4
dataset = "mirflickr"
labels, split = load_fold(dataset, 1)
train = split["train"]
seen = split["seen_columns"]
train_labels = labels[train][:, seen]
query, gallery, cols = evaluation_view(split, "unseen_semantics")
print(train.shape, train_labels.shape, query.shape, gallery.shape, cols.shape)

# 小批量计算共享未见标签的真值 避免构建整库稠密相关性矩阵
relevant = (labels[query[:8]][:, cols] @ labels[gallery][:, cols].T) > 0
```

训练阶段只向模型传入当前允许的样本、对应监督和允许学习的列。正式训练用 `train` 和 `seen_columns`，内层用 `inner_train` 和 `inner_seen_columns`。以下示例在已有基表或特征的环境执行。

```python
from pathlib import Path
processed = Path.home() / "datasets" / "processed"
pairs = load_pairs(dataset, processed / f"{dataset}_base", train)
print(pairs[0]["row_index"], pairs[0]["image_path"], pairs[0]["texts"])

cache = open_features(dataset, processed / f"{dataset}_clip_global")
image, text = cache.take(train[:64])
```

- `load_pairs` 读的是全局行号对应的相对图片路径、文本列表、图片和文本 ID。按集合一次读取，避免在每个 batch 重扫 JSONL。COCO 保留所有描述，NUS 取 tags_1k，MIR 取 tags。
- `open_features` 只读映射冻结 CLIP 全局缓存，通过 row_indices.npy 重排。支持原 MIR 24 类缓存，训练及评价始终用新 18 列标签。逐头缓存、特定模型训练器和评分算法不在该模块内。
- `evaluation_view` 返回查询行号、候选行号和相关性标签列。主结果用同一份全库排序，计分时按全局 ID 对齐。标签只用于判断相关性。接口不执行模型推理或产生指标成绩。

| 名称 | 查询 | 候选 | 计分标签 |
|---|---|---|---|
| seen_semantics | 纯已见及混合 | G | 已见 |
| unseen_semantics | 纯未见及混合 | G | 未见 |
| pure_unseen | 纯未见 | G | 未见 |
| mixed_unseen_semantics | 混合 | G | 未见 |
| pure_seen | 纯已见 | G | 已见 |
| traditional | 纯未见 | 纯未见候选 | 未见 |
| extended | 含未见查询和 R | G | 未见 |
| inner | 含模拟未见的验证查询 | 内层库 | 模拟未见 |
| inner_seen | 含内层已见的验证查询 | 内层库 | 内层已见 |

## 文件及复建

| 数据集键 | 有效样本 | 标签矩阵形状 | 折数 | 训练候选 D / 查询 Q / 候选 G |
|---|---:|---|---:|---|
| nuswide | 190,421 | 269648 × 21 | 4 | 114251 / 19044 / 57126 |
| coco2017 | 122,218 | 123287 × 80 | 4 | 73332 / 12222 / 36664 |
| mirflickr | 21,594 | 25000 × 18 | 3 | 12951 / 2163 / 6480 |

- `spec.json` 固定来源签名、类别与模拟未见名单、种子、同源组和方案核对值。`release.json` 保存随代码发布的清单签名。每个数据集的 `classes.json` 记录 column、v1_column 和原始 source_column。完整类别名单及逐折数量见执行方案。
- `labels_task.npy` 保留基表全局行号。**只按 eligible 选有效行**，不能把矩阵行数当样本数。MIRFlickr 移除 animals、people、plant_life、water、transport、sky，排除 889 条无剩余标签的样本，其 ID 见 excluded_rows.json。
- `fold_N.npz` 里所有样本编号均为零基全局行号，所有 columns 为零基任务列号。dev = train + excluded，excluded 为本折含未见的训练候选 R。query、gallery 的 seen_only、unseen_only、mixed 为三种互斥语义组。inner_query_all 保存完整内层查询池，inner_query 只留含模拟未见的查询，heldout_columns 为模拟未见列。
- 外层种子 2024，内层 2025。按本层最低频标签分层，频率相同取靠前列，随机排列后分层取 10% 查询、30% 候选（分别四舍五入），剩余进训练候选。每折训练只用纯已见。内层在外层训练内独立重做，选参结束恢复完整正式训练集。
- NUS-WIDE 同一 Flickr 原图 ID 的 5 对样本保留在同一集合。分层后优先聚合到候选库，用标签向量完全相同的非同源组单例等量交换。外层交换 34729 和 34719，内层共 6 次交换。记录在 nuswide/report.json。按原图 ID 检查同源性，未做全库跨不同原图 ID 的感知近重判定。
- NUS 本地图文来源中的 texts.jsonl 在完整 539296 行后多出重复尾段。已验证前缀与服务器完整文本 SHA-256 一致。读取器只接受已核对的两种签名，不改原件。
- `verification.json` 为本地基表验证记录。发布清单锁定标签、折数组、元数据，不锁定本地验证记录。正式索引不依赖旧实验的训练、查询、候选分配。

复建时指定冻结 v1 来源目录和一个全新的同级输出路径。只使用 v1 的类别定义、标签矩阵、有效样本范围。完成签名核验后才发布。

```bash
python -B -m gzsl_v2.build --source gzsl_splits --output gzsl_splits_v2_rebuilt
python -B -m gzsl_v2 --root gzsl_splits_v2_rebuilt
```
