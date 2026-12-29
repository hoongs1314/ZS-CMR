# v2 数据划分规划（暂停实施）

> 当前实验执行 [v1 固定三折](protocol_v1.md)。下文仅记录已有方案和核对数据，不执行生成、训练、选参或重评。已有材料保留，工作簿为 `文献阅读记录-next.xlsx`。

## 固定数据与样本划分

### 2.1 任务空间和样本数

| 数据集键 | 任务类别 | 折数 | 每折未见类 | 训练行数 A 至 D | 固定查询 / 候选 |
|---|---:|---:|---|---|---:|
| nuswide | 21 | 4 | 5 / 5 / 5 / 6 | 66,113 / 63,673 / 69,316 / 58,421 | 19,044 / 57,126 |
| coco2017 | 80 | 4 | 20 / 20 / 20 / 20 | 29,506 / 38,754 / 50,261 / 46,284 | 12,222 / 36,664 |
| mirflickr | 18 | 3 | 6 / 6 / 6 | 7,315 / 5,296 / 6,007 | 2,163 / 6,480 |

- 每行是一张图片及其全部任务文本，用全局 row_index 对齐。NUS 使用 tags_1k，COCO 使用所有 caption，MIR 使用 tags。COCO 训练按方法选对应描述，最终聚合全部描述，每张图按一条样本计分。
- MIRFlickr-18 移除 animals、people、plant_life、water、transport、sky，排除 889 条无剩余标签的样本。只改监督空间，原始图文保持不变。模型不能再使用移除的父类监督。类别语义向量按列名同步投影。MIR 原 24 类分数仅作选题依据。
- 训练候选池 D、测试查询 Q、测试候选库 G 两两独立。每折 train 取 D 中全部纯已见行。含任何未见标签的行整体排除，混合样本不删标签再训练。NUS 5 对同源图片按原图 ID 同集合，外层 1 次、内层 6 次同标签交换。跨不同 ID 的视觉近重尚未全量鉴定。
- 允许复用匹配的原始数据、冻结预训练权重和逐样本冻结特征。任务训练权重、选轮、拟合统计、D³ 选头结果、负例池、原型、PCA、ITQ 和 PQ 码本按当前折重新生成。禁止使用本折保留样本调参或更新统计。零样本范围限定在下游任务标注空间。

### 2.2 固定类别和原始样本

类别及内层模拟划分见 [spec.json](../../tools/data_access/gzsl_v2/spec.json)。从 1 开始编号，A/B/C/D 对应 1/2/3/4。每类恰好作为未见类一次。训练、查询、候选均使用全局行号。缓存的紧凑行号只在通过 row_indices 映射后使用。

### 2.3 多标签

处理父标签后再按所有任务标签判定。仅已见、仅未见、两者兼有分别归入纯已见、纯未见、混合。混合查询在已见与未见两个角度分别计分。先排序后取相关性列，任何标签都不能用于测试时选库。

### 3.1 固定内层划分

每折的 inner_dev、inner_query_all 和 inner_gallery 恰好分割本折 train。检查时的任何拟合只能使用 inner_train。内层检查完成后保存选择记录，重新初始化后恢复整折 train。

### 3.2 暂留类别

自研与改造方法只在本折正式 train 中做有限内层选择。外层 A/B/C/D 对应模拟 B/A/D/C。MIR 的 3 组模拟未见类分别为 baby/female/lake/river、dog/flower/lake/river、bird/dog/flower/food。使用 inner_train、inner_seen_columns、inner_query、inner_gallery、heldout_columns。不再调用 v1 的 1,000 条检查集。

### 3.3 检查查询和相关性

主选择使用 inner_query 对 inner_gallery，按 heldout_columns 判相关。同分时用 inner_query_with_seen 在同库按 inner_seen_columns 计分。inner_query_all 包含这两组查询，混合行只需编码一次。inner_excluded 不得重新加入内层训练。

### 4.2 完整研究结果中的补充分析

| 角度 | 查询 | 候选 | 相关性 |
|---|---|---|---|
| 纯已见 | query_seen_only | gallery | 共享已见标签 |
| 传统纯未见 | query_unseen_only | gallery_unseen_only | 共享未见标签 |
| 扩展未见 | extended_query，即 query_with_unseen 与 excluded 之并 | gallery | 共享未见标签 |
| 未见类 Macro-mAP | 按单个未见类筛选查询 | gallery | 只按该类命中，先类内平均再按有查询的类等权平均 |

排除池另行编码，仅供扩展评价。新协议已将训练和检查样本全部隔离，不再计算去训练库补评。

## 原方案数据规模

[逐折类别及统计](../../tools/data_access/gzsl_splits_v2/verification.json) 与各数据集的 report.json 给出发布时数量。全局训练候选池、查询、候选库依次为 NUS-WIDE 114251 / 19044 / 57126、COCO2017 73332 / 12222 / 36664、MIRFlickr 12951 / 2163 / 6480。

原方案的外层与内层划分种子分别为 2024 和 2025，原有 [索引清单](../../tools/data_access/gzsl_splits_v2/manifest.json) 和 [签名](../../tools/data_access/gzsl_v2/release.json) 仅供追溯。
