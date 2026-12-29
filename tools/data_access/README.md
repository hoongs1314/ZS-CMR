# 公共数据工具

默认使用 [v1 固定三折](../../docs/configuration/protocol_v1.md)。v2 仅供规划，既有材料独立保留，不用于当前实验。

来源、目录和完整命令统一见[数据说明](../../docs/configuration/datasets.md)。

- prepare_datasets.py：整理原始样本、标签和文本。
- gzsl_v1.py 核验三折及检查名单，不重抽。make_fixed_splits.py 保留为 v2 专用工具。
- fixed_splits.py：标签、类别映射和索引内容身份。
- cli.py：按需导出方法输入。
- legacy/：旧工具接口；公共初始化使用上述入口。

python -m tools.runtime.prepare 默认显示计划，--execute 执行准备。

## 默认数据协议 v1

通过 `tools.data_access.fixed_splits.fixed_split` 读取 `tools/data_access/gzsl_splits_v1` 和 `config/checks`。NUS-WIDE 21 类、COCO2017 80 类、MIRFlickr 24 类，各 3 折。每折固定 5000 条纯已见训练样本，查询含 2000 条纯已见和 2000 条含未见标签的样本。候选库为全部有效样本去掉查询，保留训练样本。可用 ZS_CMR_V1_INDEX 指向相同签名的副本。

```python
from tools.runtime.config import folds_for, split_dir
from tools.data_access.fixed_splits import fixed_split

for fold in folds_for("coco2017"):
    labels, split = fixed_split(split_dir("coco2017"), "coco2017", fold)
    training = labels[split["train"]][:, split["seen_columns"]]
    inner_training = labels[split["inner_train"]][:, split["inner_seen_columns"]]
    query, gallery, columns = split["query"], split["gallery"], split["unseen_columns"]
```

只复用已核验的逐图冻结张量。全局特征和类别语义分别使用 `processed/{dataset}_clip_global` 和 `processed/{dataset}_class_semantics`。内层使用同折固定检查名单。后置处理仅在当前阶段允许的训练行拟合。
