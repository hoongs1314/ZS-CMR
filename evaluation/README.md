# 评价指标与协议

为方法比较提供可复用的评分接口。数据划分、查询范围、相关性和汇总方式以[固定实验指导方案](../零样本跨模态检索固定实验指导方案.md)当前版本为准；本文说明代码位置和调用约定。

本文文件路径相对 `evaluation/`；Python 导入和测试命令从仓库根目录使用。

## 选择评分入口

| 输入或用途 | 文件与接口 | 说明 |
|---|---|---|
| 二值哈希码 | `metrics/hashing.py` → `evaluate_direction_v11` | 标准 ±1 码按内积排序，与汉明距离排序等价；使用并列期望评分。 |
| 连续表示 | `metrics/continuous.py` → `evaluate_cosine` | 按输入向量内积评分；用于余弦检索时，调用方须先完成逐向量 L2 归一化。 |
| 已分组的并列候选统计 | `metrics/hashing.py` → `tie_aware_from_counts` | 计算相同分数候选各种排列下的期望成绩。 |
| 四项主结果的含义 | [protocols/README.md](protocols/README.md) | 解释查询分组和相关性，完整规则仍见实验指南。 |
| 历史 NPZ / MAT 输出 | `legacy/evaluate_codes_legacy.py` | 保留旧 MAP@50 与按样本编号处理并列的接口，仅用于对应历史流程。 |

哈希接口还兼容旧方法的整数区域码和，保持其原始内积排序；此类输入应单独注明表示含义，不将其直接称为普通二值码。连续评分只对完全相等的分数作并列处理，不增加近似相等容差。

## 输入与输出

调用方负责核对图文行号、标签列、查询和候选库的对应关系；评分函数不会替调用方重新划分数据。

```python
from evaluation.metrics.hashing import evaluate_direction_v11
from evaluation.metrics.continuous import evaluate_cosine
```

两个正式评分接口返回 `(metrics, arrays)`：

- `metrics` 保存各查询组的查询数、候选数、零相关查询数和平均指标。
- `arrays` 按 `any`、`seen`、`unseen` 保存逐查询结果；每行依次为 AP@ALL、P@50、AP@50、相关候选总数。
- 主指标为 `map_all`，辅助指标为 `p50`；`map50` 和 `harmonic` 保留作补充记录。
- 查询组为空时平均指标为 `None`；单个查询没有相关候选时记零。

四项主结果按以下顺序报告：`seen_semantics`、`unseen_semantics`、`pure_unseen`、`mixed_unseen_semantics`。`mixed_any_label` 属于任意标签相关的历史/补充口径，与混合查询的未见语义结果分别记录。

## 与方法内评价代码的关系

DePro / PuXIM 共享编排已使用本目录的哈希评分。其他方法仍保留自己的评分文件，以支持原生调用和历史源码快照；JFSE 也有专用实现。不能假定所有方法都已经调用同一个公共模块。

新增自研方法优先接入这里的公共接口。替换已有方法的评分实现前，需要用相同输出验证数值一致性，并记录评分版本；目录移动本身不改变实验口径。

## 验证

公共接口与原实现的一致性、连续并列候选的排列不变性：

```bash
python -B -m unittest discover -s evaluation/tests -v
```

历史 NPZ/MAT 接口一致性及 JFSE 源码快照可调用性：

```bash
python -B -m unittest tools.data_access.test_migration -v
```

这些检查不启动正式训练。指标公式或分组规则变化时，还需按实验指南完成对应的评分检查。
