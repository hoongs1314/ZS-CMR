# 评价指标与协议

为方法比较提供可复用的评分接口。数据划分、查询范围、相关性和汇总方式以[固定实验指导方案](../零样本跨模态检索固定实验指导方案.md)
当前版本为准；本文说明代码位置和调用约定。

本文文件路径相对 `evaluation/`；Python 导入和测试命令从仓库根目录使用。

## 选择评分入口

| 输入或用途           | 文件与接口                                           | 说明                                   |
|-----------------|-------------------------------------------------|--------------------------------------|
| 二值哈希码           | `metrics/hashing.py` → `evaluate_direction_v11` | 标准 ±1 码按内积排序，与汉明距离排序等价；使用并列期望评分。     |
| 连续表示            | `metrics/continuous.py` → `evaluate_cosine`     | 按输入向量内积评分；用于余弦检索时，调用方须先完成逐向量 L2 归一化。 |
| 已分组的并列候选统计      | `metrics/hashing.py` → `tie_aware_from_counts`  | 计算相同分数候选各种排列下的期望成绩。                  |
| 四项主结果的含义        | [protocols/README.md](protocols/README.md)      | 解释查询分组和相关性，完整规则仍见实验指南。               |
| 历史 NPZ / MAT 输出 | `legacy/evaluate_codes_legacy.py`               | 保留旧 MAP@50 与按样本编号处理并列的接口，仅用于对应历史流程。  |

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

四项主结果按以下顺序报告：`seen_semantics`、`unseen_semantics`、`pure_unseen`、`mixed_unseen_semantics`。`mixed_any_label`
属于任意标签相关的历史/补充口径，与混合查询的未见语义结果分别记录。

## 与方法内评价代码的关系

JFSE、MDVAE、DePro / PuXIM 的当前阶段1入口调用本目录的连续评分。MSIH、TZSHML、ZSDH_ACC 的单实验适配入口调用 `tools.runtime.evaluate_hash` 生成正式汉明评分。MSIH 训练目录内的旧 `metrics.json` 只作历史诊断，正式结果读取单实验输出的 `evaluation/results.json`。

新增自研方法优先接入这里的公共接口。替换已有方法的评分实现前，需要用相同输出验证数值一致性，并记录评分版本；目录移动本身不改变实验口径。

## 连续文献阶段1

`evaluate_features.py`
负责读取原始浮点特征、核对固定样本编号、逐向量L2归一化并调用连续评分；不运行投影或量化。批量核验与重评入口见 [连续实验说明](../tools/experiments/continuous/README.md)
。每次评价使用新目录，记录指南和评分程序签名；旧结果不覆盖。


## 指南 4.2 补充评价

连续表示的 `evaluate_run` 默认同时生成补充评价；原生哈希统一入口与后置 ITQ 在 32 bit 下执行同样流程，其他码长明确标记 `not_required_at_this_code_length`。`supplement.py` 复用冻结表示与公共评分器，分别计算纯未见候选库、排除训练及检查样本的候选库、逐个未见类别，不重新训练或拟合。

运行前必须已通过 `python -m tools.runtime.prepare checks --execute` 恢复公共检查名单；默认从 `ZS_CMR_CHECKS_ROOT/{dataset}/fold_N.npz` 读取，并核对冻结内容签名及样本隔离。共同名单存在不表示基线使用检查标签选参。

结果保存为 `supplement/results.json`，并保存各方向、各场景的逐查询指标及实际候选行号。无查询类别记为 `no_queries` 和缺失指标。主评价完成后先记录 `main_complete=true`；要求的补充评价完成且输入签名保持一致后才写 `complete=true`。缺少名单会在单实验资源检查阶段阻止启动，独立评价也会明确报错。

最小回归验证：`python -m unittest evaluation.test_protocol_evaluation`。测试覆盖 MSIH 有符号码接入、变更候选库后相关数重算、混合查询语义、空类别及完整状态写入。
