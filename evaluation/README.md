# 评价指标与协议

集中维护可复用的评分实现与协议说明。正式实验遵守根目录固定指南 v1.1.2，主要指标为双向四口径 tie-aware mAP@ALL，辅助指标为 P@50。

## 内容与接口

- `metrics/hashing.py`：已验证的汉明距离并列期望评分，入口 `evaluate_direction_v11`、`tie_aware_from_counts`；同时保留其原有历史接口。
- `metrics/continuous.py`：连续余弦评分，入口 `evaluate_cosine`；仅将完全相同的分数视为并列。
- `protocols/`：四类查询与相关性规则说明；权威版本仍为根目录实验指南。
- `tests/`：公共接口及与原方法指标的一致性检查。
- `legacy/evaluate_codes_legacy.py`：原 NPZ/MAT 评价接口，保留历史 MAP@50 和样本编号并列顺序，供旧编排使用。

从仓库根目录可导入 `evaluation.metrics.hashing`、`evaluation.metrics.continuous`。DePro/PuXIM 公共编排使用这里的哈希指标；各论文已有指标文件保留以维持历史源码快照与原生调用，不在此次目录迁移中强行改写全部实现。JFSE 的专用实现也保留。

## 结果契约

输入需保持图文行号、标签列、查询及候选库一致。输出保留方向、查询数、相关性口径、零相关查询数、mAP@ALL、P@50、mAP@50 和逐查询记录。空组记缺失，无相关候选记零；最终查询不参与选参。

四项主结果为 `seen_semantics`、`unseen_semantics`、`pure_unseen`、`mixed_unseen_semantics`。历史任意标签匹配的 mixed 结果单独保存。评价定义不得仅为目录整理而修改。

运行公共检查：`python -B -m unittest discover -s evaluation/tests -v`。历史接口与 JFSE 快照检查：`python -B -m unittest tools.data_access.test_migration -v`。
