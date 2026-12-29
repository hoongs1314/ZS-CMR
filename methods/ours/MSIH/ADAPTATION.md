# 归档来源与适配说明

## 原始版本

[来源清单](sources.json) 中的 `path` 相对于原有实验统计目录。每个 `manifest_sha256` 对应该 `code/` 同级的 `snapshot.sha256` 文件。整理时按清单逐一核对原目录内的 Python 文件。归档路径仅供追溯，运行时不访问这些目录。方法版本和实际成绩按清单中的正式批次在 MySQL 查询。

| 方法 | 16 位来源 | 32、64、128 位来源 |
|---|---|---|
| Base26 | `msih_z16_20261224` 中的 MSIH | 32 位取 `msih_zsl_20261222`，64、128 位取 `msih_full_20261225` 中的 MSIH |
| Role16 | `msih_role16_20261224` | `slim28-role16-formal` |
| Budget16 | `msih_budget16_20261224` | `complete26-budget16` |
| Pair16 | `msih_pair16_20261224` | `slim28-pair16-formal` |
| Keep16 | `msih_keep16_20261224` | `complete26-keep16` |
| Capacity16 | `msih_capacity16_20261225` | `complete26-capacity16` |

## 共用结构

1. `experiment.py`、`fold.py` 中的单折执行部分集中到 [training.py](training.py)。使用文献版的 `model_config`、`Trainer` 和掩码更新流程。原版对照复用 `train_epoch`、`encode`。自研方法沿用原有 CSJoint，`csd.py` 的训练增量保存在 [losses.py](losses.py)，散度函数复用仓库的 CSD 实现。
2. 各版 `meta.py` 的回归和参考分布汇入 [coverage.py](coverage.py)。`utility.py` 中的单塔预测和读出汇入 [model.py](model.py)。Role16 不拟合匹配项。Pair16 保留置乱等诊断，Keep16 和 Capacity16 保留分层估计。`keep.py` 独立计算训练语义下的码位顺序。
3. Capacity16 的 `capacity.py`、`cross.py`、`utility.py` 分别对应 `capacity/degree.py`、`capacity/isolated.py`、`capacity/head.py`。`joint.py` 和 `spectral.py` 维护单骨干投影。采用它时替换默认读出头。
4. `choose.py`、`selection.py` 的选轮与选档放在 [selection.py](selection.py)。原来的进程环境码长和服务器路径改为显式参数，删除批量调度、设备锁定和旧批次依赖。冻结输入有流式和只读缓存两种路径。
5. 运行时核对源码、输入和折身份。正式阶段从本次内层目录读取记录并重算选择。依赖原版对照的方案改读同条件的 Base26 内层结果，不携带旧 `paired.json`。正式评分使用公共 `evaluate_hash`，调用期间临时登记有符号码方法名，结束后恢复原设置。`emit_fold.py` 取自比对系统的独立通知脚本。

## 选择与评价口径

仅用固定 v1 三折，种子 2026。内层从当折 5000 条训练行中排除含暂留类的行，监督使用内层已见列。检查查询为独立的 1000 条，候选为原 5000 条训练行。正式阶段只用当折 5000 条纯已见训练行及已见列重新拟合。正式查询含 2000 条纯已见和 2000 条含未见标签的样本，候选为全部有效样本去掉查询，保留训练行。各端只读本模态输入及查询或候选角色，按等权汉明距离排序，并列按期望处理。

- 沿用历史检查轮，NUS-WIDE 和 MIRFlickr 为 1、3、5、7、10，COCO2017 为 10、30、50、70、100。先按每档双向暂留 mAP@ALL 选轮，同分优先双向已见、较早轮，再按较小档号处理同分。
- Role16 沿用已确定的 A 档。16 位保留 0 至 5 档用于核对，长码仅保留 2 档。Budget16 的 0、1 档是诊断，2 至 6 档的匹配权重依次为 0、0.25、0.5、0.75、1。权重超过 0.5 才启用第四位。这些变化相互关联。
- Budget16 在内层已见比同折同宽 Base26 至少高 1 个百分点的候选中选择。Pair16 与 Keep16 的下限取 1 个百分点和首档已见增益一半中的较大值。若无合格项则回到首档，依次为 2、2、15。回退不保证已见增益达标。
- Pair16 在 16 位保留 0 至 16 档诊断，长码保留 2、6、12、13、16。Keep16 检查 20 档，只从末五档中选择。Capacity16 按内层训练有效秩是否大于码长减二，在 7 至 9 档或 0 至 6 档中选择。
- 上述规则记录原方法。原有各批次已接触正式结果，历史排名仅用于追溯。后续修改需在运行前另行固定范围和验证条件。不得用正式成绩改动选档或替换某折。

## 后续模块的适用条件

下表按来源列出独立数学模块。它们没有注册为命令行方法，也没有接入 Budget16 的训练、特征或损失。原批次可能同时改变多项条件，单项贡献需查相应对照。

| 来源 | 当前文件 | 使用条件 |
|---|---|---|
| CrossPair16、Concentration16 | [joint.py](extensions/joint.py) | 两套冻结特征的交叉投影、校准及量化 |
| WordBudget16、FlagBudget16、PairedCue16 | [natural.py](extensions/natural.py)、[paired.py](extensions/paired.py)、[spatial.py](extensions/spatial.py) 的 `tail_flags` | 训练原文词表、两套词向量、全局方向、两次不放回读出和尾位分配 |
| SpatialCue16、SpatialEvidence16 | [conditional.py](extensions/conditional.py)、[draws.py](extensions/draws.py)、[spatial.py](extensions/spatial.py) | 另需对齐的局部图像特征与本塔文本输入 |
| DualPool16 | [support.py](extensions/support.py)、[support_meta.py](extensions/support_meta.py)、[support_cross.py](extensions/support_cross.py) | 组外双池覆盖读出，仅将稳定版 16 位列为来源 |
| ReliableVote16 | [answers.py](extensions/responses/answers.py) | 16 位有外部响应的受约束内容投影，保留正式采用的第 11 档路径，未纳入第 12 档投票候选 |
| GroupVariance16 | [responses](extensions/responses/) 中的 `variance.py`、`words.py`、`trust.py`、`perm.py`、`stable.py` | 16 位双池上的分组方差、置换、尾位读出与固定子批预测 |

涉及双骨干的旧方法使用 ViT-B/16 和 ViT-L/14。最后两项历史版本还依赖外部 Qwen 响应。`ResponseBank` 仅接收调用方按行提供的响应矩阵与签名。这里未复制权重、离线响应、特征生产和服务器任务，未提供这些历史方法的独立复跑入口。任何输入条件变更都需单独标记。

## 核对边界

本次核对覆盖归档文件校验值、Python 语法与包内导入、入口生成的计划和使用虚构分数检查的选档边界。没有读取训练样本或启动模型。重构后的逐折数值一致性、设备环境及采集回读均待后续获准后验证。
