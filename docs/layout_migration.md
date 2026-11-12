# 目录迁移与服务器切换

本次只在本地重组并推送，服务器保持现有路径，待全部实验结束后另行执行切换。

## 路径对照

| 原目录 | 新目录 |
|---|---|
| `MSIH/` | `methods/papers/MSIH/` |
| `Code_JFSE/` | `methods/papers/Code_JFSE/` |
| `MDVAE/` | `methods/papers/MDVAE/` |
| `TZSHML/` | `methods/papers/TZSHML/` |
| `ZSDH_ACC/` | `methods/papers/ZSDH_ACC/` |
| `DePro/` | `methods/papers/DePro/` |
| `PuXIM/` | `methods/papers/PuXIM/` |
| `CSD/` | `methods/papers/CSD/` |
| `normal-hashing/` | `methods/papers/normal-hashing/` |
| `simple-baselines-v112/` | `methods/baselines/clip/` |
| `recent_a_common/` | `tools/experiments/depro_puxim/` |
| `data_access/` | `tools/data_access/` |
| `AG-MIH-reproduce/` | `archive/AG-MIH-reproduce/` |
| `metric_comparison_20261108/` | `archive/metric_comparison_20261108/` |

历史评价从 `evaluation/evaluate_codes_legacy.py` 移至 `evaluation/legacy/evaluate_codes_legacy.py`。根目录实验指南保留原位置。

## 服务器切换顺序

1. 确认所有实验进程结束、日志正常收尾、结果完整；核对服务器 Git 状态，先保留后续新增源码。
2. 获取远程提交并检查差异，采用可快进更新或审阅后的合并；不使用强制重置覆盖工作区。
3. Git 只移动跟踪的源码。旧目录中被忽略的权重、结果、本机配置、计划和嵌套作者 `.git` 可能仍在原处。逐项列出后处理，不使用递归清空命令。
4. 新入口需要旧权重时，显式传入原位置；确认所有任务结束后，可按上表迁移运行资产。检查目标是否已有同名内容，冲突时按签名核对，不覆盖。旧产物内的绝对路径、执行配置和源码签名保留原文；后续重评显式指定实际路径。
5. 重新运行数据计划、公共指标、JFSE快照和受影响模型的入口检查；确认忽略规则生效，再启动下一批实验。

本次不将历史结果或权重复制入 Git，也不自动重训。简单基线历史试运行的源码签名继续要求匹配；目录字符串变化造成签名改变时，不删除核验，应在明确复核后使用原快照或记录新的评价批次。

## 本地验证

```bash
python -B -m tools.data_access plan --models MDVAE TZSHML --datasets mirflickr
python -B -m unittest tools.data_access.test_core tools.data_access.test_migration tools.experiments.depro_puxim.test_core -v
python -B -m unittest discover -s evaluation/tests -v
```

各方法仍使用独立环境。合成数据检查验证路径与评分一致性，不替代 Linux/CUDA 训练验证。
