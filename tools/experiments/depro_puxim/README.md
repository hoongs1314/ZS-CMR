# DePro / PuXIM 共享接口

共用固定索引图文读取、训练、连续编码与评价。当前阶段1主入口 run.py 和 run_retry.py 只输出连续检索结果，不自动调用 RH 或 ITQ。方法清单、批量重评及四口径说明见 [连续实验入口](../continuous/README.md)；网络适配见各方法目录 ADAPTATION.md。

`run.py` 用于单折训练及评价，`run_retry.py` 增加训练状态保存和恢复；训练完成、连续编码完成后即记录检查点签名，评价失败可直接重评特征。历史训练恢复文件绑定原代码签名，不能将旧哈希批次的恢复状态直接加载到已更新的训练入口。

已存在连续特征时，从仓库根目录运行：

```bash
python -m tools.experiments.depro_puxim.resume_evaluation   --output /path/to/training_run   --evaluation-output /path/to/new_continuous_evaluation --device cuda:1
```

该命令不训练、不修改旧运行目录。当前共同评价器为 evaluation/metrics/continuous.py，输出 mAP@ALL、P@50、mAP@50 及逐查询数组。

旧 ITQ 拟合器和混合连续／二值评价入口已移除。阶段1统一调用 evaluation.evaluate_features，结果写入新的 continuous_v113/ 目录。supplement.py 同时服务 TZSHML，保留其通用补充评价与二值检索计时功能。

日期标记的执行报告和历史运行产物保留；阶段2候选见 [后置哈希接入方案](../../../docs/posthoc_hashing_proposal.md)。

CPU 核心检查：`python -B -m unittest tools.experiments.depro_puxim.test_core -v`。
