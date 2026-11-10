# 历史评价入口

`evaluate_codes_legacy.py` 是原 `dataset_extra/zscmr_common/evaluate_codes.py` 的迁移版，仅修复模块路径，保留原 NPZ/MAT 接口及历史 MAP@50、按样本编号处理并列的行为，供原 JFSE 编排和历史 ZSDH 调用继续使用。

当前指南 1.1.2 的正式四口径、tie-aware mAP@ALL 仍由各项目新版评价入口执行。迁移不改变历史分数或重新解释旧结果。

迁移验证：`python -B -m unittest data_access.test_migration -v`。包含 NPZ/MAT 新旧程序结果一致性，以及 JFSE 两种源码快照中评价程序的可调用性；后者需要服务器上的完整 JFSE 编排源码。
