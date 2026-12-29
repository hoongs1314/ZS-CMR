# 连续表示评价

> run_existing.py 仅支持 v2，保留作规划参考。v1 单次评价使用[公共评价入口](../../../evaluation/README.md)。
本目录的 run_existing.py 用于已有方法产物的连续表示重评，保留固定样本编号。新训练使用各方法的独立
run_experiment.py，方法改造由使用者负责。

输入字段、单次评价命令见 [公共评价说明](../../../evaluation/README.md)
，科学口径见 [固定实验指南](../../../零样本跨模态检索固定实验指导方案.md)
。后置哈希是独立阶段，见 [后置哈希模块](../posthoc/README.md)。

归档产物的查找根目录可设为 --source-root "$ZS_CMR_ROOT/archive/server_legacy"
。归档配置中的来源路径须由使用者显式适配当前资源位置；历史配置本身保留原值。输出写入新的运行目录。

本目录不提供独立 CLIP baseline 入口。GPU 选择遵循公共配置，使用当前进程可见设备。
