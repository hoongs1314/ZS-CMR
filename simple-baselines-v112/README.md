# 简单比较方法（指南 1.1.2）

冻结 CLIP 余弦检索、共享随机超平面，以及仅在训练样本上拟合的共享 PCA/ITQ。沿用固定三折和四口径评价。

run_pilot.py 是既有小规模入口，run_full.py 是完整批次入口；参数和执行开关以 --help 为准。expected_splits.json 是固定数据签名，继续跟踪。输出和日志留在磁盘但不提交。

测试：`python -B -m unittest discover -s simple-baselines-v112 -p test_metrics.py -v`。
