# 2026-11-06：对比方法准备环境核验

当前 MSIH 是 `ZS-CMR` 总仓库提交 `6abba3391c4792ec363dc42786406fe0dda2ba0a` 下的既有 GZSL
适配。作者仓库 <https://github.com/WangBowen7/MSIH> 本轮查询的 master 为 `fe1864edcb05fa1df72f13825a682e6131cc3147`
；此上游版本保留在本地来源归档，未用其覆盖服务器既有适配和实验结果。

本次沿用 `main_gzsl.py`、`gzsl_data.py` 和 `gzsl_metrics.py`；没有改写 MSIH 模型、损失或 D³。COCO/NUS-WIDE 共六个数据接入检查通过。全部
312639 条既有特征由公共导出器完成样本 ID、行号、标签、形状、类型、有限值检查，完整报告见
`/home/gmn/datasets/processed/{dataset}_zscmr_clip_global_v1/report.json`。

## 当前可用环境

使用 `zscmr_torch221`：Python 3.10、PyTorch 2.2.1+cu118、NumPy 1.26.4、SciPy 1.12.0。它复制自 `torch221`，用于隔离本次准备工作。共享
`torch221` 在初查时的 NumPy 2.2.6 与 SciPy 1.12.0 冲突，未修改共享环境。

```bash
conda activate zscmr_torch221
cd /home/gmn/codes/ZS-CMR/MSIH
python -m pip check
python -B main_gzsl.py --mode check --fold 1 \
  --features /home/gmn/datasets/features/nuswide_msih_v1 \
  --splits /home/gmn/datasets/processed/nuswide_gzsl_v2
```

## GPU 与实际验证

本任务用户补充允许物理 GPU 0。本轮在 `cuda:0` 对 COCO、NUS-WIDE 各执行一个两样本训练批次，使用原生
mixup、损失、反向传播和优化器更新，并核对两个模态的 `(2,16)` 编码形状及有限值。

自检复用了已核对同数据集、同 fold=1 检查点的 D³ 掩码；没有重新执行全量头选择，不把该自检作为新训练结果。完整训练入口仍支持
`--device cuda:0` 或 `cuda:1`，不设置显卡可见性重映射。本次没有运行 `run_experiments.py` 或启动完整训练。

日志：`/home/gmn/logs/ZSCMR/setup_20261106/msih_smoke.log`。版本锁定见 `environment.comparison.explicit.txt`、
`requirements.comparison.lock.txt`。
