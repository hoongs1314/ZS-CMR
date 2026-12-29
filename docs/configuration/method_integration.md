# 方法对接

项目提供公共资源和接口约定。各文献的改造、依赖安装、训练有效性由使用者负责，已有启动适配器不构成全部方法可直接运行的保证。

## 目录职责

每个方法独立维护 run_experiment.py，作为本项目入口，可以调用原作者模型与训练模块。ENVIRONMENT.md 维护方法依赖；ADAPTATION.md
说明当前适配和输入要求。原作者 README 保留上游材料，不承担公共初始化。

已有统一适配器登记在 tools/runtime/registry.py，方法参数和命令构造在各方法目录的 adapter.py，公共执行在 tools/runtime/runner.py。不适用现有适配器的新方法自行实现入口，遵守共同契约。

## 读取配置

```python
from tools.runtime.config import settings, dataset_paths
common = settings()
data = dataset_paths("nuswide")
# common["seed"], common["device"], common["output"]
# data["raw"], data["images"], data["base"], data["splits"]
# data["heads"], data["global_features"], data["semantics"]
```

入口统一使用
--protocol（默认 v1）、--dataset、--fold、--seed、--device、--output、--mode。显式参数覆盖公共默认值；数据和权重位置从公共配置读取。专用超参数留在方法内，不强制统一不同文献的轮数、批量大小和损失。

## 数据契约

- row_index 是原始全局样本编号；特征矩阵行位置通过 row_indices.npy 映射，不直接当成样本编号。
- 标签列严格对应 classes.json，保留多标签。COCO 同图描述归属于同一个样本，不跨划分拆分。
- 使用 fold_N.npz 的 train/query/gallery；训练信息边界与相关性定义以固定实验指南为准。
- 缺少样本、维度错误、索引错位应停止，不重新抽样或静默跳过。
- CLIP 冻结特征是可选输入，不适合的文献自行准备其需要的表示，保持固定全局编号和 v1 固定三折。

## 调用示例

以下使用已有 MDVAE 入口展示格式，运行前仍需完成该方法环境与适配核对：

```bash
python methods/papers/MDVAE/run_experiment.py --mode plan --dataset nuswide --fold 1
for dataset in nuswide coco2017 mirflickr; do
  for fold in 1 2 3; do
    python methods/papers/MDVAE/run_experiment.py --mode train --dataset "$dataset" --fold "$fold" || break 2
  done
done
```

plan 显示命令，train 启动实验。替换入口前核对方法支持的参数；未接入的方法明确报错。每次运行使用独立输出目录，保留实际配置、日志、模型和图文表示或二值码。

## 评价

连续特征或二值码均须带全局样本编号。字段和调用接口由 [evaluation/README.md](../../evaluation/README.md)
维护；科学定义由固定实验指南维护。连续训练与后置哈希分别保存产物及关联。结果汇总不属于本接入流程。
