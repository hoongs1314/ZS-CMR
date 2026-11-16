# 连续检索实验入口（阶段1）

本目录管理原连续检索文献的原始浮点表示评价。按固定指导方案 v1.1.3 执行；本轮不运行 RH、PCA、ITQ 或其他后置哈希。旧实验的指标已经存档，新指标必须由本目录入口重新计算。

## 文献清单与本轮范围

| 方法 | 原文献 | 既有工作 | 当前安排 |
| --- | --- | --- | --- |
| JFSE | *Joint Feature Synthesis and Embedding: Adversarial Cross-Modal Retrieval Revisited*，TPAMI 2022 | 固定三数据集三折适配训练完成；历史附加 RH | 取回归器原始 512 维表示，以余弦相似度重新评价 |
| MDVAE | *Multimodal Disentanglement Variational AutoEncoders for Zero-Shot Cross-Modal Retrieval*，SIGIR 2022 | 固定三数据集三折适配训练完成；历史附加 RH | 取 64 维不变语义均值，直接余弦评价 |
| DePro | *Domain Ensemble using Decoupled Prompts for Universal Cross-Domain Retrieval*，SIGIR 2025 | 图文多标签适配 DePro-ML 完成；历史附加共享 ITQ | 保留两路各归一化后的融合表示，共 1024 维，直接余弦评价 |
| PuXIM | *Purified Zero-Shot Sketch-Based Image Retrieval*，TMM 2026 | 图文多标签适配 PuXIM-ML 完成；部分位于 retry1 恢复批次 | 取独立图文编码器的 512 维表示，直接余弦评价 |
| COP | *CrOss-View Attention Prompt for Zero-Shot Sketch-Based Image Retrieval*，TMM 2026 | 已选为优先候选，尚无本项目实验 | 2026-11-16 仍未确认公开训练实现，暂未进入执行组 |
| DeFT-LoRA | *Decoupled and Fused Tuning with LoRA Experts for Universal Cross-Domain Retrieval*，AAAI 2026 | 已选为新方法候补，尚无本项目实验 | 2026-11-16 作者仓库仅 README、Coming soon，暂未进入执行组 |
| MCC | *Zero-Shot Sketch Based Image Retrieval via Modality Capacity Guidance*，IJCAI 2024 | 早期方案入选，后降为备选；未完成本项目图文实验 | 保留在方法池；当前优先级沿用最近方案 |
| CLIP-SBIR | *CLIP for All Things Zero-Shot Sketch-Based Image Retrieval, Fine-Grained or Not*，CVPR 2023 | 早期方案入选，后降为经典参考；未完成本项目图文实验 | 保留在方法池；当前优先级沿用最近方案 |

冻结 CLIP ViT-B/16 是额外连续对照，不作为新增文献方法计数。历史 CLIP-RH 与 CLIP-PCA-ITQ 在阶段1合并为一个 CLIP 连续基线，本轮另外完成9组重评。MSIH、TZSHML 为原生哈希方法，本目录不把它们的二值码改名为连续特征。AG-MIH 已退出当前比较计划。

论文来源与未运行候选状态依据：
- [JFSE 作者实现](https://github.com/CFM-MSG/Code_JFSE)、[MDVAE 论文](https://doi.org/10.1145/3477495.3532028)。MDVAE 当前实现为按论文适配，参考仓库的作者官方身份尚未确认。
- [DePro 作者实现](https://github.com/pSGAme/DePro)、[PuXIM 作者实现](https://github.com/WoodratTradeCo/PuXIM)。具体任务改动见各论文目录的 ADAPTATION.md。
- [COP 机构发表记录](https://scholars.cityu.edu.hk/en/publications/cop-cross-view-attention-prompt-for-zero-shot-sketch-based-image-/)、[DeFT-LoRA 作者仓库](https://github.com/wildboarman/DeFT-LoRA)。未确认实现不等于断言代码永远不公开。
- [MCC 作者实现](https://github.com/YHdian0716/ZS-SBIR-MCC)、[CLIP-SBIR 作者实现](https://github.com/aneeshan95/Sketch_LVM)。现有实现面向草图图像任务，加入图文主实验仍需完整适配。

## 特征复用与重训判断

本次移除的是网络输出后的 RH/ITQ，原网络训练不依赖这些处理。因此，训练记录、检查点、固定索引及连续特征核验通过的组直接重评。新结果记录来源文件和 SHA-256；不复制旧表分数。

当前四方法共 36 组：3 数据集 × 3 折 × 4 方法。固定训练种子 2024，每折训练 5000 个纯已见样本、查询 4000 个样本，检索库为固定完整候选库，含训练样本。训练轮数沿用既定适配配置：JFSE 500、MDVAE 50、DePro-ML 10、PuXIM-ML 40。这里的轮数描述本项目实际配置，具体原文差异见各方法说明。

`run_existing.py` 检查训练完成状态、轮数、检查点签名、损失有限性或模型更新记录、划分和标签签名、连续特征维度及样本编号。若检查失败，立即停止并定位：缺特征优先用对应模型补编码；缺有效模型或训练不完整再重训。本轮不会因去掉哈希而改变训练损失、选择其他轮次或重新抽样。

## 入口与输出

从仓库根目录运行，使用已安装 NumPy、PyTorch 的环境：

```bash
python -B -m tools.experiments.continuous.run_existing   --source-root /home/gmn/codes/ZS-CMR   --output /home/gmn/codes/ZS-CMR/runs/continuous_stage1_NEW
```

默认串行完成四方法、三数据集、三折。可用 `--methods JFSE MDVAE`、`--datasets mirflickr`、`--folds 1` 缩小范围；`--audit-only` 只核验产物。输出目录必须不存在，禁止覆盖历史结果。批次映射固定在 `locate()`，不根据历史成绩选择模型。

单组连续评价可独立运行：

```bash
python -B -m evaluation.evaluate_features   --method MDVAE --dataset mirflickr --fold 1   --source /path/to/embeddings.npz   --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2   --output /path/to/new_continuous_evaluation --device cuda:1
```

`--source` 接受含 `query/gallery_*_embeddings` 与样本编号的 NPZ，或含 `image.npy`、`text.npy`、`rows.npy` 的全量特征目录（也支持 `row_indices.npy`）。历史 JFSE 的文件虽然名为 codes.npz，本入口只取其中连续表示字段，忽略全部 codes 字段。四方法当前原始空间均以余弦相似度检索，仅逐向量 L2 归一化，不拟合任何后处理参数。

每组保存 `results.json`、`I2T_per_query.npz`、`T2I_per_query.npz`。批次保存 `manifest.json`、`results.json`、`summary.csv`；只有同一方法、数据集三折全部完成才生成三折平均。四主口径按已见、未见、纯未见、混合排列，两个检索方向分别记录 mAP@ALL、P@50、mAP@50。JSON 同时保留辅助查询组、零相关查询数、H 和输入签名。

浮点分数只有完全相等才算并列，按并列组内排序的期望计算 AP。GPU 路径逐名次计算同一条件期望，CPU 路径保留原并列计数公式用于核验；这只改变计算实现，不改变相关性、排序或 AP 定义。`evaluation.metrics.continuous` 直接处理浮点分数，不经过整数哈希评价接口。允许 CPU 做小规模测试；服务器正式评价仅物理 GPU 1，禁止 CUDA_VISIBLE_DEVICES 重映射。

冻结 CLIP 单独运行：`python -B -m tools.experiments.continuous.run_clip --output /path/to/new_clip_results`。它核验原冻结特征签名，按同一三折和四口径直接评价，无任务训练。

本轮结果位于 `runs/continuous_stage1_20261116/`；`all_results/summary.csv` 汇总四文献与CLIP的45组结果，两个方向各自保存三折平均。完整指标与逐查询数组已下载至本地同路径。

## 需要重新训练时

- JFSE：`methods/papers/Code_JFSE/run_full_experiments.py --plan` 查看当前连续阶段命令，`--launch` 执行；`--datasets`、`--folds` 限定缺失组。训练使用 TensorFlow 环境，评价使用 PyTorch 环境。`run_gzsl.py` 只保存 embeddings.npz，不再生成随机投影和二值码。
- MDVAE：`methods/papers/MDVAE/run_experiments.py --mode full --epochs 50 --device cuda:1`；同样支持限定数据集与折。`evaluate_gzsl.py` 直接调用当前连续评价器。
- DePro / PuXIM：`python -m tools.experiments.depro_puxim.run --method DePro --dataset mirflickr --fold 1 --output /path/to/new_run --device cuda:1`。主入口和带恢复入口 run_retry 均在全量连续编码后只做阶段1评价。
- 已完成 DePro/PuXIM 的特征单独重评：`python -m tools.experiments.depro_puxim.resume_evaluation --output /path/to/training --evaluation-output /path/to/new_evaluation`。

原始网络、损失和数据接入沿用各方法适配实现。数据源或预训练权重如在当前授权目录之外，先依项目权限核对再执行对应训练；本次36组重评只读已授权目录内现成特征。

四篇连续文献的旧 RH／ITQ 生成和重评入口已移除；历史日志、模型、特征、结果及已保存源码快照继续保留。独立 CLIP 简单哈希基线及原生哈希方法不在本次清理范围。阶段2候选与适配边界见 [后置哈希接入方案](../../../docs/posthoc_hashing_proposal.md)；共享模块已实现，入口及验证方式见 [公共后置哈希模块](../posthoc/README.md)。各批次的实际完成范围以对应运行记录为准。

## 验证

```bash
python -B -m unittest discover -s evaluation/tests -v
python -B -m unittest tools.experiments.depro_puxim.test_core -v
```

测试覆盖精确并列期望、四口径相关性、零相关查询、样本编号对齐、拒绝整数码或无效特征及历史哈希接口回归。真实实验完成状态以本批次 results.json 的 complete 和日志为准。
