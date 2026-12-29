# 运行环境与输入

## 依赖

在 ZS-CMR 仓库根目录使用 Python 3.12。`plan` 仅需要标准库。实际执行沿用[公共环境](../../../docs/configuration/runtime_setup.md)和[原版 MSIH 依赖](../../papers/MSIH/ENVIRONMENT.md)。历史环境包括 PyTorch 2.2.1+cu121、torchvision 0.17.1、NumPy 1.26.4、SciPy 1.12.0、transformers 4.40.2、torch-kmeans 0.2.0。训练需要 CUDA，使用 `--device cuda:N` 或 `ZS_CMR_DEVICE` 指定设备。

入口复用仓库中的 [MSIH 模型和训练器](../../papers/MSIH/)、[CSD 的损失实现](../../papers/CSD/metric.py)、[固定划分](../../../tools/data_access/fixed_splits.py)及[公共评分器](../../../tools/runtime/evaluate_hash.py)。制作运行副本时保留这些目录及其依赖和配置文件。旧实验目录无需加入模块搜索路径。

## 冻结特征

按仓库公共配置准备三库原始样本、固定 v1 索引和检查名单、冻结 CLIP ViT-B/16 权重。训练行、候选行与描述顺序由公共读取器确定。执行阶段可选择以下输入。

| 参数 | 读取方式 |
|---|---|
| 不指定缓存 | 通过 `FrozenHeadSource` 按行读取原图、文本并计算冻结特征 |
| `--cache DIR` | 从单个数据集目录读取 `verified.json`、`images.fp32`、`texts.fp32` |
| `--cache DIR --cache-extra EXTRA` | 从 DIR 读取 `verified.json`、`texts0.fp32`，从 EXTRA 读取 `images.fp32`、`texts1.fp32` |

缓存须符合原版生成器的输入签名、样本行号、描述偏移和文件长度。读取器另以许可训练行抽查前 48 条的还原值，仍需原图文和权重。抽查只覆盖部分内容。缓存不符时终止，不在原目录生成或修补缓存。

## 阶段参数

默认的 `--mode plan` 仅展示计划。以下参数说明供获准的后续运行使用。入口不负责登记批次、启动采集器或调度下一折。

- `--mode inner` 完成当折内层选择。`--mode formal` 需要通过 `--inner` 指向同方法、同折、同码长的内层输出目录，按选定轮数从头重训。
- Budget16、Pair16、Keep16 在两个执行阶段都需通过 `--baseline` 提供同折同宽的 Base26 内层输出目录。其余三种方法无需提供。
- 每个阶段单独指定 `--output` 新目录、`--batch` 本阶段批次键、`--delivery` 采集根目录。`--method-id` 须与登记一致，缺省为方法名小写。已有输出目录会被拒绝。不得用 `-O` 关闭数值断言。
- 采集网络为 `MSIH`。内层阶段名为“内层配置选择”，模式为 `汉明 E{轮次} S{档号}`。正式阶段名为“正式”，模式为“汉明”。`run.method` 使用方法名，`results.method` 内层使用方法名，正式使用 `MSIH-{方法名}`。两阶段分别核对计划中的模式、折次和预期数量。

内层保存 `checks.json`、各检查点双塔码、候选记录及 `run.json`。正式目录包括 `selection.json`、`last.pt`、`hash_codes.npz`、日志和 `evaluation/`。内层与正式都调用独立的逐折通知脚本，32 位正式结果还要求补充评分完成。文件发布后仍需按比对系统手册核实采集、回读和验收。
