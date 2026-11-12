# 数据与实验工具

本目录存放跨方法的数据准备、实验编排与维护说明，不放网络结构或原始数据。

## 内容

| 子目录 | 职责 |
|---|---|
| [data_access](data_access/README.md) | 按单个或多个方法生成准备计划，核验固定索引，复用或导出所需格式。 |
| [experiments/depro_puxim](experiments/depro_puxim/README.md) | DePro/PuXIM 的共享数据读取、训练、编码、ITQ、评价编排与恢复。并非所有方法通用的训练框架。 |
| [maintenance](maintenance/README.md) | 仓库布局核验及后续维护说明。 |

## 常用入口

以下命令在仓库根目录、对应项目环境中执行：

```bash
python -m tools.data_access plan --models IDGH MDVAE TZSHML --datasets mirflickr nuswide
python -m tools.data_access prepare --models MDVAE --datasets mirflickr --report /path/to/new-report.json
python -m tools.experiments.depro_puxim.resume_evaluation --output /path/to/existing-run --device cuda:1
```

`plan` 只生成准备计划；`prepare` 按模型需求复用或处理数据，不训练、不重抽划分。评价恢复入口只补缺失评价，备份已有逐查询文件，不重新训练。运行前核对方法专用环境、输入签名和设备授权。

## 边界

原数据工具保留在 `data_access/legacy/`，其历史路径和协议不作为当前默认入口。方法专用的模型代码仍在 `methods/`。公共评价定义位于 `evaluation/`；本目录负责组织调用，不自行另定指标。

运行验证：`python -B -m unittest tools.data_access.test_core tools.data_access.test_migration tools.experiments.depro_puxim.test_core -v`。
