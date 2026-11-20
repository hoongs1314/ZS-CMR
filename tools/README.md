# 数据与实验工具

负责数据准备和实验流程组织。模型实现位于 [methods/](../methods/README.md)
，公共评分位于 [evaluation/](../evaluation/README.md)。

本文中的 `tools/...` 路径相对仓库根目录；命令均从仓库根目录执行，使用对应方法的 Python 环境。

## 按任务找入口

| 要做什么             | 入口                                                          | 执行影响                            |
|------------------|-------------------------------------------------------------|---------------------------------|
| 查看一个或多个模型需要的数据格式 | `python -m tools.data_access plan`                          | 列出任务与路径，不生成数据。                  |
| 准备模型需要的数据        | `python -m tools.data_access prepare`                       | 核验、复用或导出数据，默认只在终端报告状态。          |
| 四篇连续文献的阶段1重评     | [continuous/README.md](experiments/continuous/README.md)    | 核对模型与固定索引，只评价原始连续特征；写入新目录。      |
| 连续模型的公共阶段2哈希     | [posthoc/README.md](experiments/posthoc/README.md)          | 共用Bi-half/SH，默认只出计划，显式执行后写入新目录。 |
| 运行 DePro / PuXIM | `tools/experiments/depro_puxim/`                            | 包含训练、编码、评价和恢复入口；运行范围由参数决定。      |
| 补齐已训练模型的缺失评价     | `python -m tools.experiments.depro_puxim.resume_evaluation` | 读取已有连续特征，在新目录重新评价，不重新训练。        |
| 本地修改并同步服务器源码     | [Git 同步说明](../docs/configuration/git_workflow.md)           | 本地提交并推送，服务器通过 Git 快进更新。         |

## 数据准备示例

先查看计划：

```bash
python -m tools.data_access plan --models IDGH MDVAE TZSHML --datasets mirflickr nuswide
```

准备全部三个数据集的目标方法输入：

```bash
python -m tools.data_access prepare --models MDVAE --datasets nuswide coco2017 mirflickr
```

数据准备保持现有类别和样本索引，不重新抽样，也不启动模型训练。模型支持范围、输入格式和依赖见 [data_access/README.md](data_access/README.md)。

## 实验编排与恢复

[DePro / PuXIM 共享工具](experiments/depro_puxim/README.md)只服务这两个方法。其他方法继续使用自己的训练入口和环境。

恢复评价时，`--output` 必须指向已有运行目录。先核对输入签名、保存的模型输出和设备授权，再执行：

```bash
python -m tools.experiments.depro_puxim.resume_evaluation --output /path/to/existing-run --evaluation-output /path/to/new-continuous-evaluation --device cuda:1
```

批处理脚本可能包含固定批次名称或历史路径，不能仅凭脚本存在就直接启动。

## 修改与验证

- 新增模型的数据需求，优先修改 `data_access/catalog.py`，复用已有准备任务。
- 方法专用的模型和损失放回 `methods/`；公共评分定义由 `evaluation/` 维护。
- `data_access/legacy/` 保存旧工具与来源证据，历史路径和协议不作为新实验默认值。

