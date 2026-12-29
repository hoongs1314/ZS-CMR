# Budget16 全码长与 MSIH 自研方法

本目录是自研代码的维护入口。`Budget16` 是方法名，`--bits` 指定实际码长。16、32、64、128 位各自选头、选轮和训练，代码共用，各码长独立保存模型。文献原版保留在 [MSIH](../../papers/MSIH/README.md)。

## 查看配置

在 ZS-CMR 根目录执行下列只读命令。默认 `plan` 仅向终端输出一个方法、一个数据集、一个折和一个码长的计划，不导入训练模块，不读取样本，不创建实验目录。

```powershell
python -B -m methods.ours.MSIH.run_experiment --mode plan --dataset mirflickr --fold 1 --bits 16
```

`--dataset` 可选 `nuswide`、`coco2017`、`mirflickr`，`--fold` 为 1、2、3。入口仅支持 v1 和种子 2026。默认方法为 `Budget16`，每次只运行一种方法。

| `--method` | 用途 | 内层可选档号 |
|---|---|---|
| `Base26` | 同折同宽的原版 MSIH 对照 | 0 |
| `Role16` | 固定 A，对应 Budget16 匹配权重为零的直接对照 | 2 |
| `Budget16` | 同一匹配强度共同调节候选首位、查询偏好和第四位 | 2、3、4、5、6 |
| `Pair16` | 分开控制三个改动，保留原有配对诊断 | 2、6、12、13、16 |
| `Keep16` | 通过训练语义选择保留哪些位 | 15 至 19 |
| `Capacity16` | 用训练有效秩决定候选组，再选择内容投影与覆盖位 | 0 至 6 或 7 至 9 |

表中列出能进入正式阶段的档号。`plan` 的 `scales` 还包含内层诊断档。各方法分别调用，默认 Budget16 不叠加 Pair16、Keep16 或 Capacity16。六种方法共用一个冻结的 CLIP ViT-B/16 输入体系，不预给未见类名、暂留类名或其衍生信息。

## 从哪里改

| 代码 | 职责 |
|---|---|
| [run_experiment.py](run_experiment.py) 和 [selection.py](selection.py) | 参数、档位、检查轮、内层选择和回退 |
| [training.py](training.py) 和 [losses.py](losses.py) | 训练范围、重新选头、优化、CSJoint、导出二值码 |
| [coverage.py](coverage.py)、[model.py](model.py) 和 [keep.py](keep.py) | 遮类回归、单塔参考库、匹配和码位替换 |
| [capacity](capacity/) | 有效秩、分组拟合、投影与内容位对齐 |
| [cached_heads.py](cached_heads.py) | 可选的冻结输入只读缓存 |
| [evidence.py](evidence.py) 和 [emit_fold.py](emit_fold.py) | 文件签名、内层来源核对、公共评分和逐折通知 |
| [extensions](extensions/) | 依赖额外输入的历史模块。独立保存，未接入上述六种方法 |

[适配说明](ADAPTATION.md) 记录历史来源、选择规则和扩展边界。[环境说明](ENVIRONMENT.md) 列出依赖和执行参数。[来源清单](sources.json) 可按方法和码长定位原始代码及正式批次。

## 维护规则

后续修改在本仓完成。运行副本从主仓生成并记录源码版本和签名，历史归档保持原样。新入口不读取历史选择、模型或成绩。训练与评分输出保存在本次独立目录，成绩由比对系统采集到 MySQL。开始实际运行前，按[项目约定](../../../AGENTS.md)和[固定实验指南](../../../零样本跨模态检索固定实验指导方案.md)完成授权、方案登记和逐折采集检查。

本次整理只检查了源码、配置和选择逻辑。尚未使用本入口训练、重评或验收采集链路。历史成绩对应原始归档。
