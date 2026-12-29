# 方法实现

> 公共单次入口默认使用 [v1 固定三折](../docs/configuration/protocol_v1.md)。仅支持 v2 的独立入口保留作规划参考，不用于当前实验。
后续零样本图文检索的内层检查、选头、正式训练、消融和后置拟合统一使用种子 2026，每折一次。禁止沿用旧训练种子和旧模型。固定 v1 划分及生成种子保持不变。

按来源组织文献方法和自研网络。每个方法独立维护环境、训练入口和适配说明。

本文中的子目录路径相对 `methods/`；文献表中的脚本名相对该方法目录。

## 选择目录

| 目录                      | 放什么                            | 从哪里开始                                                        |
|-------------------------|--------------------------------|--------------------------------------------------------------|
| `papers/`               | 文献源码及其本项目适配                    | 在下表选择方法，阅读项目适配说明。                                            |
| [hash/](hash/README.md) | IDGH、DPBE、DDSPH、KDPH 原始训练与迁移测试 | 阅读训练协议和当前准备状态。                                               |
| `ours/` | 本项目自研网络 | [MSIH 自研系列和 Budget16 全码长](ours/MSIH/README.md) · [DeepITQPQ](ours/DeepITQPQ/) · [PuXIMH](ours/PuXIMH/) · [方法对接](../docs/configuration/method_integration.md) |

## 文献入口

环境安装见各方法的 ENVIRONMENT.md，统一训练使用本方法目录的 run_experiment.py；下表说明底层适配实现。

| 方法                                                  | 说明                          | 主要入口                                    |
|-----------------------------------------------------|-----------------------------|-----------------------------------------|
| [MSIH](papers/MSIH/README.md)                       | 广义跨模态哈希及v1 三折适配              | `run_experiment.py`、`main_gzsl.py`     |
| [JFSE](papers/Code_JFSE/README_GZSL.md)             | 合成表示、v1 三折连续检索适配             | `run_experiment.py`、`run_gzsl_torch.py` |
| [MDVAE](papers/MDVAE/README_GZSL.md)                | 第三方参考结构及连续检索适配              | `run_experiments.py`、`evaluate_gzsl.py` |
| [TZSHML](papers/TZSHML/README.md)                   | 作者 MATLAB 实现的 Python 移植     | `run_fixed_fold.py`                     |
| [ZSDH_ACC](papers/ZSDH_ACC/README_GZSL.md)          | MATLAB/Octave 方法及固定数据接入     | `run_gzsl.m`                            |
| [DePro](papers/DePro/ADAPTATION.md)                 | 图文多标签适配，作者代码保留在 author      | 公共编排见 tools                             |
| [PuXIM](papers/PuXIM/ADAPTATION.md)                 | 图文多标签适配，作者代码保留在 author      | 公共编排见 tools                             |
| [CSD](papers/CSD/README.md)                         | 交叉借鉴，当前为 KIT-ML 检索代码        | `train.py`；尚未接入图文固定实验                   |
| [Uni-Retrieval](papers/Uni-Retrieval/ADAPTATION.md) | ACL 2025 对比候选；提示路径核心实现待补齐   | `prepare_check.py`；不可正式训练               |
| [STNET](papers/STNET/ADAPTATION.md)                 | AAAI 2024 条件对比候选；完整草图交互实现缺失 | `prepare_check.py`；不可正式训练               |
| [普通哈希](hash/README.md)                              | 作者原始训练后在本项目各折迁移测试           | 作者入口待核验；迁移入口待接入                         |

## 开始实验

1. 阅读根目录[固定实验指导方案](../零样本跨模态检索固定实验指导方案.md)，明确本次数据、折数、码长、种子和设备。
2. 阅读目标方法的环境与适配说明。不同方法使用各自兼容的环境，不默认共享同一套依赖。
3. 用[数据接入工具](../tools/data_access/README.md)核对所需格式，再按方法入口运行。
4. 保存实际配置、输入与评分版本、日志和结果；按指南核对完整性后汇总。

作者原始入口可能使用原论文的数据和评价设置。本项目实验应采用方法说明中明确标注的适配入口。CSD 当前仍是 KIT-ML
检索代码，尚未接入固定图文实验。

## 新增方法

上述四种跨模态哈希文献及其统一接入放入 `hash/`，其他文献方法放入 `papers/<简称>/`，自研方法放入 `ours/<方法名>/`
。每个目录的说明至少包括：来源与许可证、环境、数据输入、训练及评价命令、输出位置、参数来源和适配差异。

保留作者代码、必要词表和码表，避免将嵌套 `.git` 提交成子模块。模型专用实现留在方法目录；确有多个方法共用的数据和流程放入
`tools/`，公共评分放入 `evaluation/`。

## 数据与产物

权重、特征、日志和批次结果不纳入源码提交。现有 `runs/`、`outputs/`、`logs/` 由 Git
忽略；支持输出参数的入口可将产物保存在仓库外。源码目录见[项目首页](../README.md)
，归档产物位置见[服务器资产](../docs/configuration/server_layout.md)。

已退出对比的 AG-MIH 保存在 [archive/](../archive/README.md)。
