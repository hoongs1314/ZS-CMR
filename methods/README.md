# 方法实现

这里按方法来源组织代码。各方法保持独立环境，训练入口、输入要求和适配差异在其子目录说明中维护。

## 子目录

- `papers/`：文献方法及其本项目适配。保留作者许可证、必要词表与源码，不使用嵌套 Git 子模块。
- `ours/`：本项目自研网络。当前没有实现，后续按方法名称建立目录。
- `baselines/clip/`：冻结 CLIP 连续检索、共享随机超平面和仅用训练样本拟合的 PCA/ITQ。

## 文献入口

| 方法 | 说明 | 主要入口 |
|---|---|---|
| [MSIH](papers/MSIH/README.md) | 广义跨模态哈希及固定三折适配 | `main_gzsl.py`、`run_experiments.py` |
| [JFSE](papers/Code_JFSE/README_GZSL.md) | 合成表示、固定三折与多码长适配 | `run_gzsl.py`、`run_full_experiments.py` |
| [MDVAE](papers/MDVAE/README_GZSL.md) | 第三方参考实现及共享随机投影适配 | `run_experiments.py`、`run_mirflickr_v112.py` |
| [TZSHML](papers/TZSHML/README.md) | 作者 MATLAB 实现的 Python 移植 | `run_fixed_fold.py` |
| [ZSDH_ACC](papers/ZSDH_ACC/README_GZSL.md) | MATLAB/Octave 方法及固定数据接入 | `run_gzsl.m` |
| [DePro](papers/DePro/ADAPTATION.md) | 图文多标签适配，作者代码保留在 author | 公共编排见 tools |
| [PuXIM](papers/PuXIM/ADAPTATION.md) | 图文多标签适配，作者代码保留在 author | 公共编排见 tools |
| [CSD](papers/CSD/README.md) | 交叉借鉴，当前为 KIT-ML 检索代码 | `train.py`；尚未接入图文固定实验 |
| [普通哈希](papers/normal-hashing/README.md) | IDGH、DPBE、DDSPH、KDPH 及统一接入 | `run.py` |

## 使用与新增方法

先阅读根目录实验指南，再进入方法目录按 README 配置环境。不得把一个模型的环境强行应用到其他模型。公共数据准备从仓库根目录执行 `python -m tools.data_access plan --models MDVAE TZSHML --datasets mirflickr`。

新文献放入 `papers/<简称>/`；自研方法放入 `ours/<方法名>/`。每个方法记录来源、依赖、数据契约、训练与评价命令、参数来源和相对原方法的变化。作者原始指标可保留；正式对比使用固定指南口径，并注明实际评价版本。

数据与权重不提交。现有 `runs/`、`outputs/`、`logs/` 继续由 Git 忽略；未来可通过各入口的输出参数保存到仓库外。已退出对比的 AG-MIH 位于 `archive/`。
