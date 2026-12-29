# MSIH

默认使用 [v1 固定三折](../../../docs/configuration/protocol_v1.md)。v2 仅供规划，既有材料独立保留，不用于当前实验。

后续零样本图文检索的内层检查、选头、正式训练、消融和后置拟合统一使用种子 2026，每折一次。禁止沿用旧训练种子和旧模型。固定 v1 划分及生成种子保持不变。

[2026-11-06 对比准备：隔离环境、GPU 0 授权与实际验证](SETUP_COMPARISON_20261106.md)

论文：[Meta-Semantic Induction for Generalized Cross-Modal Hashing](https://doi.org/10.1109/TMM.2026.3718259)，IEEE
TMM，2026。
作者代码：[WangBowen7/MSIH](https://github.com/WangBowen7/MSIH)。本目录在作者代码基础上保留了特征重建和自定义 GZSL 适配。

重建 CLIP 特征、自定义 GZSL 划分。已有完整特征可直接执行第 4 节。

## 1. 环境

当前使用 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础环境重建见[公共初始化](../../../docs/configuration/runtime_setup.md)，方法附加依赖见 [ENVIRONMENT.md](ENVIRONMENT.md)。

```bash
conda activate torch221
```

CUDA 运行库为 12.1，系统 `nvcc` 为 11.5；普通 PyTorch 运算无需另装 Toolkit，编译 CUDA 扩展时另配匹配的 12.1 工具链。设备通过 `--device` 或 `ZS_CMR_DEVICE` 选择 GPU 0 或 GPU 1。

## 2. v1 数据与划分

通过 `tools.data_access.fixed_splits.fixed_split` 读取 `tools/data_access/gzsl_splits_v1` 和 `config/checks`。NUS-WIDE 21 类、COCO2017 80 类、MIRFlickr 24 类，各 3 折。每折固定 5000 条纯已见训练样本，查询含 2000 条纯已见和 2000 条含未见标签的样本。候选库为全部有效样本去掉查询，保留训练样本。详见[指导方案](../../../零样本跨模态检索固定实验指导方案.md)。

## 3. 特征与接入

先加载根目录 config/env.sh。原始数据与预训练权重位置见[数据说明](../../../docs/configuration/datasets.md)。v1 公共入口以 stream 模式使用冻结 ViT-B/16，按全局行号分批提取。D³ 仅用本阶段训练行重新选头。保留已有头特征缓存，不沿用旧选头或检查点。

### token mixup 对照

单次统一入口 `run_experiment.py` 支持 `--token-mixup linear|random-head|response-head`。
默认 `linear` 沿用原训练方式。`response-head` 使用同一批内图文搭档，在 D³ 和伯努利门允许替换的位置，
比较同一头与各自同模态全局 CLIP 向量的余弦相似度，保留得分较高的整头，平分时保留原样本。
`random-head` 在同样的可替换位置中随机选择，逐样本、逐模态匹配响应方案的替换头数。
两个整头方案分别按图像和文本实际替换头数占该模态 D³ 保留头数的比例混合全局重构目标。
这是受 M³R++ 的 RTM 启发的头级适配。训练记录和统一评价使用对应变体身份，推理沿用原始单模态编码。
在项目根目录查看 32 bit 实验计划：

```bash
python methods/papers/MSIH/run_experiment.py --mode plan --dataset coco2017 --fold 1 --bits 32 --token-mixup response-head
```

### M3R++:RTM（按论文重建）

`rtm.py` 中的 `cls_patch_scores` 复用冻结 CLIP 对应视觉层的 Q/K 投影，取 CLS 对所有 key 的原生 softmax 注意力，再跨头平均、取 patch 列。`full_rtm` 同步打乱搭档的 patch 与分数，逐位置保留高分项，按式（4）累加获选注意力质量、归一化得到两侧权重，并将 CLS 相加。原样本以 0.5 概率打乱 patch。
本次检索接口用同一权重混合配对文本头和两模态的全局重构目标，保持 MSIH 训练损失。合成样本在拼接层以前的逐头残差取两来源之和，与混合 CLS 对应；拼接层及以后重新前向提取。测试走原单模态编码。单卡训练入口、注意力数值检查和两份配对对照在本次实验目录 `MSIH_M3Rpp_RTM_32bit_20261129`，旧版的头级实验名为 `response-head`。

## 4. 在仓库根目录验证

```bash
python -B -m tools.runtime.prepare checks --datasets nuswide coco2017 mirflickr --execute
python -B methods/papers/MSIH/run_experiment.py --mode check --dataset coco2017 --fold 3 --bits 32
python -B -m tools.experiments.batch_rerun --methods MSIH --datasets nuswide coco2017 mirflickr --bits 32 --output runs/v1/MSIH
```

单次入口默认 plan，check 核对输入，显式 train 才执行。批量入口默认只生成计划，省略 --folds 时各数据集取 3 折。正式评分由 tools.runtime.evaluate_hash 完成，32 bit 按指南第 4.2 节补评。

## 5. 内层和重评

main_gzsl.py 的 --stage inner 从同折 1000 条检查样本中选取查询，内层候选为正式训练集，内层训练排除含暂留标签的样本，输出只供选参。--stage formal 从初始权重重新正式训练。输出按协议、阶段、数据集、折、种子与方法隔离。正式评分需验证清单、阶段和行号，旧批次只作为历史记录。

## 6. 作者协议入口与本地配置

v1 使用 `run_experiment.py`，保留的 `run_experiments.py` 只适用于 v2。作者协议入口为
`main_g_folder_coco.py`、`main_g_folder_nuswide.py`，两条路线所需数据不同。

作者的个人绝对路径配置已替换为：

- `config/common_config.example.yaml`：逐样本数据、折索引、标签词向量及闭集特征路径。
- `config/common_config_generalization.example.yaml`：作者 source/target 特征路径与文件名。

使用作者入口前，将所需模板复制为同目录的 `common_config.local.yaml` 或 `common_config_generalization.local.yaml`
，填写实际路径。加载器优先读取 `.local.yaml`，不存在时读取 `.example.yaml`；本地配置由 Git 忽略。配置中的相对数据路径以 *
*MSIH 目录** 为基准，请从该目录运行作者入口。`data/author_features/` 只是示例位置，数据需自行准备。

作者入口的默认输出为 `outputs/author_protocol/`，`--RESULT_SAVE_PATH` 可覆盖。两个脚本保留原实验超参数，设备通过
`--device cuda:1` 显式选择物理 GPU 1；请勿再设置 `CUDA_VISIBLE_DEVICES` 重映射。未调用的旧 `get_args_parser()` 参数块已移除。

通用 CLIP 权重继续由 `feature_prep/` 使用；权重目录、训练结果和缓存均被忽略。此次仓库整理未安装依赖或执行训练、特征提取和完整评价。
