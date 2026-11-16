> 当前入口更新（2026-11-16）：阶段1仅评价原始连续表示，GPU 使用物理编号1。完整清单、当前命令和输出规则见 [连续实验入口](../../../tools/experiments/continuous/README.md)。下文含历史环境与实验记录；旧RH、多码长和GPU0命令不用于本轮新实验。

# JFSE：固定三折 COCO/NUS-WIDE/MIRFlickr 适配

三数据集各三折的一键完整训练入口为 `train_three_datasets.sh`，详细参数、非训练预览和日志位置见 [FULL_TRAINING.md](FULL_TRAINING.md)。默认 9 组串行使用 GPU 0、每折 500 轮、64 位；本次仅生成并检查脚本，未启动训练。MIRFlickr 已补齐 22483 条全局特征与 24 类名称语义，复用原固定三折。

作者代码：<https://github.com/CFM-MSG/Code_JFSE>，提交 `3c9cac54bc5d9f184ffb64389883a7b9491aea05`。本目录保留原 `demo.py` 默认训练路径；`run_gzsl.py` 显式启用新增的第 3.4 节零样本分支。

**2026-11-06 更新：未见类分支补齐后，按用户要求新增独立 GPU 环境与 TF1 兼容层。当前入口默认使用物理 GPU 0。GPU 最小运算及模型构图验证结果见 `GPU_SETUP.md`；本轮不执行 JFSE 前向、训练、参数更新或合成特征生成。此前 `outputs/setup_20261106_*` 的烟雾记录属于旧的已见类 CPU 路径。**

## 环境

默认环境 `jfse_tf215_gpu`：Python 3.10、TensorFlow 2.15.1、CUDA 12.2 运行库、cuDNN 8.9.4、tf_slim 1.1.0、NumPy 1.26.4、SciPy 1.12.0、scikit-learn 1.3.2。`tf_compat.py` 使用 `tensorflow.compat.v1` 和独立 `tf_slim` 保留图模式、原层命名和优化目标；未改网络宽度、零样本损失、数据或三折。

从零创建命令：

```bash
conda create -n jfse_tf215_gpu --override-channels -c conda-forge -y python=3.10 pip=24.3.1 numpy=1.26.4 scipy=1.12.0 scikit-learn=1.3.2
conda activate jfse_tf215_gpu
python -m pip install "tensorflow[and-cuda]==2.15.1" tf_slim==1.1.0 --index-url https://pypi.org/simple
python -m pip check
```

GPU 完整软件版本锁定在 `environment.gpu.explicit.txt` 与 `requirements.gpu.lock.txt`。已配置服务器直接激活即可。原 `jfse_tf115` CPU 环境及其 `environment.explicit.txt`、`requirements.lock.txt` 保留；CPU 运行需显式添加 `--device cpu`。

`--device gpu:0` 为默认值，只启用一张 GPU、按需分配显存，并核对 TensorFlow 设备 PCI 地址与 `nvidia-smi --id=0` 一致。入口不设置 `CUDA_VISIBLE_DEVICES`；若外部设置了该变量，须先取消，以保持物理编号。无法识别 GPU 时明确报错，不静默改成 CPU。原 `demo.py` 也通过同一兼容层使用 GPU 0，但固定三折实验应使用 `run_gzsl.py`。

## 数据与改动

- 三数据集的两模态输入使用已有冻结 CLIP ViT-B/16 全局 512 维特征，保持原三折、样本配对和完整多标签。
- 类别语义来自同一冻结 CLIP 的类别名称提示词；训练样本语义是其所有正标签类别向量的均值。真实训练样本仅来自固定的 5000 个纯已见样本，未见类仅使用类别名称语义与随机噪声。
- `train.py` 参数化标签列数和四个网络输出维度，并新增 `build_zero_shot_losses()`。原默认 4096/300/200 行为及 demo 目标保持；新入口指定 512 维、21/80/24 个标签和 `enable_zero_shot=True`。
- CMPM 原来的“标签向量完全相同”正样本规则保持。部分标签重合而非完全相同仍被其损失视为负样本；评价则使用约定的语义标签重合。
- 新入口在固定的 5000 个训练样本上拟合 MinMaxScaler，并复用于查询和图库，替代作者 demo 的逐批归一化。查询和图库不参与拟合，不用测试指标挑选最好轮次。
- 原模型产生连续表示。新增公共随机超平面哈希，图文共用同一固定高斯投影、默认种子 2024、零阈值；没有额外学习目标。报告方法名为 **JFSE + random-hyperplane hash**，同时保留连续表示与余弦结果。该量化选择是本次适配默认值，原记录没有指定 ITQ 或其他具体算法。

## 未见类分支与公式对应

每个训练批次从本折 `unseen_columns` 均匀、有放回地抽取类别；图文使用相同的类别顺序和独立高斯噪声。生成器、回归器、模态判别器全部共享已见分支权重。合成的是特征向量，无需预生成图片或伪特征文件。

| 论文公式 | 代码项 | 内容 |
|---|---|---|
| (17) | `loss_da_zero` | 已见真实 CMPM＋已见合成 CMPM＋未见合成 CMPM |
| (18) | `loss_adv_zero` | 已见真实、已见合成、未见合成的模态交叉熵之和，使用作者 GRL |
| (19) | `loss_cyc_zero` | 已见真实/合成与未见合成表示对相应类别语义的重建误差 |

新入口统一使用 `A = beta * DA + gamma * ADV + lambda * CYC`：生成器目标为已见 WGAN 生成器损失＋A；回归器目标为 A；模态分类器目标为 `gamma * ADV`。GRL 反转流向生成器、回归器的模态梯度，分类器自身最小化正交叉熵。WGAN 判别器仍仅接收已见真实/合成样本。每批按 D×5、G、R、M 顺序更新。

原 demo 的损失权重分布与论文统一目标不同，且生成器目标没有 CMPM；新分支按公式 (16) 和 Algorithm 1 明确连接三个损失，原 demo 仍使用原目标。`--beta-da 0.0001 --gamma-adv 0.01 --lambda-cyc 0.1` 是借鉴原代码量级的**适配初值**，未调参，也未标称论文数据集最优参数。作者源码的网络结构、softmax 模态交叉熵、按元素平均的循环误差等约定保留；这些细节与论文描述有差异。本实现用于统一特征实验，不作为逐项复现原表的声明。

`--unseen-batch-size 0` 默认令未见合成批次与当前已见批次同样大小，可设正整数独立控制。未见标签是全局类别列对应的 one-hot。只用已见训练样本拟合的语义缩放器变换未见类别语义；变换后可超出 [0,1]，不额外裁剪或重新拟合。单类别条件合成是本次适配选择，未生成多标签组合条件。`run.json` 记录权重、未见类列号、采样种子和逐批 seen/unseen/zero 损失项。

## 检查与后续手动运行

下面是运行命令说明。本轮未执行；`smoke` 同样会更新参数，需在用户后续授权运行时使用。

```bash
conda activate jfse_tf215_gpu
cd /home/gmn/codes/ZS-CMR/Code_JFSE
python -B check_gpu.py
python -B run_gzsl.py --mode check --fold 1 \
  --data /home/gmn/datasets/processed/coco2017_zscmr_clip_global_v1 \
  --semantics /home/gmn/datasets/processed/coco2017_zscmr_class_semantics_v1

python -B run_gzsl.py --mode smoke --fold 1 --bits 16 --batch-size 4 \
  --data /home/gmn/datasets/processed/coco2017_zscmr_clip_global_v1 \
  --semantics /home/gmn/datasets/processed/coco2017_zscmr_class_semantics_v1 \
  --output outputs/my_smoke_run
```

NUS-WIDE/MIRFlickr 将路径中的 `coco2017` 换为 `nuswide`/`mirflickr`；三折使用 `--fold 1/2/3`。输出目录必须不存在。`smoke` 使用一个真实训练批次、8 个查询、64 个图库样本，不是正式评价。

正式训练需要显式 `--mode train --epochs N`，默认 epoch 为作者 demo 的 500；按拟定训练预算设置 N。当前入口默认 GPU 0，完整训练耗时尚未测量。`check_gpu.py` 只执行 2×2 矩阵 GPU 运算，并为 21/80 类配置构建模型、梯度和优化器图；不执行 JFSE 前向、变量初始化、合成或参数更新。真实批次的损失/梯度数值及收敛情况仍待后续实验验证。

输出含 TF 检查点、缩放参数、公共投影、连续表示、二值码、原行号和 `run.json`。统一评价：

```bash
conda activate zscmr_torch221
python -B /home/gmn/codes/ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py \
  --codes /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/outputs/my_smoke_run/codes.npz \
  --splits /home/gmn/datasets/processed/coco2017_gzsl_v2 --fold 1 --smoke \
  --output /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/outputs/my_smoke_run/metrics.json
```

正式全量码去掉 `--smoke`，评价器会核对查询与图库是否完整。上述适配用于共同特征、共同划分下的比较，不标称论文原表复现。

## 多码长后处理实验

已完成模型的其他码长通过 [MULTIBIT.md](MULTIBIT.md) 中的 `run_multibit.sh` 批量生成和评价。默认只预览；8/16/32/64/128 bit 共用原连续表示，64 bit 默认复用已有结果，不重复训练。
