# JFSE：连续检索阶段1

> 当前执行路径：单实验 `run_experiment.py` 已切换到 PyTorch，环境与当前命令见 [ENVIRONMENT.md](ENVIRONMENT.md)。本文下方旧 TensorFlow/Octave/NumPy 运行说明保留为迁移前参考，不作为当前安装或启动步骤。原作者源码保持可审计。
> 迁移保留数学目标及更新顺序；框架随机数、SVD/eigendecomposition 与浮点舍入存在差异，JFSE 的 PyTorch Adam 与 TF1 Adam epsilon/bias correction 实现也存在细节差异。数学小样本对照通过后仍须进行正式训练有效性检查。TZSHML 非默认缺标签恢复使用谱分解解 Sylvester 方程并检查残差；当前固定 missing_rate=0。

本目录保留作者代码及固定三折图文适配。当前只训练、导出512维连续表示和评价余弦检索；旧RH、多码长生成及重评入口已删除。历史日志、权重、特征与结果保留，不因本次清理重新训练。

作者仓库：https://github.com/CFM-MSG/Code_JFSE ，来源提交 3c9cac54bc5d9f184ffb64389883a7b9491aea05。原 demo.py
保留作者默认训练路径；本项目使用 run_gzsl.py 的第3.4节零样本分支。

## 环境与入口

训练沿用独立 TensorFlow 环境方案 jfse_tf215_gpu（新服务器需另行准备）（Python3.10、TensorFlow2.15.1、tf_slim1.1.0、NumPy1.26.4）；tf_compat.py 保留TF1图模式。版本清单见
environment.gpu.explicit.txt、requirements.gpu.lock.txt。评价使用 `torch221`（Python 3.12.16、PyTorch 2.2.1+cu121、CUDA 运行库 12.1），通过 `--eval-python ~/miniconda3/envs/torch221/bin/python` 指定。当前固定实验入口使用物理GPU1，不设置设备重映射；旧
GPU_SETUP.md 是日期环境核验记录。

从仓库根目录预览，不创建输出或训练：

~~~bash
python methods/papers/Code_JFSE/run_full_experiments.py --plan --datasets mirflickr --folds 1
~~~

实际训练需添加 --launch 并指定新的 --output；完整命令和产物见 [训练说明](FULL_TRAINING.md)
，复用已有模型见 [连续实验入口](../../../tools/experiments/continuous/README.md)
。阶段2设计见 [后置哈希方案](../../../docs/records/posthoc_hashing_proposal.md)。

## 数据与改动

- 三数据集的两模态输入使用已有冻结 CLIP ViT-B/16 全局 512 维特征，保持原三折、样本配对和完整多标签。
- 类别语义来自同一冻结 CLIP 的类别名称提示词；训练样本语义是其所有正标签类别向量的均值。真实训练样本仅来自固定的 5000
  个纯已见样本，未见类仅使用类别名称语义与随机噪声。
- `train.py` 参数化标签列数和四个网络输出维度，并新增 `build_zero_shot_losses()`。原默认 4096/300/200 行为及 demo
  目标保持；新入口指定 512 维、21/80/24 个标签和 `enable_zero_shot=True`。
- CMPM 原来的“标签向量完全相同”正样本规则保持。部分标签重合而非完全相同仍被其损失视为负样本；评价则使用约定的语义标签重合。
- 新入口在固定的 5000 个训练样本上拟合 MinMaxScaler，并复用于查询和图库，替代作者 demo 的逐批归一化。查询和图库不参与拟合，不用测试指标挑选最好轮次。

## 未见类分支与公式对应

每个训练批次从本折 `unseen_columns` 均匀、有放回地抽取类别；图文使用相同的类别顺序和独立高斯噪声。生成器、回归器、模态判别器全部共享已见分支权重。合成的是特征向量，无需预生成图片或伪特征文件。

| 论文公式 | 代码项             | 内容                              |
|------|-----------------|---------------------------------|
| (17) | `loss_da_zero`  | 已见真实 CMPM＋已见合成 CMPM＋未见合成 CMPM   |
| (18) | `loss_adv_zero` | 已见真实、已见合成、未见合成的模态交叉熵之和，使用作者 GRL |
| (19) | `loss_cyc_zero` | 已见真实/合成与未见合成表示对相应类别语义的重建误差      |

新入口统一使用 `A = beta * DA + gamma * ADV + lambda * CYC`：生成器目标为已见 WGAN 生成器损失＋A；回归器目标为 A；模态分类器目标为
`gamma * ADV`。GRL 反转流向生成器、回归器的模态梯度，分类器自身最小化正交叉熵。WGAN 判别器仍仅接收已见真实/合成样本。每批按
D×5、G、R、M 顺序更新。

原 demo 的损失权重分布与论文统一目标不同，且生成器目标没有 CMPM；新分支按公式 (16) 和 Algorithm 1 明确连接三个损失，原 demo
仍使用原目标。`--beta-da 0.0001 --gamma-adv 0.01 --lambda-cyc 0.1` 是借鉴原代码量级的**适配初值**
，未调参，也未标称论文数据集最优参数。作者源码的网络结构、softmax
模态交叉熵、按元素平均的循环误差等约定保留；这些细节与论文描述有差异。本实现用于统一特征实验，不作为逐项复现原表的声明。

`--unseen-batch-size 0` 默认令未见合成批次与当前已见批次同样大小，可设正整数独立控制。未见标签是全局类别列对应的
one-hot。只用已见训练样本拟合的语义缩放器变换未见类别语义；变换后可超出 [0,1]，不额外裁剪或重新拟合。单类别条件合成是本次适配选择，未生成多标签组合条件。
`run.json` 记录权重、未见类列号、采样种子和逐批 seen/unseen/zero 损失项。

## 产物与评价

每折保存检查点、缩放参数、embeddings.npz 和 run.json。图文浮点表示与样本编号一起保存。阶段1逐向量L2归一化后按余弦排序，由
evaluation.evaluate_features 输出四口径 mAP@ALL、P@50、历史对照 mAP@50 及逐查询数组；精确同分采用并列期望。

512维表示不区分bit数。后置哈希将在阶段2独立拟合；本目录当前不产生哈希投影或二值码。历史 codes.npz 中的连续字段仍可由共同评价器读取，二值字段被忽略。
