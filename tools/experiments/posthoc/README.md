# 公共后置哈希模块

## 用途与阶段边界

本目录实现阶段2：读取阶段1已经导出的连续图文特征，拟合共享二值编码器，再调用公共汉明评分器。原网络、损失和连续特征不参与反向传播。JFSE、MDVAE、DePro-ML、PuXIM-ML共用这些代码，各方法/数据集/折/码长分别拟合参数；同一组图文始终共享参数。

阶段1仍由各论文入口训练，并通过 tools.experiments.continuous.run_existing
生成审核清单与连续结果。阶段2要求这些结果完整，且输入签名一致。新增模型只需满足相同特征与清单格式，无需复制哈希实现。

## 文件职责

| 文件              | 职责                                              |
|-----------------|-------------------------------------------------|
| features.py     | 复用阶段1NPZ/NPY读取、样本编号对齐、L2归一化；只提取固定train行；二值打包与诊断 |
| bihalf.py       | 原始Bi-half梯度、共享线性头拟合、固定阈值推理、参数保存/重载              |
| spectral.py     | 共享PCA坐标、训练区间、谱函数选择、参数保存/重载                      |
| itq.py          | 共享PCA-ITQ，沿用CLIP基线的旋转初始化与优化；有效秩检查               |
| agh.py          | 一层AGH，训练集K-means锚点、归一化锚图、样本外谱映射                 |
| run.py          | 单个/多个模型、数据集、折、码长编排；来源检查、编码及公共评价                 |
| summarize.py    | 按指定模型、数据集、候选及码长核验逐查询产物并生成三折均值；默认ITQ；兼容新旧目录与显式结果清单，先种子后折汇总       |
| test_summary.py | 汇总均值、缺失/重复实验和空指标语义检查                            |
| test_itq_agh.py | 旧ITQ数值对照、AGH稠密图参考、保存重载、公共评分及新候选汇总               |
| SOURCES.json    | 上游源码固定提交、URL、SHA-256与验证边界                       |

## 四个候选的明确约定

**Bi-half**：共享带偏置线性层，训练批次按每bit排序生成半正半负码；损失保持原连续余弦关系，自定义梯度为 upstream_gradient +
6*(U-B)/B.numel()。默认SGD，100轮、batch32、lr=1e-4、momentum=0.9、weight_decay=5e-4，每60轮学习率乘0.1。每轮步数为ceil(2*
训练对数/batch)。固定末轮，不按最终查询选择轮次。

图内、文内、跨模态配对比例固定II:TT:IT=1:1:2，训练样本有放回抽取；batch必须为8的倍数。此混合模态采样是本项目适配。推理只使用已保存W/c和零阈值，不进行测试批内排序。

**SH**
：堆叠训练图文，以协方差PCA建立坐标，按各轴训练min/max构建区间，按平方频率选择非平凡单轴谱函数。高频函数支持bit超过输入维数。零方差方向剔除；没有有效方差时报错。PCA特征向量最大绝对值分量固定为正；同值谱函数按轴/频率顺序。中心化与原MATLAB投影/区间一起平移等价；未白化。记录查询/库超出训练区间的比例，不用测试范围重拟合。

**ITQ（PCA-ITQ）**：训练图文堆叠后共享中心化与PCA，再交替更新二值码和正交旋转，默认50次更新、seed2024。与现有CLIP基线一致，使用RandomState/QR随机正交初始化；作者代码用SVD初始化且
`0:n_iter`执行51次更新，本模块明确执行50次。无白化。码长不能超过输入维度或训练特征有效秩，不补零或改用随机投影。MDVAE的64维表示只覆盖8/16/32/64
bit；请求128 bit会在计划的unsupported中记录，并在执行前拒绝该批次，需拆分运行。有效秩不足在拟合时报错，保留failure.json。

**AGH（1-AGH）**
：对应作者一层版本，不包含2-AGH的分层阈值扩展。训练图文共享K-means锚点，默认300个锚点、2个近邻，与作者demo一致；20次Lloyd迭代、固定seed2024及随机训练点初始化是本项目选择。带宽为训练点到第s近锚点距离的均值。构建行归一化高斯亲和矩阵Z及锚点度Λ，分解Λ⁻¹ᐟ²ZᵀZΛ⁻¹ᐟ²，保存样本外映射Λ⁻¹ᐟ²VΣ⁻¹ᐟ²。沿用作者排除特征值>
=0.999的规则，另排除<
=1e-12的数值零；不足请求码长时报错。无需PCA，码长可超过输入维度，但小于锚点数且受有效非平凡谱方向数限制。距离分块计算，不构造全量样本×样本图；Z为NumPy稠密数组，内存随训练向量数×锚点数增长。

共同约定：输入沿用阶段1逐向量L2归一化；使用float64计算固定推理映射；值>=0编码+1，否则-1。无标签监督，无连续重排。SH、AGH的>
=0规则与MATLAB严格>0只在恰好零点时不同，作为本项目统一零值规则显式记录。重复特征值下的谱基可随数值后端变化，跨环境复核优先使用保存参数。两个新增模块仅使用NumPy，无新增依赖。

原始算法与适配来源见SOURCES.json。Bi-half核对作者Python实现；SH核对固定提交的MATLAB源码镜像及其公式，作者下载站被拦截，尚未执行MATLAB/Octave对照，不能称为作者程序端到端等价复现。

ITQ核对[作者发布包](https://slazebni.cs.illinois.edu/research/smallcode.zip)
中的compressITQ.m与ITQ.m，复用仓库现有CLIP基线的算法配置；AGH核对[作者仓库](https://github.com/ColumbiaDVMM/Anchor-Graph-Hashing)
固定提交的一层训练、测试与demo。两者属于共享图文的后处理适配，没有运行MATLAB/Octave或复现原论文数据集结果。

## 输入契约

清单为已完成阶段1审核产生的manifest.json，包含complete=true与jobs。每个job提供method、dataset、fold、seed、source、splits、feature_dimension、training_sha256和feature_sha256。

source接受两种格式：

-
NPZ：query_rows/gallery_rows，以及对应的query_image_embeddings、query_text_embeddings、gallery_image_embeddings、gallery_text_embeddings。历史二值字段忽略。
- NPY目录：rows.npy（或row_indices.npy）、image.npy、text.npy，覆盖固定eligible集合。

训练图文从gallery按固定train编号读取；查询与图库严格按原索引对齐。没有独立train特征文件也能接入。原始图像、文本和模型环境不需要重复加载。

stage1-results默认是manifest所在目录，按“方法_数据集_foldN/results.json”定位连续结果，绑定当时的特征、标签、类别和折文件SHA-256。路径迁移时应重新建立可审计清单，不能跳过核验。

## 运行方式

从仓库根目录执行。使用 `torch221`：Python 3.12.16、NumPy 1.26.4、PyTorch 2.2.1+cu121（CUDA 运行库 12.1），先执行 `conda activate torch221`。通过 `--device` 选择 GPU 0、GPU 1 或 CPU；设备编号按当前进程可见设备解释。

下面先生成2方法×2候选×1折×1码长的少量验证计划，不启动拟合：

~~~bash
python -B -m tools.experiments.posthoc.run \
  --manifest ~/codes/ZS-CMR/runs/continuous_stage1_20261116/results_gpu/manifest.json \
  --methods JFSE MDVAE --datasets mirflickr --folds 1 \
  --encoders bihalf sh --bits 32 \
  --pilot --fit-limit 512 --epochs 5 --device cuda:1 \
  --output runs/posthoc_plan_new
~~~

确认参数后，对另一个不存在的输出目录运行相同命令，并加--execute。输出目录必须新建；不覆盖已有结果，也不自动清理失败输出。

- 单模型：--methods JFSE；多模型：--methods JFSE MDVAE DePro-ML PuXIM-ML。
- 多折、多码长：--folds 1 2 3 --bits 8 16 32 64 128。
- --fit-limit只能搭配--pilot；从固定train中按seed2024取子集，保存实际编号，不修改原三折文件。
- 完整拟合去掉--fit-limit，默认读取5000训练对；Bi-half默认100轮。扩大实验规模前按项目授权和预算执行。
- pilot结果用于运行与初步效果检查，独立标记，不作为三折正式结果或自动选型依据。

### ITQ与AGH的后续比较

当前运行和汇总默认采用 `itq`。历史 Bi-half/SH/AGH 候选保留，使用时显式指定 `--encoders` 并另存结果。
。下面是新批次的计划示例（路径沿用既有阶段1约定，实际运行前仍需核对服务器输入）：

~~~bash
python -B -m tools.experiments.posthoc.run \
  --manifest runs/continuous_stage1_20261116/results_gpu/manifest.json \
  --methods MDVAE --datasets nuswide coco2017 mirflickr --folds 1 2 3 \
  --encoders itq agh --bits 8 16 32 64 \
  --itq-iterations 50 --agh-anchors 300 --agh-neighbors 2 --agh-iterations 20 \
  --seed 2024 --device cuda:1 --output runs/posthoc_itq_agh_plan/MDVAE
~~~

此命令只生成计划。正式执行时使用新的输出路径并加`--execute`。JFSE、DePro-ML、PuXIM-ML可按各自特征维度请求至128 bit；MDVAE的AGH
128 bit单独运行，避免与ITQ的不支持组合混在同一批次。不通过最终查询选择参数。正式拟合仍只用每折5000个纯已见训练对，图文堆叠成10000条向量；所有查询与候选只做编码和计分。

也可直接导入公共类；输入须为同一对齐空间的等形状训练图文矩阵，调用方负责与阶段1一致的L2归一化及训练名单隔离：

~~~python
from tools.experiments.posthoc.itq import ITQHash
from tools.experiments.posthoc.agh import AnchorGraphHash

encoder = ITQHash(bits=32, iterations=50, seed=2024)
# 或 AnchorGraphHash(bits=32, anchors=300, neighbors=2, iterations=20, seed=2024)
encoder.fit(train_image, train_text)
image_codes = encoder.encode(query_image)
text_codes = encoder.encode(gallery_text)
encoder.save('encoder.npz')
~~~

## 输出与评分

批次目录保存plan.json、results.json、summary.csv，异常时另存failure.json。每组独立目录保存encoder.npz、fit_rows.npy、fit_history.json、codes_packed.npz、双向逐查询评分与results.json。参数文件使用普通数值NPZ，加载禁用pickle。

二值码按little
bitorder打包；文件含bits及查询/库编号。评价阶段在内存中使用严格-1/+1码，调用evaluation.metrics.hashing.evaluate_direction_v11，沿用精确并列期望。summary.csv按已见、未见、纯未见、混合顺序保存双向mAP@ALL及辅助指标；当前记录逐折，不把不完整折数冒充三折均值。

结果记录来源、指南、评分和模块代码SHA，训练耗时、编码耗时、参数/码文件字节数、位熵、恒定位、重复或互补位、码碰撞和图文配对汉明距离。evaluation_wall_seconds包含相关性计算和指标汇总，不作为纯检索速度比较。

所有来源在使用前后检查签名；不写回原权重、特征、日志或工作簿。正式工作簿是否纳入新结果另按用户指示。

四模型完整批次按模型分别保存90组时，可运行以下汇总入口。它要求三数据集、三折、两候选、8/16/32/64/128bit全部齐全，并逐项核验固定5000训练对、Bi-half100轮及原始逐查询评分。均值按三折等权计算，保留未舍入的0—1数值；展示时再转为百分数。

~~~bash
python -B -m tools.experiments.posthoc.summarize \
  --batch runs/posthoc_full_20261116T174448 \
  --output runs/posthoc_full_20261116T174448/summary
~~~

输出results.json、metrics.csv、diagnostics.json及validation.json。全量逐折结果与三折均值分开保存，空指标保留为空，不转换为0。批次下须有JFSE、MDVAE、DePro-ML、PuXIM-ML四个子目录，且各自results.json完整；输出目录须不存在。

新候选可通过`--methods`、`--datasets`、`--encoders`和`--bits`指定汇总矩阵，批次内仍按方法建立子目录。例如MDVAE两候选四个码长对应72组结果和24组三折均值：

~~~bash
python -B -m tools.experiments.posthoc.summarize \
  --batch runs/posthoc_itq_agh_full --methods MDVAE \
  --datasets nuswide coco2017 mirflickr --encoders itq agh --bits 8 16 32 64 \
  --output runs/posthoc_itq_agh_full/summary_mdvae
~~~

只有实际包含的三折全部齐全才生成均值；四候选使用同一评分器和CSV字段，可按method/dataset/bits/direction/scope比较。汇总核验沿用正式seed2024、5000训练对约束。新参数与来源保存在每组fit_config、encoder.npz和fit_history.json中；连续指标仍来自关联的stage1_provenance.continuous_result。

暂停后的批次可加`--allow-partial`核验已完成记录。该模式只对齐全的三折生成均值，一折或两折结果保留在逐折记录中；
`results.json`中的`complete`表示360组矩阵是否齐全，`verified`表示已收录记录通过核验。`validation.json`的`complete`
表示此次核验完成，`full_matrix_complete`单独记录完整矩阵状态。该入口不启动训练，也不恢复暂停进程。

暂停时可加`--allow-partial`
，只核验各目录已经完成的记录；仅对三折齐全的组合生成均值。此时results.json的complete仍按360组是否齐全设置，verified表示当前快照已核验。未齐三折的组合只保留逐折结果，表格显示“待完成”，不以已有一折或两折替代三折均值。该命令不启动训练或恢复暂停进程。

## 本地验证

~~~bash
~~~

Bi-half/SH合成检查覆盖64/512/1024维输入生成128bit；新增ITQ/AGH检查覆盖量化目标、稠密图谱参考、确定性、参数重载、有效秩限制、公共评分器接入及自定义候选三折汇总。2026-11-17三个posthoc测试模块共19项通过，均为本地CPU合成检查；未启动新候选的真实模型实验。


## 当前单实验与批量结果的汇总

`--batch` 可指向旧的按模型分组目录，也可指向 `batch_rerun` 的输出根目录；汇总器递归识别阶段2叶子结果，不把阶段1、PQ/ADC 或汇总容器当作一次实验。也可提供 `--manifest`，其 JSON 为 `{"results": ["单实验/itq", "另一个实验/itq"]}`，相对路径相对于清单文件。

```bash
python -m tools.experiments.posthoc.summarize \
  --batch /path/to/experiment-results --methods MDVAE --datasets mirflickr \
  --encoders itq --bits 8 16 32 64 --seeds 2024 --output /path/to/new-summary
```

`--seeds` 指阶段1训练种子；量化拟合种子仍在逐次结果中保存。默认要求指定范围的每个码长具备三折和全部预定种子，先在折内对种子等权平均，再对三折等权平均。`--allow-partial` 仅输出已经齐全组合的三折均值；缺折、缺种子的组合保留逐次结果，不生成伪三折均值。单种子标准差为 null。MDVAE 的64维输出需显式选择适用码长；原批量脚本的码长过滤保持不变。
