# 公共后置哈希模块

## 用途与阶段边界

本目录实现阶段2：读取阶段1已经导出的连续图文特征，拟合共享二值编码器，再调用公共汉明评分器。原网络、损失和连续特征不参与反向传播。JFSE、MDVAE、DePro-ML、PuXIM-ML共用这些代码，各方法/数据集/折/码长分别拟合参数；同一组图文始终共享参数。

阶段1仍由各论文入口训练，并通过 tools.experiments.continuous.run_existing 生成审核清单与连续结果。阶段2要求这些结果完整，且输入签名一致。新增模型只需满足相同特征与清单格式，无需复制哈希实现。

## 文件职责

| 文件 | 职责 |
|---|---|
| features.py | 复用阶段1NPZ/NPY读取、样本编号对齐、L2归一化；只提取固定train行；二值打包与诊断 |
| bihalf.py | 原始Bi-half梯度、共享线性头拟合、固定阈值推理、参数保存/重载 |
| spectral.py | 共享PCA坐标、训练区间、谱函数选择、参数保存/重载 |
| run.py | 单个/多个模型、数据集、折、码长编排；来源检查、编码及公共评价 |
| summarize.py | 核验360组完整矩阵、逐查询指标、训练索引和文件签名，生成120组三折均值 |
| test_summary.py | 汇总均值、缺失/重复实验和空指标语义检查 |
| test_posthoc.py | 梯度/公式、样本隔离、格式、保存与批量一致性测试 |
| SOURCES.json | 上游源码固定提交、URL、SHA-256与验证边界 |

## 两个候选的明确约定

**Bi-half**：共享带偏置线性层，训练批次按每bit排序生成半正半负码；损失保持原连续余弦关系，自定义梯度为 upstream_gradient + 6*(U-B)/B.numel()。默认SGD，100轮、batch32、lr=1e-4、momentum=0.9、weight_decay=5e-4，每60轮学习率乘0.1。每轮步数为ceil(2*训练对数/batch)。固定末轮，不按最终查询选择轮次。

图内、文内、跨模态配对比例固定II:TT:IT=1:1:2，训练样本有放回抽取；batch必须为8的倍数。此混合模态采样是本项目适配。推理只使用已保存W/c和零阈值，不进行测试批内排序。

**SH**：堆叠训练图文，以协方差PCA建立坐标，按各轴训练min/max构建区间，按平方频率选择非平凡单轴谱函数。高频函数支持bit超过输入维数。零方差方向剔除；没有有效方差时报错。PCA特征向量最大绝对值分量固定为正；同值谱函数按轴/频率顺序。中心化与原MATLAB投影/区间一起平移等价；未白化。记录查询/库超出训练区间的比例，不用测试范围重拟合。

共同约定：输入沿用阶段1逐向量L2归一化；使用float64计算固定推理映射；值>=0编码+1，否则-1。无标签监督，无连续重排。SH的>=0规则与MATLAB严格>0只在恰好零点时不同，作为本项目统一零值规则显式记录。重复特征值下的PCA基可随数值后端变化，跨环境复核优先使用保存参数。

原始算法与适配来源见SOURCES.json。Bi-half核对作者Python实现；SH核对固定提交的MATLAB源码镜像及其公式，作者下载站被拦截，尚未执行MATLAB/Octave对照，不能称为作者程序端到端等价复现。

## 输入契约

清单为已完成阶段1审核产生的manifest.json，包含complete=true与jobs。每个job提供method、dataset、fold、seed、source、splits、feature_dimension、training_sha256和feature_sha256。

source接受两种格式：

- NPZ：query_rows/gallery_rows，以及对应的query_image_embeddings、query_text_embeddings、gallery_image_embeddings、gallery_text_embeddings。历史二值字段忽略。
- NPY目录：rows.npy（或row_indices.npy）、image.npy、text.npy，覆盖固定eligible集合。

训练图文从gallery按固定train编号读取；查询与图库严格按原索引对齐。没有独立train特征文件也能接入。原始图像、文本和模型环境不需要重复加载。

stage1-results默认是manifest所在目录，按“方法_数据集_foldN/results.json”定位连续结果，绑定当时的特征、标签、类别和折文件SHA-256。路径迁移时应重新建立可审计清单，不能跳过核验。

## 运行方式

从仓库根目录执行。依赖现有NumPy和PyTorch，无新增包；服务器可用mdvae_torch221环境。物理GPU1为允许设备，也支持CPU；禁止CUDA_VISIBLE_DEVICES重映射。

下面先生成2方法×2候选×1折×1码长的少量验证计划，不启动拟合：

~~~bash
python -B -m tools.experiments.posthoc.run \
  --manifest /home/gmn/codes/ZS-CMR/runs/continuous_stage1_20261116/results_gpu/manifest.json \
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

## 输出与评分

批次目录保存plan.json、results.json、summary.csv，异常时另存failure.json。每组独立目录保存encoder.npz、fit_rows.npy、fit_history.json、codes_packed.npz、双向逐查询评分与results.json。参数文件使用普通数值NPZ，加载禁用pickle。

二值码按little bitorder打包；文件含bits及查询/库编号。评价阶段在内存中使用严格-1/+1码，调用evaluation.metrics.hashing.evaluate_direction_v11，沿用精确并列期望。summary.csv按已见、未见、纯未见、混合顺序保存双向mAP@ALL及辅助指标；当前记录逐折，不把不完整折数冒充三折均值。

结果记录来源、指南、评分和模块代码SHA，训练耗时、编码耗时、参数/码文件字节数、位熵、恒定位、重复或互补位、码碰撞和图文配对汉明距离。evaluation_wall_seconds包含相关性计算和指标汇总，不作为纯检索速度比较。

所有来源在使用前后检查签名；不写回原权重、特征、日志或工作簿。正式工作簿是否纳入新结果另按用户指示。

四模型完整批次按模型分别保存90组时，可运行以下汇总入口。它要求三数据集、三折、两候选、8/16/32/64/128bit全部齐全，并逐项核验固定5000训练对、Bi-half100轮及原始逐查询评分。均值按三折等权计算，保留未舍入的0—1数值；展示时再转为百分数。

~~~bash
python -B -m tools.experiments.posthoc.summarize \
  --batch runs/posthoc_full_20261116T174448 \
  --output runs/posthoc_full_20261116T174448/summary
~~~

输出results.json、metrics.csv、diagnostics.json及validation.json。全量逐折结果与三折均值分开保存，空指标保留为空，不转换为0。批次下须有JFSE、MDVAE、DePro-ML、PuXIM-ML四个子目录，且各自results.json完整；输出目录须不存在。

暂停后的批次可加`--allow-partial`核验已完成记录。该模式只对齐全的三折生成均值，一折或两折结果保留在逐折记录中；`results.json`中的`complete`表示360组矩阵是否齐全，`verified`表示已收录记录通过核验。`validation.json`的`complete`表示此次核验完成，`full_matrix_complete`单独记录完整矩阵状态。该入口不启动训练，也不恢复暂停进程。

暂停时可加`--allow-partial`，只核验各目录已经完成的记录；仅对三折齐全的组合生成均值。此时results.json的complete仍按360组是否齐全设置，verified表示当前快照已核验。未齐三折的组合只保留逐折结果，表格显示“待完成”，不以已有一折或两折替代三折均值。该命令不启动训练或恢复暂停进程。

## 本地验证

~~~bash
python -B -m unittest tools.experiments.posthoc.test_posthoc -v
python -B -m unittest tools.experiments.posthoc.test_summary -v
python -B -m unittest discover -s evaluation/tests -v
~~~

合成检查覆盖64/512/1024维输入生成128bit；真实模型的效果仍须由对应运行结果判断。
