# PuXIM-ML 冻结 ITQ 旋转后接 PQ

独立入口，不修改 `tools.experiments.posthoc`、PuXIM-ML、ITQ或公共评分模块。

首轮固定配置：三个数据集、固定三折，复用各折32 bit ITQ对应的32维连续投影；4个子空间，每个256个码字，最终每候选32 bit；seed2024，K-means最多50轮，单次初始化。每折5000对纯已见训练图文联合拟合一套共享PQ码本。原网络和ITQ均冻结。

用户已明确允许非汉明距离。本变体在指南1.1.3的数据、索引、相关性、指标与并列规则上，增加PQ全库ADC平方欧氏检索。保留每个查询完整候选库排名的mAP@ALL、P@50、历史mAP@50，四种主口径及补充口径。精确相同的float64距离使用公共tie-aware期望公式。输入已按阶段1进行L2归一化，投影后不额外归一化。

代码可运行于已有Python3.10 / NumPy1.26.4 / sklearn1.4.2 / torch2.2.1+cu118环境。只使用物理GPU1；CPU负责码本拟合和距离查表，GPU1负责排序和评分。输出预计远低于1GiB，每组执行前保留2GiB磁盘余量，不保存全量距离矩阵。

从仓库根目录运行：

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/gmn/miniconda3/envs/mdvae_torch221/bin/python -B -u -m tools.experiments.pq.run --itq-root /home/gmn/codes/ZS-CMR/runs/posthoc_itq_agh_full_20261117/PuXIM-ML --output /home/gmn/codes/ZS-CMR/runs/puxim_itq_pq_20261117/results --datasets mirflickr coco2017 nuswide --folds 1 2 3 --itq-dimension 32 --subspaces 4 --iterations 50 --seed 2024 --device cuda:1
```

参数、码本、候选编码、查询投影、逐查询指标、来源签名及三种方案的指标保存在新输出目录。结果中的`bits`为PQ存储位数，`itq_dimension`为旋转后的连续维度，两者分别记录。本次是固定配置效果测试，不根据最终查询成绩调参。原连续及ITQ对照读取同折既有已完成结果，不修改历史文件。

测试：`python -B -m unittest tools.quantization.test_pq tools.experiments.pq.test_evaluate -v`。包括ADC与显式重构等价、文件重载、ITQ连续投影一致、精确并列与候选顺序不变性。

## 完整码长评价

`python -B -m tools.experiments.pq.full_eval --itq-root <旧ITQ结果目录> --reuse32 <已完成32bit结果目录> --output <新目录>` 验证并复用32bit的9组结果，追加8/16/64/128bit各9组，共45组。各配置保持ITQ投影维度等于PQ编码位数、每子码本256个码字、子空间数等于位数除以8；其余拟合与评价条件不变。不同位数表示相同存储预算下的完整处理流程比较，投影维度也随位数改变。复用前核对输入文件签名、逐查询结果与参数文件；输出保存Git提交和每组来源目录。汇总中的comparison_bits用于区分各码长下的连续参照，不能把重复的连续参照再次平均成更多重复实验。