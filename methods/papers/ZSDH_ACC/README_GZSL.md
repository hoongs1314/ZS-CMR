# ZSDH-ACC：固定三折 COCO/NUS-WIDE 适配

> 当前执行路径：单实验 `run_experiment.py` 已切换到 PyTorch，环境与当前命令见 [ENVIRONMENT.md](ENVIRONMENT.md)。本文下方旧 TensorFlow/Octave/NumPy 运行说明保留为迁移前参考，不作为当前安装或启动步骤。原作者源码保持可审计。
> 迁移保留数学目标及更新顺序；框架随机数、SVD/eigendecomposition 与浮点舍入存在差异，JFSE 的 PyTorch Adam 与 TF1 Adam epsilon/bias correction 实现也存在细节差异。数学小样本对照通过后仍须进行正式训练有效性检查。TZSHML 非默认缺标签恢复使用谱分解解 Sylvester 方程并检查残差；当前固定 missing_rate=0。

作者仓库：<https://github.com/Kailingyong/ZSDH_ACC>，提交 `13b6d6c6df562226f422f82226d3b620670aae8e`。`utils/ZSDH_ACC.m`
及作者原有文件保持原样；新增 `run_gzsl.m`。

## 环境

已配置独立 Conda 环境 `zsdh_octave`，GNU Octave 9.4.0。服务器未发现可用 MATLAB；本次以 Octave 实际验证作者求解器，未将
Python 重写冒充作者实现。

```bash
conda create -n zsdh_octave --override-channels -c conda-forge -y octave=9.4.0
conda activate zsdh_octave
octave-cli --quiet --eval "disp(version)"
```

必须激活环境，或使用 `conda run -n zsdh_octave`；直接调用未激活环境中的 octave-cli 可能找不到标准库。版本锁定见
`environment.explicit.txt`。

## 数据与适配

输入是 `processed/{dataset}_clip_global/dataset.mat` 和 `processed/{dataset}_class_semantics/class_semantics.mat`，其中
dataset 为 `coco2017` 或 `nuswide`。

数据使用冻结 CLIP ViT-B/16 全局 512 维图文特征；类别属性是同一模型的类别名称文本向量，区别于作者原始属性。核心求解器原生通过平均正标签类别向量形成样本属性，保留这项多标签机制。

作者 demo 的 LabelMe 随机类别分组和 `max(label)` 单类别分流由固定三折完整多标签替代。所有核化和中心化只拟合本折 5000
个纯已见训练样本；核中心数量保持 300，RBF 公式与作者 `Kernelize.m` 相同，随机无放回选中心使用 `randperm`
，避免额外统计工具箱依赖。保留作者参数及离散求解器。

图库中的训练样本使用作者离散优化的 B；其余样本使用相应模态的投影编码，保持作者 demo 的非对称规则。零值按作者 `>0`
规则归入负码，统一以 ±1 导出。所有输出包含原始全局行号。

## 检查与最小验证

```bash
conda activate zsdh_octave
cd ~/codes/ZS-CMR/ZSDH_ACC
octave-cli --quiet --eval "run_gzsl('~/datasets/processed/coco2017_clip_global/dataset.mat','~/datasets/processed/coco2017_class_semantics/class_semantics.mat',1,16,'check','');"

mkdir -p outputs
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 octave-cli --quiet --eval "run_gzsl('~/datasets/processed/coco2017_clip_global/dataset.mat','~/datasets/processed/coco2017_class_semantics/class_semantics.mat',1,16,'smoke','outputs/my_smoke.mat');"
```

参数顺序为数据、类别语义、fold、bits、mode、输出路径、可选迭代数。`smoke` 只用固定训练索引的前 320 条、一次求解迭代、8 个查询和
64 个图库样本。`train` 使用完整本折数据，默认十次迭代；本次没有启动该完整运行。输出文件不能预先存在。

NUS-WIDE 把路径中的 `coco2017` 换成 `nuswide`。三折分别传 1、2、3。运行结束后使用公共评价器：

```bash
conda activate torch221
python -B ~/codes/ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py \
  --codes ~/codes/ZS-CMR/methods/papers/ZSDH_ACC/outputs/my_smoke.mat \
  --splits ~/datasets/processed/coco2017_splits --fold 1 --smoke \
  --output ~/codes/ZS-CMR/methods/papers/ZSDH_ACC/outputs/my_smoke_metrics.json
```

完整数据评价去掉 `--smoke`。统一库 MAP@50 的分母与语义分组见 `data_access/legacy/README.md`（历史口径；当前正式评价以统一指南为准）；作者
`map_rank1.m` 保留供原协议对照，不将两者数值混填。
