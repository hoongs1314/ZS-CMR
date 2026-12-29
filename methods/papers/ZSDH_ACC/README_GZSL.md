# ZSDH-ACC：v1 图文检索适配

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
dataset 为 `coco2017`、`nuswide` 或 `mirflickr`。

数据使用冻结 CLIP ViT-B/16 全局 512 维图文特征；类别属性是同一模型的类别名称文本向量，区别于作者原始属性。核心求解器原生通过平均正标签类别向量形成样本属性，保留这项多标签机制。

作者 demo 的 LabelMe 随机类别分组和 `max(label)` 单类别分流由 v1 固定划分完整多标签替代。所有核化和中心化只拟合本折全部纯已见训练样本；核中心数量保持 300，RBF 公式与作者 `Kernelize.m` 相同，随机无放回选中心使用 `randperm`
，避免额外统计工具箱依赖。保留作者参数及离散求解器。

候选库保留训练样本。查询和候选库按拟合好的投影编码，并携带原始行号。v1 使用 PyTorch 公共入口，原 MATLAB 脚本保留作参考。

## 检查与最小验证

在仓库根目录执行计划检查。三个数据集各 3 折。

```bash
python -B methods/papers/ZSDH_ACC/run_experiment.py --mode plan --dataset coco2017 --fold 3 --bits 32
```
