# JFSE 依赖与运行

以下命令从仓库根目录执行，适用 Linux x86_64。

使用独立 TensorFlow 训练环境：

```bash
conda create -n zscmr-jfse -c conda-forge -y python=3.10 pip
conda activate zscmr-jfse
python -m pip install -r methods/papers/Code_JFSE/requirements.gpu.lock.txt
```

TensorFlow GPU 系统库配置见 [方法说明](README_GZSL.md)。评价使用 PyTorch
环境 `torch221`（Python 3.12.16、PyTorch 2.2.1+cu121）；版本见[公共初始化](../../../docs/configuration/runtime_setup.md)。在公共本机配置中将 ZS_CMR_EVAL_PYTHON 设置为该环境的 python
路径，路径可在激活对应环境后用 command -v python 取得。

准备共享数据见 [公共初始化](../../../docs/configuration/runtime_setup.md)。

```bash
source config/env.sh
python methods/papers/Code_JFSE/run_experiment.py --mode train --dataset mirflickr --fold 1
```
