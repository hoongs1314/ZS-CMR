# TZSHML 依赖与运行

以下命令从仓库根目录执行，适用 Linux x86_64。复用公共 `torch221` 环境：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础环境安装与 CUDA 说明见[公共初始化](../../../docs/configuration/runtime_setup.md)。以下附加依赖按方法需要安装，尚未在新环境完成本方法验收。

```bash
conda activate torch221
python -m pip install numpy==1.26.4 scipy==1.12.0 scikit-learn==1.4.2 matplotlib==3.8.4 tqdm==4.66.5 pyyaml==6.0.2 six==1.16.0 joblib==1.4.2
python -m pip install transformers==4.40.2 torch-kmeans==0.2.0 Pillow==11.3.0 ftfy==6.3.1 regex==2026.8.31 --index-url https://pypi.org/simple
```

核心求解使用 NumPy/SciPy，公共评价使用 PyTorch。设置 ZS_CMR_GLOVE_VECTORS 为实际词向量文件路径；缺词时设置各数据集的
ZS_CMR_ATTRIBUTE_ALIASES_* 为类别词映射 JSON。

```bash
source config/env.sh
python -m tools.runtime.prepare attributes --datasets nuswide coco2017 mirflickr --execute
```

属性输出为 attributes/{dataset}.npz。求解时指定 --device cpu。

准备共享数据见 [公共初始化](../../../docs/configuration/runtime_setup.md)。

```bash
source config/env.sh
python methods/papers/TZSHML/run_experiment.py --mode train --dataset mirflickr --fold 1 --device cpu
```
