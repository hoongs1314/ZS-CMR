# ZSDH_ACC 依赖与运行

以下命令从仓库根目录执行，适用 Linux x86_64。


```bash
conda create -n zscmr-zsdh-acc -c conda-forge -y python=3.10 pip numpy=1.26.4 scipy=1.12.0 scikit-learn=1.4.2 matplotlib=3.8.4 tqdm=4.66.5 pyyaml=6.0.2 six=1.16.0 joblib=1.4.2
conda activate zscmr-zsdh-acc
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install transformers==4.40.2 torch-kmeans==0.2.0 Pillow==11.3.0 ftfy==6.3.1 regex==2026.8.31 --index-url https://pypi.org/simple
```

求解器需要 Octave：

```bash
conda install -n zscmr-zsdh-acc -c conda-forge octave
```

ZS_CMR_OCTAVE 默认为 octave，也可设为可执行文件路径。输入由公共 formats 阶段生成，运行指定 --device cpu。

准备共享数据见 [公共初始化](../../../docs/configuration/runtime_setup.md)。

```bash
source config/env.sh
python methods/papers/ZSDH_ACC/run_experiment.py --mode train --dataset mirflickr --fold 1 --device cpu
```
