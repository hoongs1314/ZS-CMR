# MDVAE 依赖与运行

以下命令从仓库根目录执行，适用 Linux x86_64。复用公共 `torch221` 环境：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础环境安装与 CUDA 说明见[公共初始化](../../../docs/configuration/runtime_setup.md)。以下附加依赖按方法需要安装，尚未在新环境完成本方法验收。

```bash
conda activate torch221
python -m pip install numpy==1.26.4 scipy==1.12.0 scikit-learn==1.4.2 matplotlib==3.8.4 tqdm==4.66.5 pyyaml==6.0.2 six==1.16.0 joblib==1.4.2
python -m pip install transformers==4.40.2 torch-kmeans==0.2.0 Pillow==11.3.0 ftfy==6.3.1 regex==2026.8.31 --index-url https://pypi.org/simple
```

准备共享数据见 [公共初始化](../../../docs/configuration/runtime_setup.md)。

```bash
source config/env.sh
python methods/papers/MDVAE/run_experiment.py --mode train --dataset mirflickr --fold 1
```

## 可选 CLIP L/14 全局特征提取

`extract_features.py` 复用仓库 `MSIH/feature_prep/vendor_clip` 和预处理，不引入新依赖；使用上述环境的
PyTorch、NumPy、Pillow、ftfy、regex。无需升级 Transformers 或改动原 MDVAE 环境锁定文件。

权重须自行准备或另行授权下载：官方 [ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt)
。提取前按官方 SHA-256 验证；B/16 和 L/14 严格区分。命令见 README_GZSL.md。实际提取所需显存和完整依赖导入尚待目标环境核验。
