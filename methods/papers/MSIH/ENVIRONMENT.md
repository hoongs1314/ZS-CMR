# MSIH 依赖与运行

以下命令从仓库根目录执行，适用 Linux x86_64。复用公共 `torch221` 环境：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础环境安装与 CUDA 说明见[公共初始化](../../../docs/configuration/runtime_setup.md)。以下附加依赖按方法需要安装，尚未在新环境完成本方法验收。

```bash
conda activate torch221
python -m pip install numpy==1.26.4 scipy==1.12.0 scikit-learn==1.4.2 matplotlib==3.8.4 tqdm==4.66.5 pyyaml==6.0.2 six==1.16.0 joblib==1.4.2
python -m pip install transformers==4.40.2 torch-kmeans==0.2.0 Pillow==11.3.0 ftfy==6.3.1 regex==2026.8.31 --index-url https://pypi.org/simple
```

当前训练实现需要 CUDA；设备使用 --device cuda:N 或 ZS_CMR_DEVICE 指定。

准备共享数据见 [公共初始化](../../../docs/configuration/runtime_setup.md)。

```bash
source config/env.sh
python methods/papers/MSIH/run_experiment.py --mode train --dataset mirflickr --fold 1
```


`run_experiment.py --mode train` 先训练并保存模型和二值码，再调用公共评价入口。正式结果位于本次输出的 `evaluation/results.json`，包括双向 mAP@ALL、P@50、mAP@50、四种语义口径及精确并列期望。32 bit 另生成 `evaluation/supplement/` 的指南 4.2 补充评价，需要提前准备公共检查名单。

底层 `main_gzsl.py` 保存的 `training/metrics.json` 保留旧 top-50 行号并列诊断，不用于正式汇总；如直接调用底层训练脚本，须单独用 `python -m tools.runtime.evaluate_hash --method MSIH ...` 对 `hash_codes.npz` 生成正式结果。标准单实验入口已经自动串联此步骤。
