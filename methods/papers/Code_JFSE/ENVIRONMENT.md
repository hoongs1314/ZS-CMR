# JFSE 依赖与运行

复用公共 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、NumPy 1.26.4、SciPy 1.12.0。基础环境见[公共初始化](../../../docs/configuration/runtime_setup.md)。当前训练与评价均使用 PyTorch，支持 `--device cpu` 或 `--device cuda:0`。

当前单实验 adapter 调用 `run_gzsl_torch.py` / `torch_model.py`，保留第3.4节生成、回归、域对抗和 WGAN-GP 机制。`train.py`、`run_gzsl.py`、TF requirements/environment 文件仅作历史参考，不安装 TensorFlow。

```bash
conda activate torch221
source config/env.sh
python methods/papers/Code_JFSE/run_experiment.py --mode train --dataset mirflickr --fold 1 --device cuda:0
```

迁移的小规模数值、梯度与序列化验证入口为 `python tools/validation/validate_pytorch_ports.py`。此验证不包含正式三折训练或论文指标复现。
