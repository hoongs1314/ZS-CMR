# TZSHML 依赖与运行

复用公共 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、NumPy 1.26.4、SciPy 1.12.0。基础环境见[公共初始化](../../../docs/configuration/runtime_setup.md)。当前训练与评价均使用 PyTorch，支持 `--device cpu` 或 `--device cuda:0`。

当前 `run_fixed_fold.py` 调用 `torch_solver.py`，训练求解、聚类、标签恢复及编码均使用 PyTorch；NumPy/SciPy 保留核预处理、数据和 NPZ 保存加载。`tzshml.py` 保留数值参考和参数/文件IO。设置 `ZS_CMR_GLOVE_VECTORS`，必要时设置 `ZS_CMR_ATTRIBUTE_ALIASES_*`，再执行 `python -m tools.runtime.prepare attributes --datasets nuswide coco2017 mirflickr --execute`。

```bash
conda activate torch221
source config/env.sh
python methods/papers/TZSHML/run_experiment.py --mode train --dataset mirflickr --fold 1 --device cuda:0
```

迁移的小规模数值、梯度与序列化验证入口为 `python tools/validation/validate_pytorch_ports.py`。此验证不包含正式三折训练或论文指标复现。
