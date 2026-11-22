# ZSDH_ACC 依赖与运行

复用公共 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、NumPy 1.26.4、SciPy 1.12.0。基础环境见[公共初始化](../../../docs/configuration/runtime_setup.md)。当前训练与评价均使用 PyTorch，支持 `--device cpu` 或 `--device cuda:0`。

当前 adapter 调用 `run_gzsl_torch.py` / `torch_solver.py`，双精度求解保留作者 W/t/Z/P 与 B1/B 坐标更新和训练库非对称编码；输出沿用 `codes.mat`。`.m` 与 Octave 环境文件仅作历史参考，不安装 Octave。

```bash
conda activate torch221
source config/env.sh
python methods/papers/ZSDH_ACC/run_experiment.py --mode train --dataset mirflickr --fold 1 --device cuda:0
```

迁移的小规模数值、梯度与序列化验证入口为 `python tools/validation/validate_pytorch_ports.py`。此验证不包含正式三折训练或论文指标复现。
