# JFSE GPU 运行准备

日期：2026-11-06。入口：`/home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/run_gzsl.py`。

## 配置与使用

- 环境：`jfse_tf215_gpu`，Python 3.10、TensorFlow 2.15.1、tf_slim 1.1.0、CUDA 12.2、cuDNN 8.9.4。
- 设备：默认 `--device gpu:0`，物理 GPU 0，RTX 4090；按需分配显存。
- GPU UUID：`GPU-95640ebe-2d4b-105b-4275-41a361cd2233`。启动时核对 PCI 地址，运行记录保存 UUID。
- 不设置 `CUDA_VISIBLE_DEVICES`，只启用一张卡；`--device cpu` 可显式使用 CPU。
- 网络、未见类分支、损失权重、固定三折和特征保持不变。关闭 TF32，保留 float32 精度。

```bash
conda activate jfse_tf215_gpu
cd /home/gmn/codes/ZS-CMR/Code_JFSE
python -B check_gpu.py
python -B run_gzsl.py --mode check --device gpu:0 --fold 1 \
  --data /home/gmn/datasets/processed/coco2017_zscmr_clip_global_v1 \
  --semantics /home/gmn/datasets/processed/coco2017_zscmr_class_semantics_v1
```

`--mode check` 只核对数据入口，GPU 运算由 `check_gpu.py` 核验。训练仍需后续显式执行 `--mode train`；`--mode smoke`
也会更新参数，本轮不执行。

## 兼容改动

`tf_compat.py` 在 TF2 环境使用 `tensorflow.compat.v1`、`disable_v2_behavior()` 与独立 `tf_slim`；旧 TF1 CPU 环境仍导入
`tf.contrib.slim`。相关模块统一使用兼容接口，`train.py` 的类和函数 AST 与改动前相同。`runtime.py` 统一会话设备配置和 GPU
身份核对；`run_gzsl.py` 显式将模型及优化器放到 GPU 0，并记录设备与 TensorFlow 版本。原 demo 移除了可见设备环境变量设置，采用相同设备配置。

原 `jfse_tf115` 和共享 PyTorch 环境未修改，服务器驱动未升级。GPU 环境独立安装；从零创建命令在 `README_GZSL.md`。本次安装使用清华
PyPI 镜像获取固定版本，锁定版本见 `environment.gpu.explicit.txt`、`requirements.gpu.lock.txt`。

## 核验范围

核验记录位于 `/home/gmn/logs/ZSCMR/jfse_gpu_20261106/gpu_validation.json`，完整输出在同目录 `gpu_check.log`。

上述检查已通过：Python 3.10.22、TensorFlow 2.15.1；矩阵运算日志明确显示 `/device:GPU:0`，自检 PID 只映射到物理 GPU 0 UUID，约占
398 MiB（仅为小矩阵自检，不是训练显存）。两种类别配置的参数分组均为 D=8、G=8、R=8、M=6，所有检查的梯度连接存在。

初次探测发现 TF 会话设备描述接口差异，已修正；带全量性能追踪的探测还初始化了 GPU 1 上下文，随后已移除追踪并通过会话
`visible_device_list='0'` 限定 GPU 0（物理编号 0 仍为 0）。最终自检仅 GPU 0，早先探测进程均已退出。未在 GPU 1 执行 JFSE
模型或训练。

1. 依赖一致性检查、模块导入和源文件语法。
2. 在 GPU 0 执行 2×2 矩阵乘法，检查数值和运算实际放置位置；核对进程 PID 只出现在该卡 UUID 上。
3. 分别构建 21 类、80 类 JFSE 零样本模型及四个优化器；检查 D/G/R/M 参数梯度与未见类三项损失的梯度连接。

模型构图只建立计算定义。**没有执行 JFSE 模型前向、模型变量初始化、优化器更新、伪特征生成或训练。**
真实批次损失与梯度的数值、显存峰值和训练耗时仍需后续实验验证。旧 CPU 烟雾结果对应此前已见类路径。

代码改动前备份、SHA-256 清单与补丁保存在同一日志目录。GPU 环境的安装与本次设备运算不影响固定三折或已有特征文件。

## 官方接口依据

- [TensorFlow 2.15 CUDA 12.2 与 pip CUDA 依赖说明](https://blog.tensorflow.org/2023/11/whats-new-in-tensorflow-2-15.html)
- [TF1 兼容模式](https://www.tensorflow.org/api_docs/python/tf/compat/v1/disable_v2_behavior)
- [TF-Slim 官方仓库](https://github.com/google-research/tf-slim)
