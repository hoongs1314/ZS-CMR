# 公共初始化

本文件只维护源码获取、公共环境、配置与初始化顺序。数据来源及处理由[数据说明](datasets.md)
维护，论文改造由[方法对接](method_integration.md)和方法自身文档负责。

## 1. 获取源码

准备 Git、Conda，使用下文的 Python 3.12.16 / `torch221` 环境。将仓库地址替换为实际地址：

```bash
mkdir -p ~/codes
git clone "仓库实际克隆地址" ~/codes/ZS-CMR
cd ~/codes/ZS-CMR
```

已有源码直接进入目录。

## 2. 当前公共环境

服务器使用 Conda `26.9.4`，当前公共环境为 `torch221`（2026-11-22 已安装并验收）。

| 组件 | 当前版本 |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.2.1+cu121 |
| torchvision / torchaudio | 0.17.1+cu121 / 2.2.1+cu121 |
| NumPy | 1.26.4 |
| PyTorch CUDA 运行库 / cuDNN | 12.1 / 8.9.2 |
| NVIDIA 驱动 | 570.144 |
| 系统 CUDA Toolkit（nvcc） | 11.5.119 |
| GPU | RTX 3090 ×2，各 24GB |

现有服务器直接激活：

```bash
conda activate torch221
```

在新机器重建基础环境时执行以下命令；已有 `torch221` 时无需重复创建：

```bash
conda create -n torch221 python=3.12.16 pip --override-channels -c conda-forge -y
conda activate torch221
python -m pip install numpy==1.26.4
python -m pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu121
```

两张 GPU 的矩阵运算、反向传播、torchvision CUDA NMS、双卡 NCCL 通信、NumPy 互操作及 `pip check` 已通过。普通 PyTorch 运算使用配套 CUDA 12.1 运行库；需要编译 CUDA 扩展时，另配 CUDA Toolkit 12.1 并设置对应的 `CUDA_HOME`、`PATH`。系统 `nvcc` 11.5 保持原状。

数据工具需要 SciPy 时执行 `python -m pip install scipy==1.12.0`；CLIP 特征工具按需补充 `pillow ftfy regex`。方法附加依赖见各自 `ENVIRONMENT.md`，尚未在新环境逐方法安装或验收。JFSE、ZSDH_ACC、TZSHML 的当前单实验入口已改用 PyTorch，并复用 `torch221`；不安装 TensorFlow 或 Octave。旧框架源码和环境锁文件保留为历史参考，当前依赖以各方法 `ENVIRONMENT.md` 为准。

## 3. 配置并加载环境变量

首次创建本机配置，已有配置直接编辑：

```bash
cp config/env.local.example.sh config/env.local.sh
nano config/env.local.sh
source config/env.sh
```

项目根目录从配置文件位置推导；默认数据根目录 ~/datasets，输出根目录为项目 runs/。配置使用 $HOME 或环境变量；Python 使用
Path.expanduser() 展开 ~。

| 环境变量                                        | 用途                                        |
|---------------------------------------------|-------------------------------------------|
| ZS_CMR_ROOT                                 | 当前源码根目录                                   |
| ZS_CMR_DATA_ROOT                            | 数据根目录                                     |
| ZS_CMR_WEIGHTS_ROOT / ZS_CMR_CLIP_B16       | 权重目录 / CLIP 文件                            |
| ZS_CMR_RAW_{DATASET}                        | 原始目录，DATASET 为 NUSWIDE、COCO2017、MIRFLICKR |
| ZS_CMR_IMAGES_{DATASET}                     | 图片相对路径的起点                                 |
| ZS_CMR_SPLIT_SOURCE                         | 可选的固定三折导入根目录                              |
| ZS_CMR_OUTPUT_ROOT                          | 实验输出根目录                                   |
| ZS_CMR_DEVICE                               | 当前进程可见设备，默认 cuda:0                        |
| ZS_CMR_SEED / ZS_CMR_THREADS                | 训练种子 / 数值库线程数                             |
| ZS_CMR_CHECKS_ROOT / ZS_CMR_ATTRIBUTES_ROOT | 内层名单 / 类别属性目录                             |

每次新开终端，进入项目并 source config/env.sh。仅运行 bash config/env.sh 不会设置父终端环境。GPU 由使用者选择，允许
CUDA_VISIBLE_DEVICES；被选中的第一块 GPU 在进程中为 cuda:0。CPU 能力由具体操作和方法决定。

## 4. 准备公共资源

按[数据说明](datasets.md)依次取得原始文件、整理样本、生成或导入三折，按需准备特征和格式。三个数据集均有处理命令。已有完整资源通过配置直接复用。

## 5. 接入方法

按[方法对接](method_integration.md)安装目标文献环境、完成必要改造，再使用独立
run_experiment.py。公共初始化只建立共享资源条件，不保证每篇文献可以直接运行。

初始化不要求执行测试脚本，不生成结果汇总表。
