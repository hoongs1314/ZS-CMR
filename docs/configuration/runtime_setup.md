# 公共初始化

本文件只维护源码获取、公共环境、配置与初始化顺序。数据来源及处理由[数据说明](datasets.md)
维护，论文改造由[方法对接](method_integration.md)和方法自身文档负责。

## 1. 获取源码

准备 Git、Conda、Python 3.10+。将仓库地址替换为实际地址：

```bash
mkdir -p ~/codes
git clone "仓库实际克隆地址" ~/codes/ZS-CMR
cd ~/codes/ZS-CMR
```

已有源码直接进入目录。

## 2. 创建公共环境

```bash
conda create -n zscmr-data python=3.10 -y
conda activate zscmr-data
python -m pip install numpy scipy
```

原始整理与三折生成仅需 NumPy。需要 CLIP 特征时，按设备对应的 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)
安装 PyTorch，再执行：

```bash
python -m pip install pillow ftfy regex
```

论文依赖在各自 ENVIRONMENT.md 中维护，训练不必使用公共数据环境。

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
