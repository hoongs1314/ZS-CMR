> 当前入口更新（2026-11-16）：阶段1仅评价原始连续表示，GPU 使用物理编号1。完整清单、当前命令和输出规则见 [连续实验入口](../../../tools/experiments/continuous/README.md)。下文含历史环境与实验记录；旧RH、多码长和GPU0命令不用于本轮新实验。

# MDVAE：固定三数据集的适配复现

论文：Jialin Tian 等，Multimodal Disentanglement Variational AutoEncoders for Zero-Shot Cross-Modal Retrieval，SIGIR 2022，960–969，DOI 10.1145/3477495.3532028。

参考代码：https://github.com/m23csa004/Cross-Modal-Retrieval-using-MDVAE ，固定提交 `305fb0b2c684d67ec6aac5c2b2192439fa404c8d`。仓库身份未确认为作者官方，内容已有第三方修改。原始 `models.py/config.py/main_sketch.py/dataloader.py/utils.py/readme.md` 原样保留，新增入口不调用其存在错误的训练路径。本交付是根据论文与参考结构建立的**适配复现**，不声称复现了原论文数值。

## 所在目录与环境

- 项目：`/home/gmn/codes/ZS-CMR/MDVAE`
- 独立环境：`/home/gmn/miniconda3/envs/mdvae_torch221`
- Python 3.10.22、PyTorch 2.2.1+cu118、NumPy 1.26.4、SciPy 1.12.0；从已兼容的 `zscmr_torch221` 克隆，不修改共享环境。无需 CUDA 编译扩展或系统 Toolkit。
- 已执行 `pip check`、GPU 0 前后向和真实特征批次检查。版本清单见 `environment.explicit.txt` 与 `requirements.freeze.txt`。
- 本次设备为物理 `cuda:0`，不使用设备重映射；所有任务串行，CPU 两线程、nice 19。验证启动器额外将进程固定在 CPU 30、31。

环境重建（已有环境时不重复执行）：

```bash
/home/gmn/miniconda3/bin/conda create -n mdvae_torch221 --clone /home/gmn/miniconda3/envs/zscmr_torch221 --offline -y
/home/gmn/miniconda3/envs/mdvae_torch221/bin/python -m pip check
cd /home/gmn/codes/ZS-CMR/MDVAE
/home/gmn/miniconda3/envs/mdvae_torch221/bin/python -B check_model.py
```

该命令克隆本机实际已验证的完整依赖；跨服务器安装应携带两份版本清单及所需渠道，而非只复制环境目录。

## 数据、权重及约定

| 数据集 | 样本 | 类别 | 每折训练 | 查询 | 完整检索库 |
|---|---:|---:|---:|---:|---:|
| NUS-WIDE | 190421 | 21 | 5000 | 4000 | 186421 |
| COCO2017 | 122218 | 80 | 5000 | 4000 | 118218 |
| MIRFlickr | 22483 | 24 | 5000 | 4000 | 18483 |

固定索引：`/home/gmn/datasets/processed/{dataset}_gzsl_v2/`。图文全局特征：`/home/gmn/datasets/processed/{dataset}_zscmr_clip_global_v1/` 中的 `image.npy`、`text.npy`、`row_indices.npy`、`labels.npy`、`samples.jsonl`。标识为 `nuswide/coco2017/mirflickr`。

复用冻结 OpenAI CLIP ViT-B/16 原始 512 维输出，COCO 全部 caption 已分别编码取均值；训练前不额外归一化、不用查询/图库拟合变换。检索时只将模型输出做 L2 归一化以计算余弦相似度。

骨干权重已经存在：`/home/gmn/codes/ZS-CMR/methods/papers/MSIH/feature_prep/weights/ViT-B-16.pt`，SHA-256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。本次核对实文件哈希，不重复下载或提取。MDVAE 不依赖类别词向量、伪图、扩散模型或额外任务预训练权重；MDVAE 网络从头训练，每次保存 `model.pt`。

`expected_splits.json` 来自本地冻结基准，按数组内容核验服务器全部九折，并核验类别映射、完整标签、样本ID与行号对应、原特征签名、有限值、训练/查询隔离。三折不继承模型；训练只能访问5000个纯已见样本，查询和含未见样本不参与拟合或选模型。图库包含训练样本，排除所有查询。

## 接入与论文对应

详见 `PAPER_MAPPING.md`。保留两个 DVAE、一个 FVAE、语义分布对齐与 CICR。分类仍使用交叉熵：以每个真实训练图像作锚点，从其正标签随机抽一个类，再从该训练类池随机取文本，监督类别为抽中的共享类；所有多标签仍完整保存供后续采样和评价，没有 `argmax` 永久单标签化。一次 epoch 恰好遍历5000个图像锚点，配对文本允许重复。这是由单标签同类配对向多标签的显式适配。

主输出是64维**连续** invariant 均值，非64bit原生哈希，不拼接 specific 特征。可选 `--hash-bits` 在训练后做共享随机超平面投影，命名为 MDVAE-RH；投影不训练、各码长不重新训练网络，各宽度独立 `RandomState(2024)` 矩阵，不前缀截断。不将 MDVAE-RH 标称为作者提出的哈希方法。

## 一键运行

默认安全入口只跑验证：三数据集各第1折、5000个训练锚点完整1轮、全部4000查询与完整检索库。记录连续表示，可选检查64bit接口：

```bash
cd /home/gmn/codes/ZS-CMR/MDVAE
bash run_three_datasets.sh --mode verify --hash-bits 64
```

正式三数据集×三折需明确指定 `full` 和训练预算。以下仅为50轮的可执行示例，50轮不是已核实的原文图文训练预算，本次不运行：

```bash
bash run_three_datasets.sh --mode full --epochs 50 --device cuda:0 --hash-bits 8 16 32 64 128
```

只核对计划，不训练、不创建输出：

```bash
bash run_three_datasets.sh --mode full --epochs 50 --hash-bits 8 16 32 64 128 --plan
```

也可用 `--datasets nuswide --folds 2` 限定任务。程序默认串行，任一步骤失败即停止后续任务。输出目录包含微秒时间戳，不覆盖已有实验。

需要脱离终端运行时：

```bash
cd /home/gmn/codes/ZS-CMR/MDVAE
mkdir -p /home/gmn/logs/MDVAE
mdvae_log=/home/gmn/logs/MDVAE/manual_$(date +%Y%m%dT%H%M%S_%N).log
nohup bash run_three_datasets.sh --mode verify --hash-bits 64 > "$mdvae_log" 2>&1 < /dev/null &
echo "PID=$! LOG=$mdvae_log"
```

## 评价与产物

主口径为统一混合库 MAP@50：AP 分母 `min(图库全部相关样本数,50)`，零相关查询为0；并列按全局行号升序。`pure_seen/pure_unseen/mixed` 按任一完整任务标签重合判相关；另报 `seen_semantics/unseen_semantics`，分别限定相应标签相关。I2T/T2I分别输出。沿用冻结副本 `gzsl_metrics.py`，不修改其他方法的评价代码。

`outputs/{mode}_{timestamp}/` 保存输入签名、运行计划、各数据集模型、全量嵌入、可选投影、训练损失、模块更新检查、评价指标、CSV汇总；`/home/gmn/logs/MDVAE/` 保存各阶段stdout/stderr与退出码。训练与CPU评价分进程执行，编码结束后释放训练进程GPU资源。

验证结果只能证明流程运行情况，不能作为收敛后的论文对比指标；默认不写入文献实验工作簿。完整三折评价后才可比较正式结果，三折差异也不能当作固定划分的三随机种子差异。
