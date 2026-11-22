# MDVAE：连续检索阶段1

论文：Jialin Tian等，Multimodal Disentanglement Variational AutoEncoders for Zero-Shot Cross-Modal
Retrieval，SIGIR2022，DOI https://doi.org/10.1145/3477495.3532028 。

参考代码：https://github.com/m23csa004/Cross-Modal-Retrieval-using-MDVAE ，提交
305fb0b2c684d67ec6aac5c2b2192439fa404c8d。其作者官方身份未确认，且已有第三方修改。本项目保留原始
models.py/config.py/main_sketch.py/dataloader.py/utils.py/readme.md，按论文建立独立适配入口；具体差异见 [论文对应](PAPER_MAPPING.md)。

## 环境

服务器当前源码：~/codes/ZS-CMR/methods/papers/MDVAE。
当前使用 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、NumPy 1.26.4；SciPy 等附加依赖按 [ENVIRONMENT.md](ENVIRONMENT.md) 安装。`environment.explicit.txt` 与
`requirements.freeze.txt` 保留旧环境快照，当前安装入口以公共初始化和 ENVIRONMENT.md 为准。固定实验设备由配置选择，CPU仅用于相应小规模检查。历史日期报告中的GPU0和旧路径只描述当时运行。

## 数据、权重及约定

| 数据集       |     样本 | 类别 | 每折训练 |   查询 |  完整检索库 |
|-----------|-------:|---:|-----:|-----:|-------:|
| NUS-WIDE  | 190421 | 21 | 5000 | 4000 | 186421 |
| COCO2017  | 122218 | 80 | 5000 | 4000 | 118218 |
| MIRFlickr |  22483 | 24 | 5000 | 4000 |  18483 |

固定索引：`~/datasets/processed/{dataset}_splits/`。图文全局特征：`~/datasets/processed/{dataset}_clip_global/` 中的
`image.npy`、`text.npy`、`row_indices.npy`、`labels.npy`、`samples.jsonl`。标识为 `nuswide/coco2017/mirflickr`。

复用冻结 OpenAI CLIP ViT-B/16 原始 512 维输出，COCO 全部 caption 已分别编码取均值；训练前不额外归一化、不用查询/图库拟合变换。检索时只将模型输出做
L2 归一化以计算余弦相似度。

骨干权重已经存在：`~/codes/ZS-CMR/methods/papers/MSIH/feature_prep/weights/ViT-B-16.pt`，SHA-256
`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。本次核对实文件哈希，不重复下载或提取。MDVAE
不依赖类别词向量、伪图、扩散模型或额外任务预训练权重；MDVAE 网络从头训练，每次保存 `model.pt`。

`expected_splits.json`
来自本地冻结基准，按数组内容核验服务器全部九折，并核验类别映射、完整标签、样本ID与行号对应、原特征签名、有限值、训练/查询隔离。三折不继承模型；训练只能访问5000个纯已见样本，查询和含未见样本不参与拟合或选模型。图库包含训练样本，排除所有查询。

## 接入与论文对应

详见 `PAPER_MAPPING.md`。保留两个 DVAE、一个 FVAE、语义分布对齐与
CICR。分类仍使用交叉熵：以每个真实训练图像作锚点，从其正标签随机抽一个类，再从该训练类池随机取文本，监督类别为抽中的共享类；所有多标签仍完整保存供后续采样和评价，没有
`argmax` 永久单标签化。一次 epoch 恰好遍历5000个图像锚点，配对文本允许重复。这是由单标签同类配对向多标签的显式适配。

主输出为64维连续 invariant 均值，不拼接specific特征。旧 --hash-bits、RH生成、分域重评、多码长汇总及绑定旧RH输出的验收脚本已移除。

## 当前命令

先预览一个数据集的一折，不训练：

~~~bash
cd ~/codes/ZS-CMR/methods/papers/MDVAE
python -B run_experiments.py --mode full --epochs 50 --datasets mirflickr --folds 1 --device cuda:1 --plan
~~~

去掉 --plan 会真实训练并评价，只在对应范围已获授权时执行。50轮为现有适配预算，配置来源和原文差异按 PAPER_MAPPING.md
记录。--mode verify 默认各数据集第1折、完整5000训练样本1轮，也会更新网络参数。

已有连续特征直接用 evaluate_gzsl.py --run /path/to/run --device cuda:1 评价，输出新的
continuous_v113/；批量重评见 [连续实验入口](../../../tools/experiments/continuous/README.md)。

## 产物与评价

新运行在本目录 outputs/ 下创建独立批次，日志保存在批次 logs/。每折保存 model.pt、embeddings.npz、训练报告和配置；共同评分器产生四口径
mAP@ALL、P@50、mAP@50与逐查询数组，按精确同分的排列期望处理并列。

阶段1不区分bit数；阶段2复用相同模型及连续特征，见 [后置哈希接入方案](../../../docs/records/posthoc_hashing_proposal.md)
。历史日志、模型、连续特征、RH结果及日期验证报告继续保留。

## 切换图文特征模型

原参考代码和默认 CLIP ViT-B/16 路径保留。新增 `extract_features.py` 支持冻结 OpenAI CLIP ViT-B/16（512维）与
ViT-L/14（768维），同一权重同时提供图像和文本编码器。L/14 是更大规模的 CLIP 变体，不标称最新模型。

`--features` 切换独立特征目录；省略时仍使用 `{dataset}_clip_global`。加载器读取真实输入维度，训练及检查点恢复使用相同维度，配置保存特征来源与报告签名。两个
DVAE、FVAE、CICR、分类损失及固定三折保持原样；输入重构维度随特征变化，不截断或补零。更换输入后须重新训练 MDVAE，不能直接套用旧
B/16 训练权重。

提取器复用公共样本、文本处理与固定三折核验。COCO 每条 caption 单独编码后取原始向量均值；不增加 L2
归一化。输出保留行号、完整标签、样本ID、截断文本ID、权重和数据签名。中断或 `--limit` 得到的未完整缓存不能进入正式训练。新输出目录必须不存在，历史缓存不覆盖。

以下命令从仓库根目录执行，需已准备指定的本地官方权重；提取器不会下载模型：

```bash
python -B methods/papers/MDVAE/extract_features.py --dataset mirflickr --model ViT-L/14 --checkpoint ~/datasets/weights/ViT-L-14.pt --output ~/datasets/features/mirflickr_clip_l14_global --device cuda:1 --batch-size 16
```

先预览切换后的训练计划（不训练）：

```bash
python -B methods/papers/MDVAE/run_experiment.py --mode plan --dataset mirflickr --fold 1 --features ~/datasets/features/mirflickr_clip_l14_global --device cuda:1
```

确定运行预算后使用同一命令的 `--mode train`。批量入口也接收 `--features`；多数据集使用带 `{dataset}` 的路径模板，例如
`--features '~/datasets/features/{dataset}_clip_l14_global'`。直接 `train_gzsl.py` 也支持此参数。

本次为代码接入：未下载权重，未执行真实特征提取或正式训练，不预判性能提升。新模型结果以不同输入条件的适配复现单独记录。
