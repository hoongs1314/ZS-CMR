# MSIH

[2026-11-06 对比准备：隔离环境、GPU 0 授权与实际验证](SETUP_COMPARISON_20261106.md)

论文：[Meta-Semantic Induction for Generalized Cross-Modal Hashing](https://doi.org/10.1109/TMM.2026.3718259)，IEEE
TMM，2026。
作者代码：[WangBowen7/MSIH](https://github.com/WangBowen7/MSIH)。本目录在作者代码基础上保留了特征重建和自定义 GZSL 适配。

重建 CLIP 特征、自定义 GZSL 划分。已有完整特征可直接执行第 4 节。

## 1. 环境

当前使用 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础环境重建见[公共初始化](../../../docs/configuration/runtime_setup.md)，方法附加依赖见 [ENVIRONMENT.md](ENVIRONMENT.md)。

```bash
conda activate torch221
```

CUDA 运行库为 12.1，系统 `nvcc` 为 11.5；普通 PyTorch 运算无需另装 Toolkit，编译 CUDA 扩展时另配匹配的 12.1 工具链。设备通过 `--device` 或 `ZS_CMR_DEVICE` 选择 GPU 0 或 GPU 1。

## 2. 数据与划分

原始数据放在 `~/datasets/raw/`：

- `flickr25k/`：`mirflickr/` 图片及 `meta/tags/`，`mirflickr25k_annotations_v080/` 的 24 类标注。
- `NUSWIDE/`：`Flickr/`、`Groundtruth/AllLabels/`、`ImageList/`、`NUS_WID_Tags/`、`Concepts81.txt`。
- `coco2017/`：`train2017/`、`val2017/`，`annotations/` 下对应的 captions、instances 共四份 JSON。

数据整理工具已纳入仓库的 `tools/data_access/legacy/crossmodal_data_prep/`，提取器继续使用 `MSIH/feature_prep/`
。现有实验复用固定数据和三折，不重新生成划分。日常接入使用：

```bash
cd ~/codes/ZS-CMR
python -B -m tools.data_access plan --models MSIH --datasets mirflickr nuswide coco2017
python -B -m tools.data_access prepare --models MSIH --datasets mirflickr nuswide coco2017 --report ~/datasets/access_reports/msih_new_check.json
```

原始整理工具和划分生成器保留作来源与合成数据测试用途；新建其他数据版本时使用新输出目录，并单独确认协议。当前三折禁止重新抽样。完整说明见 [数据接入](../../../tools/data_access/README.md)。

三折轮换未见类：MIR 固定 8/8/8，NUS 字母序 7/7/7，COCO 字母序 27/27/26，类别见 `classes.json`。每折训练 5000 个纯已见样本，查询
2000 个纯已见＋2000 个含未见类样本；混合标签保留且不进训练。其余样本为统一检索库，包含训练样本。划分种子 2024/2025/2026。

## 3. 特征提取

使用项目内 `feature_prep/`，三套特征预留 180 GB；已有完整特征直接复用。

```bash
cd ~/codes/ZS-CMR/methods/papers/MSIH/feature_prep
mkdir -p weights
curl --fail --location --continue-at - --retry 20 --retry-delay 5 \
  --connect-timeout 30 --speed-limit 1024 --speed-time 60 \
  --output weights/ViT-B-16.download \
  https://modelscope.cn/models/susetiankong/SC2_WM/resolve/master/ViT-B-16.pt
echo "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f  weights/ViT-B-16.download" | sha256sum -c - && mv weights/ViT-B-16.download weights/ViT-B-16.pt
```

已有完整权重跳过下载。下面三条提取命令依次执行：

```bash
python -B -u extract_msih_features.py \
  --input ~/datasets/processed/mirflickr_base \
  --splits ~/datasets/processed/mirflickr_splits \
  --output ~/datasets/features/mirflickr_clip_heads \
  --checkpoint weights/ViT-B-16.pt --device cuda:1 --batch-size 16

python -B -u extract_msih_features.py \
  --input ~/datasets/processed/nuswide_base \
  --splits ~/datasets/processed/nuswide_splits \
  --output ~/datasets/features/nuswide_clip_heads \
  --checkpoint weights/ViT-B-16.pt --device cuda:1 --batch-size 16

python -B -u extract_msih_features.py \
  --input ~/datasets/processed/coco2017_base \
  --splits ~/datasets/processed/coco2017_splits \
  --output ~/datasets/features/coco2017_clip_heads \
  --checkpoint weights/ViT-B-16.pt --device cuda:1 --batch-size 16
```

ViT-B/16 权重下载支持续传与 SHA256 校验。输出每图一个 NPY（图像 144 头、文本 96 头、每头 512 维），三折共用。文本分别使用 MIR
tags、NUS 1k 标签、COCO 全部 caption 的编码均值。

`report.json` 为 `complete` 才可训练。提取中断后重跑原命令；保持输入、划分、代码和 PyTorch 版本一致。图片迁移用
`--image-root`；试提取用 `--limit 16`。

### token mixup 对照

单次统一入口 `run_experiment.py` 支持 `--token-mixup linear|random-head|response-head`。
默认 `linear` 沿用原训练方式。`response-head` 使用同一批内图文搭档，在 D³ 和伯努利门允许替换的位置，
比较同一头与各自同模态全局 CLIP 向量的余弦相似度，保留得分较高的整头，平分时保留原样本。
`random-head` 在同样的可替换位置中随机选择，逐样本、逐模态匹配响应方案的替换头数。
两个整头方案分别按图像和文本实际替换头数占该模态 D³ 保留头数的比例混合全局重构目标。
这是受 M³R++ 的 RTM 启发的头级适配。训练记录和统一评价使用对应变体身份，推理沿用原始单模态编码。
在项目根目录查看 32 bit 实验计划：

```bash
python methods/papers/MSIH/run_experiment.py --mode plan --dataset coco2017 --fold 1 --bits 32 --token-mixup response-head
```

### M3R++:RTM（按论文重建）

`rtm.py` 中的 `cls_patch_scores` 复用冻结 CLIP 对应视觉层的 Q/K 投影，取 CLS 对所有 key 的原生 softmax 注意力，再跨头平均、取 patch 列。`full_rtm` 同步打乱搭档的 patch 与分数，逐位置保留高分项，按式（4）累加获选注意力质量、归一化得到两侧权重，并将 CLS 相加。原样本以 0.5 概率打乱 patch。
本次检索接口用同一权重混合配对文本头和两模态的全局重构目标，保持 MSIH 训练损失。合成样本在拼接层以前的逐头残差取两来源之和，与混合 CLS 对应；拼接层及以后重新前向提取。测试走原单模态编码。单卡训练入口、注意力数值检查和两份配对对照在本次实验目录 `MSIH_M3Rpp_RTM_32bit_20261129`，旧版的头级实验名为 `response-head`。

## 4. 一次运行完整实验

共 45 组：3 个数据集 × 3 折 × 8/16/32/64/128 位，串行使用物理 GPU 1。MIR/NUS 训练 10 轮，COCO 100 轮，训练种子 2024。

```bash
conda activate torch221
cd ~/codes/ZS-CMR/MSIH
mkdir -p runs/full_experiment
nohup python -B -u run_experiments.py >> runs/full_experiment/launcher.log 2>&1 &
```

查看进度：

```bash
tail -f ~/codes/ZS-CMR/methods/papers/MSIH/runs/full_experiment/launcher.log
cat ~/codes/ZS-CMR/methods/papers/MSIH/runs/full_experiment/progress.json
```

中断或失败后重跑同一启动命令：已完成组跳过，未完成组恢复；单组失败继续其余组。同一输出目录禁止重复启动。数据或训练代码改变时使用新的
`--output`。

输出位于 `runs/full_experiment/`：每组子目录含检查点、指标和日志；`results.csv` 保存各折结果，`summary.csv`
保存三折均值及样本标准差。完整汇总应为 `completed_folds=3`；空查询组记为空值，`valid_folds` 为参与统计的折数。
`progress.json` 的 `status=complete` 表示 45 组全部通过结果校验。

仅查看任务，不启动训练：

```bash
python -B run_experiments.py --dry-run
```

## 5. 按作者公式重新评价

复用 45 组哈希码，不重新训练，默认使用 4 个 CPU 线程：

```bash
python -B -u reevaluate_hash_codes.py
```

输出在 `runs/author_metric_reeval/`。重跑跳过已完成组。
`author_unified` 只把 AP@50 分母改为前 50 名相关命中数，零命中计 0；查询、统一库和语义规则保持不变。
`original_unified` 回算原指标并逐项核对；`author_domain_approx` 将纯已见与含未见样本分别检索，使用完整标签，作为分域近似对照。
`summary.csv` 保存三折均值和样本标准差。原始结果及模型保留。

## 6. 作者协议入口与本地配置

上文使用 `main_gzsl.py` 和 `run_experiments.py`，沿用本项目现有服务器数据路径、特征格式和自定义划分。作者协议入口为
`main_g_folder_coco.py`、`main_g_folder_nuswide.py`，两条路线所需数据不同。

作者的个人绝对路径配置已替换为：

- `config/common_config.example.yaml`：逐样本数据、折索引、标签词向量及闭集特征路径。
- `config/common_config_generalization.example.yaml`：作者 source/target 特征路径与文件名。

使用作者入口前，将所需模板复制为同目录的 `common_config.local.yaml` 或 `common_config_generalization.local.yaml`
，填写实际路径。加载器优先读取 `.local.yaml`，不存在时读取 `.example.yaml`；本地配置由 Git 忽略。配置中的相对数据路径以 *
*MSIH 目录** 为基准，请从该目录运行作者入口。`data/author_features/` 只是示例位置，数据需自行准备。

作者入口的默认输出为 `outputs/author_protocol/`，`--RESULT_SAVE_PATH` 可覆盖。两个脚本保留原实验超参数，设备通过
`--device cuda:1` 显式选择物理 GPU 1；请勿再设置 `CUDA_VISIBLE_DEVICES` 重映射。未调用的旧 `get_args_parser()` 参数块已移除。

通用 CLIP 权重继续由 `feature_prep/` 使用；权重目录、训练结果和缓存均被忽略。此次仓库整理未安装依赖或执行训练、特征提取和完整评价。
