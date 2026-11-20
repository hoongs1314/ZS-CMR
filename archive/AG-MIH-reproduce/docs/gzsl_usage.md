# 固定三折 GZSL 使用说明

**当前默认使用已有 CLIP 文本缓存，准备步骤见 [CLIP 接入说明](clip_usage.md)。本文第1节 BERT 模型下载、第3节 BERT
编码仅用于可选对照；两种文本来源均使用相同训练评价入口。CLIP 路径不需要 transformers。**

所有命令从 `AG-MIH-reproduce` 项目根目录执行。当前仅交付代码与读取校验，以下下载、提取、训练和 CUDA 验证命令尚未执行。

## 1. 环境与模型材料

沿用已有兼容环境，无需为迁移重装原有包。新建环境时完整命令为：

```bash
conda create -n agmih python=3.10 numpy=1.26.4 pillow=11.2.1 pip -c conda-forge -y
conda activate agmih
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-gzsl.txt
python -m pip check
```

新增 `transformers==4.51.3` 仅用于真实样本文本的 BERT 编码。其余库沿用原项目版本，没有执行环境变更。官方文档给出的支持范围包括
Python 3.9+、PyTorch 2.0+，本项目的实际 CUDA
兼容性仍需运行检查。[Transformers 安装文档](https://huggingface.co/docs/transformers/v4.51.3/en/installation)

准备本地 Inception v3 权重及 BERT 模型/tokenizer。已有对应文件可直接使用。以下命令仅在需要下载时自行执行，文件全部放入项目忽略的
`weights/`：

```bash
python -c "from pathlib import Path; Path('weights').mkdir(exist_ok=True)"
python -c "import torch; from torchvision.models import Inception_V3_Weights; torch.hub.set_dir('weights/cache'); torch.save(Inception_V3_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True), 'weights/inception_v3_google-0cc3c7bd.pth')"
python -c "from transformers import AutoTokenizer, AutoModel; name='google-bert/bert-base-uncased'; AutoTokenizer.from_pretrained(name, cache_dir='weights/cache').save_pretrained('weights/bert-base-uncased'); AutoModel.from_pretrained(name, cache_dir='weights/cache', use_safetensors=True).save_pretrained('weights/bert-base-uncased')"
```

项目训练/提取入口只读取明确提供的本地权重，不会自行联网下载。[BERT 官方接口](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/bert)

## 2. 固定输入与路径

| 数据集       | 基础目录                                             | 固定划分目录                                           | 候选/训练/查询/检索库                  |
|-----------|--------------------------------------------------|--------------------------------------------------|-------------------------------|
| nuswide   | `/home/gmn/datasets/processed/nuswide_base_v1`   | `/home/gmn/datasets/processed/nuswide_gzsl_v2`   | 190421 / 5000 / 4000 / 186421 |
| coco2017  | `/home/gmn/datasets/processed/coco2017_base_v1`  | `/home/gmn/datasets/processed/coco2017_gzsl_v2`  | 122218 / 5000 / 4000 / 118218 |
| mirflickr | `/home/gmn/datasets/processed/mirflickr_base_v1` | `/home/gmn/datasets/processed/mirflickr_gzsl_v2` | 22483 / 5000 / 4000 / 18483   |

按 `configs/paths.example.json` 创建 `configs/paths.local.json`，填写实际图像根目录和本地模型位置。图像根目录与
`samples.jsonl` 中 `image_path` 拼接后必须得到原图。表中的服务器目录来自项目约定，本次没有登录服务器验证其当前文件状态。

固定文件包括 `classes.json`、`labels_task.npy`、`fold_1.npz`～`fold_3.npz`、`protocol.json`、`report.json`
。本项目不会生成这些文件或从种子重抽样。本地核对材料的 SHA-256 已写入 `configs/protocol_lock.json`
；路径迁移不影响哈希，任何内容差异都要求先核实数据版本。

以 MIRFlickr 为完整命令示例：

```bash
python check_protocol.py --dataset mirflickr --base /home/gmn/datasets/processed/mirflickr_base_v1 --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2
```

上述命令只读取索引与结构化元数据，不启动模型。它不会读取图像像素；图像文件可用性在后续图像读取阶段核验。不得通过忽略缺图、重排样本或修改锁文件来绕过不一致。

## 3. 样本文本特征

```bash
python prepare_gzsl_text.py --dataset mirflickr --base /home/gmn/datasets/processed/mirflickr_base_v1 --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2 --model weights/bert-base-uncased --output data/mirflickr_bert_v1 --device cuda:1
```

另外两套数据的命令为：

```bash
python prepare_gzsl_text.py --dataset nuswide --base /home/gmn/datasets/processed/nuswide_base_v1 --splits /home/gmn/datasets/processed/nuswide_gzsl_v2 --model weights/bert-base-uncased --output data/nuswide_bert_v1 --device cuda:1
python prepare_gzsl_text.py --dataset coco2017 --base /home/gmn/datasets/processed/coco2017_base_v1 --splits /home/gmn/datasets/processed/coco2017_gzsl_v2 --model weights/bert-base-uncased --output data/coco2017_bert_v1 --device cuda:1
```

BERT 冻结、不拟合目标数据；对每条文本取最后一层有效非特殊词元的均值。COCO 的所有 caption 独立编码后取图像级均值，每张图像仍是一个图文样本。标签文本与每条
caption 默认最多512词元，记录截断条数；不会只抽取一条 caption 或把 caption 拆进不同集合。

NUS-WIDE 使用 `tags_1k.npy` 和 `tag_vocabulary.json`，与既有公共数据工具一致；这两个文件也单独锁定哈希。MIRFlickr 读取
`kind=tags`。保留基础数据原有文件及其指纹，不改写 `texts.jsonl`。

输出 `text.npy`、`rows.npy`、`sample_ids.npy`、`text_counts.npy` 和 `metadata.json`
；行号/ID、模型文件哈希、文本来源、所有固定划分和特征文件哈希均记录。只有完整提取成功后才生成 `status=complete`
元数据，未完成特征不能用于训练。同一套冻结文本特征跨三折复用。

## 4. 单折训练与评价

原图进入 Inception v3，输出64个2048维区域；默认对骨干微调。文本输入来自上一步冻结 BERT，默认768维，TTA
输入维度从元数据取得。每折的词汇属性和类别原型仅从其固定5000个训练样本建立；每折单独初始化模型。

```bash
python train_gzsl.py --dataset mirflickr --fold 1 --base /home/gmn/datasets/processed/mirflickr_base_v1 --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2 --text-features data/mirflickr_bert_v1 --image-root /path/to/mirflickr/images --backbone-weights weights/inception_v3_google-0cc3c7bd.pth --config configs/gzsl.json --output runs/mirflickr_fold1 --seed 2026 --device cuda:1
python evaluate_gzsl.py --checkpoint runs/mirflickr_fold1/last.pt --base /home/gmn/datasets/processed/mirflickr_base_v1 --splits /home/gmn/datasets/processed/mirflickr_gzsl_v2 --text-features data/mirflickr_bert_v1 --image-root /path/to/mirflickr/images --output runs/mirflickr_fold1/evaluation --protocol unified --topk 50 --device cuda:1
```

`/path/to/...` 必须换成实际目录。训练配置默认为32位、4次细化、batch32、10轮属性学习+30轮联合训练。训练只保存固定末轮，不自动用查询标签调参或选模型。可显式用
`--freeze-backbone` 开展固定视觉编码器适配，结果会记录该条件。

原文的双
sigmoid、额外1/M、模板余弦裁剪、各独立细化流的文本对齐等歧义仍按原实现保留；迁移不承诺这些疑点已经解决。参数及来源见 [迁移说明](gzsl_migration.md)。

默认评价是统一库 mAP@50，分母为 `min(完整检索库中的相关项总数,50)`，无相关项的查询记0且报告数量。`--topk 0` 为 mAP@ALL；
`--protocol domain` 为分域近似对照，其结果独立命名，汇总工具拒绝与统一库结果混合。

## 5. 三折批量与汇总

填写 `configs/paths.local.json` 后先预览命令；此命令不运行训练：

```bash
python run_gzsl.py --paths configs/paths.local.json --dataset mirflickr --output runs/mirflickr_3fold --device cuda:1
```

自行准备好材料后，增加 `--execute` 才逐折串行执行，各折是全新进程和模型；不并行占用同一卡：

```bash
python run_gzsl.py --paths configs/paths.local.json --dataset mirflickr --output runs/mirflickr_3fold --device cuda:1 --execute
python run_gzsl.py --paths configs/paths.local.json --dataset nuswide --output runs/nuswide_3fold --device cuda:1 --execute
python run_gzsl.py --paths configs/paths.local.json --dataset coco2017 --output runs/coco2017_3fold --device cuda:1 --execute
```

任一训练或评价失败即停止后续步骤。标准输出和错误写入批次目录中的 `fold_1_train.log`、`fold_1_evaluate.log`
等独立文件；训练内部同时保存逐轮 `train.jsonl`。当前启动器为前台进程，需要脱离终端时应在目标服务器另行安排启动方式，本次没有后台启动服务器任务。

成功完成后写入 `summary.json`，包含 I2T/T2I 的三折原始结果和等权均值。也可显式汇总已有三折结果：

```bash
python summarize_gzsl.py runs/mirflickr_3fold/fold_1/evaluation/metrics.json runs/mirflickr_3fold/fold_2/evaluation/metrics.json runs/mirflickr_3fold/fold_3/evaluation/metrics.json --output runs/mirflickr_3fold/summary_manual.json
```

只有数据集、固定划分指纹、特征、训练配置、训练种子和评价定义一致时才汇总。三折代表三个未见类别分组，均值不解释为同一划分的三个随机种子结果。

## 6. 结果文件与复核

- 训练：`config.json`、`attributes.json`、`run.json`、`train.jsonl`、`last.pt`。
- 评价：`metrics.json`、`codes_and_ranks.npz`。保存全局查询/检索库行号、文本二值码、区域码逐位整数和及双向前50名的位置。
- 区域码之和没有再取 sign；在区域数固定时，它可以精确计算式(19)中的汉明距离和。可从保存的码重新计算完整排名，无需重复网络推理。
- 混合查询同时进入已见语义和未见语义指标，使用同一完整库、同一排名；纯已见、纯未见、混合组另行诊断。

只检查数据/指标代码而不启动神经网络：

```bash
python -B -m unittest discover -s tests -v
python -B verify_static.py
```
