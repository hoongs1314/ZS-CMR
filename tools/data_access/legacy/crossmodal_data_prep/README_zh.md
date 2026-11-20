# COCO / NUS-WIDE / MIRFlickr-25K 公共数据整理工具

适用于多篇图文检索、跨模态哈希论文的数据准备。保留完整样本、全部 COCO 描述、NUS-WIDE 81 类人工标签、MIRFlickr
普通/相关性标注及用户标签；常用子集单独保存为索引。不会创建论文专用的训练/查询/检索划分，不提取 CLIP 特征，不复制或修改图片。

## 依赖与命令

Python 3.10 或更高版本，唯一第三方依赖是 NumPy。你已有的 Python 3.10、NumPy 1.26.4 环境可以直接使用，不需要安装 PyTorch、CLIP
或其他包。

以下服务器路径是示例，按上传位置替换。在 prepare_datasets.py 所在目录执行。

```bash
conda activate cmr_torch221

python prepare_datasets.py coco \
  --input /home/zjl/MYHDD2/public_datasets/coco/coco2017 \
  --output ~/datasets/processed/coco2017_base

python prepare_datasets.py nuswide \
  --input /home/zjl/MYHDD2/public_datasets/NUSWIDE \
  --output ~/datasets/processed/nuswide_base
```

接口仅保留 dataset、--input、--output，图片和标注统一放在输入目录内：

- COCO 从 annotations 中完整的 captions/instances 文件自动识别 2014 或 2017，读取同年份 train/val。输入路径直接指向
  coco2017 或相应数据集根目录。两个年份同时完整存在时会报错，避免混用。
- NUS-WIDE 优先使用 --input/Flickr；没有该目录时使用 --input/images。类别定义优先读取根目录 Concepts81.txt，否则使用
  ConceptsList/Concepts81.txt。无需新增参数。
- NUS-WIDE 的 Flickr 或 images 下支持扁平文件名.jpg，也支持 actor/文件名.jpg 等官方子目录；若两处都有同名图片，优先使用官方子目录。
- 输出目录必须是新目录或空目录；不覆盖已有结果。中断后使用一个新输出目录重跑；仅当 report.json 的 status 为 complete
  时，才使用该次结果。
- 原始图片只读。输出中 image_path 为相对于图片根目录的 POSIX 路径；迁移机器后在读取程序中传入新的图片根目录即可。
- 全程 CPU，无需指定 GPU。NUS-WIDE tags_1k.npy 约 257 MiB，其他 JSONL 与标签另占空间；建议为每个数据集预留 1 GiB。COCO 大型
  JSON 解析建议预留数 GiB 可用内存。

## 输入目录

COCO 处理识别到的年份的 train + val；不读取 test2017/test2014，也不读取根目录自定义 train.json、test.json、database.json 或
meta.json。截图中的 annotations 尚未展开，因此仍需确认其中含以下四个官方文件：

```text
coco2017/
  annotations/
    captions_train2017.json
    captions_val2017.json
    instances_train2017.json
    instances_val2017.json
  train2017/
  val2017/
```

NUS-WIDE --input 指向下面的统一数据集根目录：

```text
NUSWIDE/
  Flickr/
  Concepts81.txt
  Groundtruth/AllLabels/Labels_<类别>.txt
  ImageList/Imagelist.txt
  ImageList/TrainImagelist.txt
  ImageList/TestImagelist.txt
  NUS_WID_Tags/All_Tags.txt
  NUS_WID_Tags/AllTags1k.txt
  NUS_WID_Tags/TagList1k.txt
```

兼容旧目录 images/ 和 ConceptsList/Concepts81.txt，不需要为了脚本重命名原始目录。Groundtruth/AllLabels、ImageList 和
NUS_WID_Tags 内的具体文件仍须齐全，脚本会在读取时核对。

使用完整 AllLabels，与已有 TrainTestLabels 中 lake 单个异常值无关；不会修改原标注。

## 输出文件及对应关系

| 文件                  | 内容                                                           |
|---------------------|--------------------------------------------------------------|
| samples.jsonl       | 每张图一行：row_index、sample_id、原始 ID、image_path、官方 split、text_ids |
| texts.jsonl         | 每条文本一行：text_id、sample_id、kind、text；COCO 另有原始 caption_id      |
| labels.npy          | 全样本多标签 uint8 矩阵；COCO 80 列，NUS-WIDE 81 列，MIRFlickr 24 列       |
| categories.json     | 标签列号与类别名映射；NUS-WIDE 另有 common21_columns                      |
| subsets.npz         | 各筛选条件与官方划分的全局行号数组，int64；零基索引                                 |
| metadata.json       | schema/工具版本、根目录、文本规则、软件版本、原始标注文件 SHA-256                     |
| report.json         | 成功标记、样本数、文本数和子集数；最后写入                                        |
| tags_1k.npy         | 仅 NUS-WIDE，全部样本的原始 1000 维二值用户标签，uint8                        |
| tag_vocabulary.json | 仅 NUS-WIDE，tags_1k.npy 的 1000 列词表，保持源顺序                      |

samples.jsonl 第 i 行的 row_index=i，对应 labels.npy[i]，也对应 NUS-WIDE tags_1k.npy[i]。COCO 按数值 image_id 排序，NUS-WIDE
按官方 Imagelist.txt 顺序。类别列按名称排序；每次必须读取 categories.json，不沿用外部类别列号。

texts.jsonl 必须按 sample_id / text_id 连接，不能与 samples.jsonl 直接逐行 zip。COCO 一图多描述；NUS-WIDE 每图保存两个不同
kind 的文本表示，这两个表示是候选输入，不能默认当成两个独立图文样本。

COCO text_ids 按数值 caption_id 排列，保存所有原始描述，不选第一条、不平均编码、不截断。空描述保留在原数据层，有效文本筛选仅用非空描述判断。
NUS-WIDE raw_tags 保留用户标签内容与顺序（去掉首列 Flickr ID 及外围空白）；tags_1k
按原词表列顺序拼接阳性词。两者都不使用人工类别标签构造输入文本，不执行分词或长度截断。

所有子集都只是索引，不删除图片、文本或标签。官方 split 是原始来源信息，不自动作为某篇论文的最终实验划分。

## 子集定义

COCO：

- all：所识别年份的全部 train + val 图片。
- labeled：实例标注至少含一个类别。
- labeled_with_text：labeled 且至少有一条非空描述。
- unlabeled、no_text：未满足对应条件的样本，便于审计。
- official_train2014/official_val2014 或 official_train2017/official_val2017：随实际年份生成。

NUS-WIDE：

- all：官方总图片清单。
- labeled81：至少包含一个 81 类人工标签。
- common21：至少包含一个约定的常用 21 类标签。
- common21_nonempty_1k：common21 且原始 1K 用户标签向量非零。
- common21_empty_1k、empty_1k、empty_raw_tags：对应空文本/空向量索引。
- official_train、official_test：官方原始划分。

21 类名称在脚本中显式固定，同时写入 categories.json：
animal, beach, buildings, clouds, flowers, grass, lake, mountain, ocean,
person, plants, reflection, road, rocks, sky, snow, sunset, tree, vehicle, water, window。

你当前完整数据预期：

- 此前本地 COCO 2014 all=123287，labeled=122218，文本记录=616767。
- NUS-WIDE all=269648，common21=195834，common21_nonempty_1k=190421。
  COCO 2017 不套用上述 2014 数量；具体数量由本次输入统计，年份记录在 metadata.json 和 report.json。用于复现 MSIH
  时须保留版本及实验划分差异，不能直接沿用 2014 的行号索引。上述数字用于对照此前本地数据；脚本不会为凑数量删除样本。该
  NUS-WIDE 筛选规则与 MSIH 报告数量一致，作者的精确样本身份及实验划分仍未核实。

## 最小读取示例

```python
import json
from pathlib import Path
import numpy as np

base = Path("~/datasets/processed/nuswide_base")
image_root = Path("/home/zjl/MYHDD2/public_datasets/NUSWIDE/Flickr")
labels = np.load(base / "labels.npy", mmap_mode="r")
categories = json.loads((base / "categories.json").read_text(encoding="utf-8"))
with np.load(base / "subsets.npz") as subsets:
    rows = subsets["common21_nonempty_1k"]
labels21 = labels[np.ix_(rows, categories["common21_columns"])]
# labels21[j] 对应 samples.jsonl 中 row_index=rows[j] 的样本，而不是第 j 个原始样本。

with (base / "samples.jsonl").open(encoding="utf-8") as f:
    first = json.loads(next(f))
print(image_root / first["image_path"])
print(first["sample_id"], first["text_ids"])
```

COCO 使用 labeled_with_text 索引及 80 列标签；需要不同文本规则时，从 texts.jsonl 选择或聚合，不重新读取原始标注。

## 校验范围与后续复用

脚本检查：清单重复、图片存在且非空、图像/描述/实例 ID 对齐、类别对应、NUS 标签二值及行数、原始用户标签 Flickr ID、1K 列数、官方
train/test 完整且不重叠。缺失图片或错位时直接报错，不静默跳过导致标签错位。
此步骤不解码所有图片、不计算图片哈希、不验证图像语义内容；标注 SHA-256 用于记录本次来源，不代替与官方校验值比对。

跨文献可复用公共数据。各论文应另存自己的样本子集、文本选择、类别/训练/查询/检索划分，使用 sample_id 或全局 row_index
与这里关联。不要把混合已见/未见类别样本从公共层删除。
冻结编码器的全局特征属于下一步；MSIH 的逐头提取仍需要明确实现语义，本工具不会生成形状相似的替代特征，也不会创建 MSIH
专用实例文件。

## 自检

```bash
python -B test_prepare_datasets.py
```

测试构造少量样本检查图文/标签/筛选关系，并验证错位输入及非空输出目录会被拒绝；测试图片是占位文件，验证文件存在性，与本工具的检查范围一致。测试临时文件位于脚本目录下，结束后清理。

## MIRFlickr-25K（按服务器截图结构）

命令只需数据集类型、输入路径和输出路径。在脚本所在目录执行：

```bash
python prepare_datasets.py mirflickr \
  --input /home/zjl/MYHDD2/public_datasets/flickr25k \
  --output ~/datasets/processed/mirflickr_base
```

读取的原始文件结构：

```text
flickr25k/
  mirflickr/
    im1.jpg
    ...
    im25000.jpg
    meta/
      tags/
        tags1.txt
        ...
        tags25000.txt
      tags_raw/                 # 可选，存在时也完整读取
        tags1.txt
        ...
        tags25000.txt
  mirflickr25k_annotations_v080/
    animals.txt
    baby.txt
    ...
    water.txt
    baby_r1.txt
    ...
    tree_r1.txt
    README.txt
```

图片和标签路径已依据官方图片 ZIP 的目录表及样本标签内容核对；截图未展开的内部文件仍须在服务器实际运行时核验。标注目录直接放官方
ZIP 解出的 txt 文件，不多嵌套同名文件夹。
脚本读取上述原始图片、用户标签及人工标注，不读取截图中已有的
annotations.json、database.json、train.json、test.json、meta.json、mat/、index.mat、train.mat、val.mat、test.mat 或
ViT-B-32.pt；不会覆盖它们。

### MIRFlickr 输出含义

- samples.jsonl：25,000 条，严格按数值图片编号 1..25000 排序；row_index = image_id - 1。original_split 为
  null，不指定论文实验划分。image_root 是输入目录下 mirflickr。
- texts.jsonl：kind=tags 对应官方 meta/tags。若 tags_raw 存在，还保存 kind=raw_tags。text 是逐行标签用空格连接的字符串；tags
  数组保留标签边界和源顺序，多词短语不会被拆散。不做小写化、词频筛选、分词或长度截断。
- labels.npy：形状 (25000, 24)，普通 potential 类别标注。
- labels_relevant.npy：可选。仅保存实际存在的 _r1 类别，完整时为 (25000, 14)
  ，部分存在时列数相应减少；全部缺失时不生成。两种标注不混合，缺失类别不会补成零列；已存在列的零值只表示对应文件未列出该图片。
- categories.json：columns 定义 labels.npy 列号；relevant_columns 定义 labels_relevant.npy 列号，并给出对应的
  potential_column。
- subsets.npz：all、labeled、labeled_with_text、unlabeled、no_text；存在 _r1 时另有 relevant_labeled。有 raw_tags 时另存
  empty_raw_tags。labeled/labeled_with_text 基于 24 类普通标注，非空文本条件基于 meta/tags。
- metadata.json、report.json：统一来源记录、检查结果；report 还记录
  annotation_version、raw_tags_available、relevant_label_shape 和 missing_relevant_classes。

两类文本是同一张图片的候选文本表示，不自动当成两个独立训练样本。缺少必需 tags 文件会报错，文件存在但内容为空时保留样本并写入
no_text。缺少整个可选 tags_raw 目录时，report 标记 raw_tags_available=false；该目录存在但部分文件缺失时会报错。
完整 25K 图片要求可防止将漏传的图片静默排除。文件存在性与非空检查不会解码所有图像。
未人为筛成文献中常见的约 20K 样本；词频阈值、词袋词表、查询/训练划分需要按具体论文另行确定。

### 已核对的官方来源与版本

- 官方下载页：https://press.liacs.nl/mirflickr/mirdownload.html
- 标注包：https://press.liacs.nl/mirflickr/mirflickr25k.v3b/mirflickr25k_annotations_v080.zip
- 图像包：https://press.liacs.nl/mirflickr/mirflickr25k.v3b/mirflickr25k.zip

实际 v080 标注包含 24 个普通类别文件和 14 个 _r1 文件。包内 README 的枚举与文件清单有差异，本工具使用实际文件清单：普通标签含
food、plant_life；relevant 文件中没有 lake_r1.txt，不虚构缺失标注。
真实官方普通标注中至少有一个类别的图片数为 24,581；有文本子集的最终数量由服务器实际标签文件计算，不预设。

## v1.4 截图目录兼容

- 标注目录中的 flower.txt 优先；若不存在，允许读取截图中的 flowertxt，实际来源名称写入 categories.json 和
  metadata.json。不会重命名文件。
- 24 类普通标注仍为必需；_r1 为可选扩展，缺失不阻断基础整理。
- mat/caption_captions.csv、caption.mat、prompt_caption.npz 等现有描述或特征不自动接入。它们的字段、来源和图片 ID
  对应关系尚未核对；当前文本仍来自 mirflickr/meta/tags。
- 截图中的 mirflickr 文件夹未展开，运行前应确认其中有 im1.jpg 至 im25000.jpg，以及 meta/tags/tags1.txt 等文件；缺少必需文件时脚本会明确报错。

## 公共整理之后：生成三折 GZSL 索引

make_gzsl_splits.py 使用 any-unseen 规则：训练仅包含纯已见样本，混合样本保留完整标签，所有查询使用统一检索库。MIRFlickr
使用固定的 24 类 A/B/C
分组，并检查候选池与训练集的类别覆盖。原始数据处理、固定内容签名及命令见[数据说明](../../../../docs/configuration/datasets.md)。
