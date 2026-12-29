# 数据来源与处理

默认使用 [v1 固定三折](protocol_v1.md)。v2 仅供规划，既有材料独立保留，不用于当前实验。

本文件维护原始来源、处理命令、目录及资源生命周期。先完成[公共初始化](runtime_setup.md)，在仓库根目录加载 config/env.sh 后执行。

## 原始来源

| 数据集           | 原始来源                                                                                          | 使用内容                                |
|---------------|-----------------------------------------------------------------------------------------------|-------------------------------------|
| NUS-WIDE      | [新加坡国立大学](https://lms.comp.nus.edu.sg/wp-content/uploads/2019/research/nuswide/NUS-WIDE.html) | 图片、81 类标注、图片名单和 1k 用户标签；代码选择固定 21 类 |
| COCO2017      | [COCO 官方](https://cocodataset.org/#download)                                                  | train/val 图片、instances 与 captions   |
| MIRFlickr-25K | [莱顿大学](https://press.liacs.nl/mirflickr/mirdownload.html)                                     | 25K 图片、用户标签、v080 的 24 类标注           |

使用 [基础整理器](../../tools/data_access/prepare_datasets.py) 生成基表。[v1 固定清单](../../config/fixed_splits.json) 约束样本和类别，MIRFlickr 保留全部 24 类。

NUS-WIDE 按原始提供方的获取条件取得完整图片及标注包，解压为下方结构。来源无法访问或原图不全时，先取得相同数据的完整授权副本；不通过删图重新抽样。不提供未经确认的镜像地址。

COCO 下载与解压：

```bash
mkdir -p "$ZS_CMR_DATA_ROOT/downloads/coco2017" "$ZS_CMR_DATA_ROOT/raw/coco2017"
for part in train2017 val2017; do
  curl -fL -C - "http://images.cocodataset.org/zips/$part.zip" -o "$ZS_CMR_DATA_ROOT/downloads/coco2017/$part.zip"
  unzip -n "$ZS_CMR_DATA_ROOT/downloads/coco2017/$part.zip" -d "$ZS_CMR_DATA_ROOT/raw/coco2017"
done
curl -fL -C - "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" -o "$ZS_CMR_DATA_ROOT/downloads/coco2017/annotations.zip"
unzip -n "$ZS_CMR_DATA_ROOT/downloads/coco2017/annotations.zip" -d "$ZS_CMR_DATA_ROOT/raw/coco2017"
```

MIRFlickr 从官方页面下载 mirflickr25k.zip 和 mirflickr25k_annotations_v080.zip，放入 DATA_ROOT/downloads/mirflickr，然后执行：

```bash
mkdir -p "$ZS_CMR_DATA_ROOT/raw/mirflickr"
unzip -n "$ZS_CMR_DATA_ROOT/downloads/mirflickr/mirflickr25k.zip" -d "$ZS_CMR_DATA_ROOT/raw/mirflickr"
unzip -n "$ZS_CMR_DATA_ROOT/downloads/mirflickr/mirflickr25k_annotations_v080.zip" -d "$ZS_CMR_DATA_ROOT/raw/mirflickr"
```

### 目录结构

```text
~/datasets/
  raw/
    nuswide/
      Flickr/
      Concepts81.txt
      Groundtruth/AllLabels/
      ImageList/Imagelist.txt
      ImageList/TrainImagelist.txt
      ImageList/TestImagelist.txt
      NUS_WID_Tags/All_Tags.txt
      NUS_WID_Tags/AllTags1k.txt
      NUS_WID_Tags/TagList1k.txt
    coco2017/
      train2017/
      val2017/
      annotations/captions_train2017.json
      annotations/captions_val2017.json
      annotations/instances_train2017.json
      annotations/instances_val2017.json
    mirflickr/
      mirflickr/im1.jpg ... im25000.jpg
      mirflickr/meta/tags/tags1.txt ... tags25000.txt
      mirflickr25k_annotations_v080/
  weights/ViT-B-16.pt
```

mirflickr25k_annotations_v080 是官方原始数据包名称，保留其来源名称；项目生成目录使用第 4 节的无版本名称。

## 整理数据与核对 v1 固定三折

完整基表可以复用。仅在基表不存在时执行 base，已有数据先核对签名。正式索引随仓库提供，splits 和 checks 两个阶段均只读验证。

```bash
python -m tools.runtime.prepare base --datasets nuswide coco2017 mirflickr --execute
python -m tools.runtime.prepare splits --datasets nuswide coco2017 mirflickr --execute
python -m tools.runtime.prepare checks --datasets nuswide coco2017 mirflickr --execute
```

通过 `tools.data_access.fixed_splits.fixed_split` 读取 `tools/data_access/gzsl_splits_v1` 和 `config/checks`。NUS-WIDE 21 类、COCO2017 80 类、MIRFlickr 24 类，各 3 折。每折固定 5000 条纯已见训练样本，查询含 2000 条纯已见和 2000 条含未见标签的样本。候选库为全部有效样本去掉查询，保留训练样本。

## 按需准备共享特征

CLIP 用作可选特征提取器或预训练骨干，不作为独立 baseline。原始图文方法可跳过冻结特征；需要不同骨干或粒度的方法自行适配。

```bash
python -m tools.runtime.prepare features --datasets nuswide coco2017 mirflickr --execute
python -m tools.runtime.prepare formats --datasets nuswide coco2017 mirflickr --models MDVAE --execute
```

formats 的 --models 只列需要的方法，可用
MSIH、JFSE、MDVAE、TZSHML、ZSDH_ACC。方法名称选择已有格式转换规则，不承诺对应方法适配完整。当前全局矩阵导出复用头特征缓存，仅使用全局表示时也会先产生头特征缓存，工具不自动删除它。

权重默认读取 ZS_CMR_CLIP_B16，缺失时提取器从固定的 OpenAI CLIP 来源获取并校验。也可提前提供相同文件；SHA-256 为
5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f。

## 正式目录与保留规则

路径相对于 ZS_CMR_DATA_ROOT：

| 目录                                   | 内容                                          |
|--------------------------------------|---------------------------------------------|
| raw/{dataset}/                       | 原始图片、文本、标注                                  |
| processed/{dataset}_base/            | 样本、文本、标签与原始行号                               |
| features/{dataset}_clip_heads/       | 头特征、全局特征及提取清单                               |
| processed/{dataset}_clip_global/     | 全局矩阵、行号、标签和按需生成的 MAT                        |
| processed/{dataset}_class_semantics/ | 类别语义                                        |
| features/{dataset}_tzshml/           | TZSHML 特征视图                                 |
| attributes/                          | 方法类别属性                                      |
| weights/                             | 预训练权重                                       |
| downloads/                           | 下载压缩包，解压内容完整且有来源备份后可由使用者清理                  |

v1 派生资源沿用上表目录，资源身份通过内容和元数据确定。不兼容的骨干或特征配置使用独立数据根目录，避免混用。实验输出写入
ZS_CMR_OUTPUT_ROOT/v1。

保留加载器使用的元数据、完成标记和续跑清单，不额外生成逐次验证
JSON。头特征提取可按完成记录续跑；基础整理和格式导出不承诺任意中断位置续跑，失败时保留现场。工具不自动清理原始数据、权重或已有产物。

仅复用已核验的 v1 冻结特征。核对全局行号、类别映射及标签，禁止从 v2 缓存补行。
