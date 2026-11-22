# 数据来源与处理

本文件维护原始来源、处理命令、目录及资源生命周期。先完成[公共初始化](runtime_setup.md)，在仓库根目录加载 config/env.sh 后执行。

## 原始来源

| 数据集           | 原始来源                                                                                          | 使用内容                                |
|---------------|-----------------------------------------------------------------------------------------------|-------------------------------------|
| NUS-WIDE      | [新加坡国立大学](https://lms.comp.nus.edu.sg/wp-content/uploads/2019/research/nuswide/NUS-WIDE.html) | 图片、81 类标注、图片名单和 1k 用户标签；代码选择固定 21 类 |
| COCO2017      | [COCO 官方](https://cocodataset.org/#download)                                                  | train/val 图片、instances 与 captions   |
| MIRFlickr-25K | [莱顿大学](https://press.liacs.nl/mirflickr/mirdownload.html)                                     | 25K 图片、用户标签、v080 的 24 类标注           |

本项目三折由上述原始数据生成，不是原始提供方发布的划分。实现为 [prepare_datasets.py](../../tools/data_access/prepare_datasets.py)
和 [make_fixed_splits.py](../../tools/data_access/make_fixed_splits.py)
，固定内容签名为 [fixed_splits.json](../../config/fixed_splits.json)。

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

## 整理三个数据集与生成固定三折

```bash
python -m tools.runtime.prepare base --datasets nuswide coco2017 mirflickr --execute
python -m tools.runtime.prepare splits --datasets nuswide coco2017 mirflickr --execute
```

base 整理样本、文本、标签，不复制图片；输出目录必须为空，已有完整资源直接复用。

splits 优先复用 processed/{dataset}_splits；目录不存在时优先导入 ZS_CMR_SPLIT_SOURCE/{dataset}，否则从基础数据确定性生成。固定参数为每折训练
5000、两类查询各 2000、三折划分种子 2024/2025/2026。生成器落盘前核对全部标签、类别映射及索引数组的内容签名，不一致立即停止。更换训练种子不改变划分。

没有现有三折文件时，也可直接执行完整生成命令：

```bash
for dataset in nuswide coco2017 mirflickr; do
  python -m tools.data_access.make_fixed_splits --input "$ZS_CMR_DATA_ROOT/processed/${dataset}_base" --output "$ZS_CMR_DATA_ROOT/processed/${dataset}_splits" --train-size 5000 --queries-per-pool 2000 --seed 2024 || break
done
```

不要对已存在的三折目录重复运行直接生成命令。科学定义由[固定实验指导方案](../../零样本跨模态检索固定实验指导方案.md)维护。

## 恢复公共检查名单

仓库 `config/checks` 保存原有 checks-v1.1.2 的九折冻结名单和内容签名，直接复用已有1000个检查样本与暂留类别，不重新抽样。先完成固定三折，再执行：

```bash
python -m tools.runtime.prepare checks --datasets nuswide coco2017 mirflickr --execute
```

输出为 `ZS_CMR_CHECKS_ROOT/{dataset}/fold_1.npz` 等（默认 `~/datasets/checks`）。已有文件只核对内容，不覆盖；缺失折从仓库恢复。核对包括正式索引身份、1000个纯已见检查样本、与训练/最终查询的隔离、已见类别覆盖、暂留类排除及相关候选覆盖。固定作者配置的文献不因名单存在而增加选参训练；名单也供统一补充评价复用。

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
| processed/{dataset}_splits/          | 类别映射、labels_task.npy、fold_1/2/3.npz、协议和完成标记 |
| features/{dataset}_clip_heads/       | 头特征、全局特征及提取清单                               |
| processed/{dataset}_clip_global/     | 全局矩阵、行号、标签和按需生成的 MAT                        |
| processed/{dataset}_class_semantics/ | 类别语义                                        |
| features/{dataset}_tzshml/           | TZSHML 特征视图                                 |
| attributes/                          | 方法类别属性                                      |
| weights/                             | 预训练权重                                       |
| checks/                              | 实际开展内层选参时使用的固定名单                            |
| downloads/                           | 下载压缩包，解压内容完整且有来源备份后可由使用者清理                  |

目录名不附研究迭代版本；资源身份通过内容和元数据确定。不兼容的骨干或特征配置使用独立数据根目录，避免混用。实验输出写入
ZS_CMR_OUTPUT_ROOT。

保留加载器使用的元数据、完成标记和续跑清单，不额外生成逐次验证
JSON。头特征提取可按完成记录续跑；基础整理和格式导出不承诺任意中断位置续跑，失败时保留现场。工具不自动清理原始数据、权重或已有产物。
