# 数据集划分

## 数据集

输入为 `prepare_datasets.py` 生成的基础处理目录。

| 数据集 | 类别 | 文本 | 参与划分的样本 |
|---|---|---|---|
| MIRFlickr | 24 类 | Flickr 标签 | 有标签且文本非空 |
| NUS-WIDE | 常用 21 类 | 1,000 维标签词表对应文本 | 含常用类别且文本非空 |
| COCO | 80 类 | 图片描述 | 有标签且描述非空 |

## 处理方式

类别分成 A/B/C，三折分别以 A、B、C 为未见组，其余两组为已见组。

- NUS-WIDE：按类别名字母顺序分为 7/7/7 类。
- COCO：按类别名字母顺序分为 27/27/26 类。
- MIRFlickr：使用以下固定分组，将存在标签包含关系的类别放在同组。

| 组 | MIRFlickr 类别 |
|---|---|
| A | animals, bird, car, dog, flower, plant_life, transport, tree |
| B | baby, female, food, indoor, male, night, people, portrait |
| C | clouds, lake, river, sea, sky, structures, sunset, water |

每折抽取 5,000 个纯已见训练样本；查询为 2,000 个纯已见样本和 2,000 个含未见类样本。混合样本保留全部标签，不进入训练。其余样本组成统一检索库，包含训练样本。

所有已见类别必须在训练集中有样本。输出为三折索引 `fold_*.npz`、任务标签 `labels_task.npy`、类别分组和处理报告。样本索引对应基础目录中的 `samples.jsonl` 行号。

## 运行命令

环境需要 Python 3.10+ 和 NumPy。在脚本目录执行，输入路径按实际位置修改，输出使用新的空目录。

```bash
python make_gzsl_splits.py \
  --input /home/gmn/datasets/processed/mirflickr_base_v1 \
  --output /home/gmn/datasets/processed/mirflickr_gzsl_v2

python make_gzsl_splits.py \
  --input /home/gmn/datasets/processed/nuswide_base_v1 \
  --output /home/gmn/datasets/processed/nuswide_gzsl_v2

python make_gzsl_splits.py \
  --input /home/gmn/datasets/processed/coco2017_base_v1 \
  --output /home/gmn/datasets/processed/coco2017_gzsl_v2
```
