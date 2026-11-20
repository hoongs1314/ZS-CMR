**当前文本默认改为已有 CLIP 512维缓存；原文空间区域机制及原图骨干微调保留，详见 [接入说明](clip_usage.md)。下文 BERT
描述属于此前可选配置。**

# 数据契约

本页适用于保留的原论文/模拟入口 `train.py`、`evaluate.py`。后续统一三折实验使用 `train_gzsl.py`、`evaluate_gzsl.py`
和 [固定基准说明](gzsl_usage.md)，直接引用已有基础数据和划分文件，不转换成这里的单标签NPZ。

训练与评价使用同一份 `.npz` 归档，以 `numpy.savez_compressed` 写入，不含 pickle/object 数组。所有图像/区域、标签和样本 ID
必须按行对应。字符串用 NumPy Unicode 数组。

## 公共字段

| 字段                 | 形状/类型                | 含义                                            |
|--------------------|----------------------|-----------------------------------------------|
| `class_text`       | float32 `[C,Dt]`     | 每个类别名称的文本向量                                   |
| `class_attributes` | float32 `[C,K]`，值0/1 | 类别属性向量；训练仅使用 seen 行                           |
| `seen_ids`         | int64 `[S]`          | 已见类别的全局 ID；此顺序决定 CAR 的类别轴                     |
| `unseen_ids`       | int64 `[U]`          | 未见类别 ID，也是评价查询顺序                              |
| `train_labels`     | int64 `[Ntrain]`     | 训练图像全局类别 ID，仅可属于 seen_ids                     |
| `gallery_labels`   | int64 `[Ngallery]`   | 检索图像类别 ID，仅可属于 unseen_ids                     |
| `train_ids`        | Unicode `[Ntrain]`   | 唯一、可追溯的训练图像 ID                                |
| `gallery_ids`      | Unicode `[Ngallery]` | 唯一、可追溯的检索图像 ID，与 train_ids 不重复                |
| `data_kind`        | Unicode 标量           | 如 `synthetic_attribute_composition` 或真实数据来源标记 |

全局类别 ID 为 0 到 C−1；已见/未见互斥并完整覆盖。每个已见类有训练样本，每个未见类有检索样本。训练前校验形状、有限数值、样本对应、二值属性与类别隔离。类别属性可用于构造人工数据，真实数据则必须由数据集公开标注取得。

## 两种视觉输入，二选一

**区域特征模式**：提供 `train_instances: float32[Ntrain,M,Dv]` 与 `gallery_instances: float32[Ngallery,M,Dv]`。默认 AwA 尺寸
M=64，Dv=2048。每行代表图像内空间区域，不接受复制全局图像向量伪装成区域特征。固定特征不能参与视觉骨干微调，应在数据来源记录中说明提取模型、权重、层、预处理和冻结状态。

**原图模式**：以 `train_images: Unicode[Ntrain]` 和 `gallery_images: Unicode[Ngallery]` 替代上面两个区域字段。每项为绝对路径，或相对于
NPZ 文件所在目录的路径。图像经 RGB 转换和 torchvision Inception v3 官方确定性预处理，得到 299×299
输入。原图训练入口要求显式提供通用预训练权重选项，并把视觉骨干与哈希网络共同优化。

不同时提供两种视觉输入。图像内容与路径对应关系需由数据整理者核验；代码只能检验记录层面的配对和类别隔离。

## 真实数据准备示意

```python
from pathlib import Path
import numpy as np

# 以下变量须来自已核实的真实标注、官方划分和文本向量，不填入随机占位数据。
Path("data").mkdir(exist_ok=True)
np.savez_compressed(
    "data/awa_images.npz",
    train_images=np.asarray(train_image_paths, dtype=str),
    gallery_images=np.asarray(unseen_image_paths, dtype=str),
    train_labels=np.asarray(train_class_ids, dtype=np.int64),
    gallery_labels=np.asarray(unseen_class_ids, dtype=np.int64),
    train_ids=np.asarray(train_sample_ids, dtype=str),
    gallery_ids=np.asarray(unseen_sample_ids, dtype=str),
    class_text=np.asarray(category_word_vectors, dtype=np.float32),
    class_attributes=np.asarray(binary_category_attributes, dtype=np.float32),
    seen_ids=np.asarray(official_seen_class_ids, dtype=np.int64),
    unseen_ids=np.asarray(official_unseen_class_ids, dtype=np.int64),
    data_kind=np.asarray("AwA_official_split_with_documented_features"),
)
```

这段仅说明归档字段，不是已经下载或整理好 AwA 的声明。图像路径、全局类别 ID 和词向量行顺序必须一致。

## 原文数据协议

- AwA：50 类、85 类别属性；40 类训练，10 类未见检索。原文报告训练 24,295 张、未见 6,180 张。
- SUN Attribute：717 类、102 属性；707 类训练、10 类未见。原文类别属性按图像属性均值向上取整生成；需匹配其划分与标注版本。
- ImageNet：用排除10个重叠类别后的 AwA 40 类训练，100 个 ImageNet 动物类作未见集。与普通 ImageNet 分类训练协议不同。

本次选定跨模态 TBIR，查询是每个未见类别名称。未见类别属性在 NPZ 中可存放以保持完整类别表，但训练与预测均不读取这些属性作为输入；评价只读取未见类别的文本向量和相关性类别标签。
