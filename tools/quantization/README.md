# 独立乘积量化模块

`ProductQuantizer` 接收二维连续特征，提供 `fit`、`encode`、`decode`、`adc`、`save/load`。不导入网络、ITQ、后置哈希入口或评价器。拟合需 NumPy 与 scikit-learn；编码和查表只需 NumPy。每个子空间使用固定种子的 K-means++，单次初始化、最多50次迭代。支持2至256个码字，编码以 uint8 保存；非256码本时实际字节存储仍为每子空间1字节。

```python
from tools.quantization import ProductQuantizer
pq = ProductQuantizer(subspaces=4, centroids=256, seed=2024).fit(train_features)
gallery_codes = pq.encode(gallery_features)
distances = pq.adc(query_features[:16], gallery_codes)
```

`itq_adapter.ITQProjection` 是独立可选适配器，只读取已有 NPZ 中的 `mean/pc/rotation`，输出 `(x-mean) @ pc @ rotation`，不取符号、不重新拟合ITQ。调用者须沿用原ITQ输入的归一化。

ADC使用未量化查询与量化后的候选之间的平方欧氏距离，float64逐子空间查表累加。查询以小批量传入，避免创建全量查询乘候选库矩阵。码字编号不使用汉明距离。

模块不负责划分数据；调用者只能传入协议允许的训练特征拟合码本。模型参数保存拒绝覆盖已有文件。

验证：`python -B -m unittest tools.quantization.test_pq -v`。
