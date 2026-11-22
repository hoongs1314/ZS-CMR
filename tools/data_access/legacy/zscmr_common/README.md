# zscmr_common：共享全局特征、类别语义与评价

服务 JFSE 和 ZSDH-ACC 的共同输入；MSIH 保留其原有头级特征接口。目录总览与协议见 [上级 README](../README.md)。

| 文件                            | 用途                                          | 对应项目                                    |
|-------------------------------|---------------------------------------------|-----------------------------------------|
| `prepare_common.py`           | 核验固定索引与完整 MSIH 缓存，导出 NPY/MAT 全局特征           | JFSE、ZSDH-ACC                           |
| `extract_class_semantics.py`  | 由类别名称提取冻结 CLIP 512 维向量                      | JFSE、ZSDH-ACC                           |
| `evaluate_codes.py`           | 读取 NPZ/MAT 二值码，统一混合图库 MAP@50；JFSE 同时报连续余弦结果 | JFSE、ZSDH-ACC；复用 MSIH `gzsl_metrics.py` |
| `expected_server_splits.json` | 本轮核验的服务器固定文件 SHA-256                        | 三种方法共同数据协议                              |
| `expected_splits.json`        | 本地备份文件原始 SHA-256，留作对照，不是服务器导出参数             | 来源核对                                    |
| `split_comparison.json`       | 两端逐数组、类别与标签核对记录                             | 来源核对                                    |
| `validation/`                 | 本轮部署与验证脚本，属于审计材料；部分入口会创建输出，不应重复无条件执行        | 三种方法                                    |
| `_sources/`                   | 本次下载的 ZSDH 原始源码包                            | ZSDH-ACC                                |

公共 Python 工具使用 `torch221`（Python 3.12.16、PyTorch 2.2.1+cu121、NumPy 1.26.4）。`prepare_common.py` 只接受新输出目录；成功后写 `report.json`
，失败目录不视为完整材料。类别语义提取同样只写新目录。

```bash
conda activate torch221
cd /home/gmn/codes/dataset_extra/zscmr_common
python -B extract_class_semantics.py \
  --splits ~/datasets/processed/coco2017_splits \
  --checkpoint ~/codes/ZS-CMR/MSIH/feature_prep/weights/ViT-B-16.pt \
  --output ~/datasets/processed/coco2017_zscmr_class_semantics_NEW \
  --device cuda:0
```

当前已有 `*_class_semantics`，正常使用不必重新提取。所用权重、模板、类别顺序与归一化状态见输出 `metadata.json`。

评价器默认要求完整查询与图库；只有显式 `--smoke` 才允许其子集。烟雾指标保存在独立日志目录，不混入正式结果。共同协议的 AP
分母、混合查询归属和并列排序详见上级 README。

验证脚本依赖本轮已有的输出和固定路径，供追溯本次执行使用；后续试验使用各项目正式 `run_gzsl` 入口及新的输出路径。
