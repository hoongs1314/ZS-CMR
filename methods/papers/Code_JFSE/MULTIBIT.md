# JFSE-RH 多码长实验

保持当前 JFSE 网络、目标函数和随机超平面后处理。`bits` 只影响训练后的投影，不参与网络训练；因此复用三数据集各三折已经完成的 500 轮模型及其 512 维连续表示，避免为每个码长重复训练。

默认源批次：`/home/gmn/logs/JFSE/full/20261106T111158_853269Z`。默认码长 8、16、32、64、128 bit：新编码和评价 36 组，复用 64 bit 已有结果 9 组，最终汇总 45 组及对应三折均值。其他源批次可用 `--source-run` 指定，必须是同协议、完整成功的九组 JFSE-RH 实验。

## 仅预览

```bash
bash /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/run_multibit.sh --plan
```

默认也是计划模式：检查原实验状态、输入签名、固定划分、样本顺序、NPZ 形状、随机投影和既有评价；不创建实验目录，不启动编码、评价或训练。`--plan-output 新文件.json` 可显式保存计划。

## 后续执行入口（本次代码准备不执行）

```bash
bash /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/run_multibit.sh --launch
```

只选部分码长：

```bash
bash /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/run_multibit.sh --launch --bits 8 16 32 128
```

`--launch` 启动后台编码和评价，关闭终端后继续；不调用训练入口或优化器。使用已有 `zscmr_torch221` 环境的 NumPy/CPU 评价器，限制 BLAS 为两线程，无需 GPU。今后重新训练仍用原 `train_three_datasets.sh`，该入口的 `--bits` 单码长参数保持原样。

## 编码和评价约定

- 每个码长均使用 `RandomState(原 hash_seed).normal(size=(512, bits)).astype(float32)`，默认种子 2024。图文及查询/图库共用该码长的投影，严格沿用 `run_gzsl.py` 的点积和 `>0` 阈值（零取 -1）。
- 不从 128 位投影或编码截取前若干位。不同矩阵形状改变随机数的行布局；逐码长独立构造才能保持原单码长入口的行为。
- 每折在正式编码前完整复算原码长并逐元素核对原二值码；新码长只改变后处理，模型权重、输入、三折索引保持原样。
- 原 `codes.npz` 和训练结果只读；新 `codes.npz` 只保存行号和 int8 ±1 二值码，连续表示通过来源文件及 SHA-256 追溯，不重复复制。
- 完整 4000 查询对完整混合图库。沿用 `evaluate_codes.py` / `gzsl_metrics.py`：双向 MAP@50，AP 分母为 min(全部相关图库数,50)，并列按图库全局行号稳定排序；六个查询/语义分组和三折等权均值保持原口径。
- 连续余弦结果仍在原批次，不为每个 bit 重复评价。`int8` 文件用于现有评价器，并非压成每八位一字节的存储文件，不能用其文件大小声称理论存储压缩率。

## 日志与结果

- 日志：`/home/gmn/logs/JFSE/multibit/<UTC时间戳>/`
- 新编码：`Code_JFSE/outputs/multibit_<UTC时间戳>/<dataset>_foldN_<bits>bit/`
- `config.json` 记录码长、来源与输入 SHA-256；`source/` 和 `source_sha256.json` 保存实际执行代码快照。
- `master.log`、`events.jsonl`、逐组评价日志记录命令、开始/结束、退出码；`status.json` 记录当前组、PID、完成数和失败原因。
- `summary.csv` 含 dataset/bits/fold/direction/query_group/MAP@50/queries/origin，`results.json` 保留完整评价；原码长标为 `reused_existing`。
- 每组新输出含 `codes.npz`、`hash_projection.npy`、`run.json`、`metrics.json`；不覆盖原 64 bit 目录。失败即停止并保留部分产物；重新启动生成新批次，未实现续跑。

本次只进行静态、计划及小样本接口验证；完整其他码长的指标须待显式启动后取得。
