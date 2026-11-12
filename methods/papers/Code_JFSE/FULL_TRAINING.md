# JFSE 三数据集一键完整训练

**本次只完成输入准备、脚本生成和非训练检查；未启动本脚本或任何训练任务。**

## 默认实验范围

| 数据集 | 候选样本 | 类别 | 训练/查询/图库（每折） | 折数 |
|---|---:|---:|---|---:|
| NUS-WIDE | 190421 | 21 | 5000 / 4000 / 186421 | 3 |
| COCO2017 | 122218 | 80 | 5000 / 4000 / 118218 | 3 |
| MIRFlickr | 22483 | 24 | 5000 / 4000 / 18483 | 3 |

共 9 组，按表中顺序、各 fold 1→2→3 串行运行，使用物理 GPU 0。每折独立初始化，默认 500 epochs、batch size 64、64 位哈希、模型种子和哈希种子均为 2024；每折 39500 个训练批次，每批 D 更新 5 次，随后 G/R/M 各一次。沿用原三折索引，模型种子与划分种子分别记录，不跨折继承模型。

未见合成批次默认匹配当前已见批次大小；损失权重 beta=0.0001、gamma=0.01、lambda=0.1。这些是当前适配初值，未调参。方法标记为 **JFSE + random-hyperplane hash，统一 CLIP 特征适配**，连续表示同时保留。

## 一键启动（会真正开始训练，本次未执行）

```bash
bash /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/train_three_datasets.sh
```

无需先激活 Conda；脚本明确使用 `jfse_tf215_gpu` 训练、`zscmr_torch221` 评价。入口先核验全部输入，再输出后台 PID、日志目录及结果目录；关闭终端后任务继续运行。未修改 `CUDA_VISIBLE_DEVICES`，如调用环境已有该变量，需先取消以保持物理 GPU 编号。

可覆盖预算和码长，例如下面仍执行三数据集各三折，但改成 200 轮、32 位：

```bash
bash /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/train_three_datasets.sh --epochs 200 --bits 32
```

`--batch-size`、`--unseen-batch-size`、`--seed`、`--hash-seed`、`--beta-da`、`--gamma-adv`、`--lambda-cyc` 也可显式覆盖。脚本不自动选“最好轮次”，只使用指定预算完成后的模型；不使用查询集调参。

## 仅核验与预览（不训练）

```bash
/home/gmn/miniconda3/envs/jfse_tf215_gpu/bin/python -B \
  /home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/run_full_experiments.py --plan
```

Python 入口默认就是计划模式，只有显式 `--launch` 才启动训练。Shell 入口自带 `--launch`，不要用它做试运行。`--plan` 核验三数据集的完整输入哈希、形状、类别语义列映射、三折索引和已见/未见隔离，展示 9 组未来命令；不导入 TensorFlow，也不创建子进程或训练输出目录。可用 `--plan-output 路径.json` 保存核验后的计划。

## 自动执行与日志留痕

每次启动使用唯一 UTC 时间戳，创建：

- 日志：`/home/gmn/logs/JFSE/full/<run_id>/`
- 训练产物：`/home/gmn/codes/ZS-CMR/methods/papers/Code_JFSE/outputs/full_<run_id>/<dataset>_fold<fold>/`

日志目录包含：

| 文件 | 内容 |
|---|---|
| `config.json`、`launch.json` | 完整超参数、三数据集输入签名、启动命令、解释器、PID 和时间 |
| `source/`、`driver.py`、`source_sha256.json` | 模型、评价器、指标代码及环境锁定清单快照；任务实际执行快照内代码 |
| `commands.json` | 9 组训练和评价的准确参数列表 |
| `worker.pid`、`status.json` | 编排 PID、当前子进程/阶段、已完成组数、最终状态和错误 |
| `master.log`、`events.jsonl` | 总进度与逐阶段开始/结束时间、命令、退出码 |
| `logs/gpu_preflight.log` | 正式训练前的 GPU 小矩阵及构图自检 |
| `logs/<dataset>_foldN_train.log` | 该组训练 stdout/stderr；逐批目标及 seen/unseen/zero 分项损失 |
| `logs/<dataset>_foldN_evaluate.log` | 该组完整查询和图库的评价日志 |
| `results.json`、`summary.csv` | 已完成各折的结果；某数据集三折完成后追加三折均值 |

每组训练产物包含 TF 检查点、`run.json`、`codes.npz`（连续表示和二值码）、预处理缩放参数、共享随机投影及 `metrics.json`。评价同时给出汉明与连续余弦结果，图搜文/文搜图分别统计 overall、seen/unseen semantics、pure seen/unseen、mixed 的 MAP@50；三折均值为折间等权平均。

查询使用完整的 4000 条，面对完整混合图库；AP 分母为 `min(全部相关图库数,50)`，汉明并列按全局行号排序。混合查询同时参与已见和未见语义报告。没有 smoke 截断。

输入核验、GPU 自检、任一训练或评价失败时停止后续组，写入 `failed`/`interrupted` 状态，保留现有日志与产物；不覆盖旧批次。文件锁阻止本入口同时启动两套任务。脚本不会停止其他人的 GPU 任务，也不会自动等待空卡。当前模型入口仅在该折完整训练及编码后保存最终检查点；中途失败需重新运行该折，脚本未实现断点续训。

查看进度时，使用启动时打印的实际日志目录：

```bash
tail -f /home/gmn/logs/JFSE/full/<run_id>/master.log
cat /home/gmn/logs/JFSE/full/<run_id>/status.json
```

训练耗时和显存峰值尚未实测。此前已通过 GPU 0 矩阵运算及 21/80 类模型构图；本次未执行真实批次前向、优化器更新或端到端训练。脚本的计划核验和语法检查不提供收敛或指标保证。
