# v1 固定三折运行说明

本页补充[固定实验指南](../../零样本跨模态检索固定实验指导方案.md)。默认使用 v1 固定三折。v2 仅供规划，不继续实现或开展实验。已有 v2 代码、索引和结果独立保留，不与 v1 混用。新实验统一用种子 2026，每折一次，不复用旧选轮、模型、哈希头或压缩拟合参数。与旧种子结果比较时注明差异。

## 选择协议

在 ZS-CMR 根目录加载既有运行环境。以下命令只生成计划或核验资源，不训练。

```bash
source config/env.sh
python -B methods/papers/MSIH/run_experiment.py --protocol v1 --mode check --dataset mirflickr --fold 1 --bits 32
python -B methods/papers/MSIH/run_experiment.py --mode plan --dataset nuswide --fold 1 --bits 32
python -B -m tools.experiments.batch_rerun --protocol v1 --mode check --methods MSIH --datasets nuswide coco2017 mirflickr --bits 32 --output "$ZS_CMR_OUTPUT_ROOT/v1/msih_b32_check"
```

单次公共入口支持 MSIH、JFSE、MDVAE、DePro、PuXIM、TZSHML、ZSDH_ACC。仅在明确安排训练后才使用单折的 `--mode train` 或批量的 `--mode run`。批量入口沿用其方法清单，省略折号即按所选版本的全折执行。原作者脚本、旧队列快照、PuXIMH 自研分支及单独的外部消融脚本不自动随公共入口切换。

单次调用的 `--protocol` 优先于进程环境。两者均未指定时使用 v1。单次入口默认写入 `$ZS_CMR_OUTPUT_ROOT/v1/` 下的独立新目录。手动指定 v1 输出时，路径中必须有独立的 `v1` 目录。单独调用工具模块时使用命令前缀 `ZS_CMR_PROTOCOL=v1`，例如 `ZS_CMR_PROTOCOL=v1 python -B -m tools.experiments.msih_rerun --output "$ZS_CMR_OUTPUT_ROOT/v1/msih_plan"`。不要把该变量永久写入共享环境。直接复用计划的子命令时一并传递计划的 `environment`。

## 冻结划分与输入

| 数据集 | 类别 | 有效图文对 | 每折训练 | 每折查询 | 每折图库 |
|---|---:|---:|---:|---:|---:|
| NUS-WIDE | 21 | 190421 | 5000 | 4000 | 186421 |
| COCO2017 | 80 | 122218 | 5000 | 4000 | 118218 |
| MIRFlickr | 24 | 22483 | 5000 | 4000 | 18483 |

每个数据集 3 折。查询独立，2000 条查询含未见标签。图库为有效行去除查询，包含所有训练行。训练不含任何未见标签。读取 `tools/data_access/gzsl_splits_v1/<dataset>` 的原标签、类别映射与折文件，对照 `config/fixed_splits.json` 和 `config/checks/manifest.json` 验证。允许用 `ZS_CMR_V1_INDEX` 指向同一份发行包的其他副本。缺项、版本或签名不符直接终止。

文献优先使用作者配置。需要内层检查时，用 `config/checks` 中同折的 1000 条固定已见检查样本，独立于训练与外层查询。内层候选为原 5000 条训练行，内层训练排除含暂留类的样本。暂留查询用 `inner_query`，已见检查用 `inner_query_with_seen`，不得用正式查询选轮。正式阶段用原 5000 条从头训练。

MSIH 通过冻结 CLIP 按批取图文特征，仅在本阶段训练行选头。全局特征、类别语义和 TZSHML 的缓存目录沿用不带 `_v2` 的名称，不能从 v2 缓存补行。资源检查核对文件存在性和划分，实际特征解码及训练另行验证。

## 评价和留档

按已见、未见、纯未见、混合四口径分别评价 I2T 与 T2I。主评使用整库，报告 mAP@ALL、P@50、mAP@50，并列按期望计分。连续和 32 bit 补评沿用旧版的纯未见图库、剔除训练和检查行、逐未见类三项。每数据集对三折等权汇总，报告折间离散程度。模型和结果都须标清协议、索引身份与种子，先按版本写入完整归档，v1 展示表为 `文献阅读记录.xlsx`。`文献阅读记录-next.xlsx` 留存 v2 材料。
