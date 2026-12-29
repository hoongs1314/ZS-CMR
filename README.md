# ZS-CMR：零样本跨模态检索

默认使用 [v1 固定三折](docs/configuration/protocol_v1.md)。v2 仅供规划，既有材料独立保留，不用于当前实验。

后续零样本图文检索的内层检查、选头、正式训练、消融和后置拟合统一使用种子 2026，每折一次。禁止沿用旧训练种子和旧模型。固定 v1 划分及生成种子保持不变。

项目提供公共数据准备、v1 固定划分、资源配置、方法对接与评价代码。当前公共环境为 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、CUDA 运行库 12.1、NumPy 1.26.4；完整版本和安装命令见[公共初始化](docs/configuration/runtime_setup.md)。文献附加依赖与改造由各方法文档维护。

## 默认实验协议 v1

通过 `tools.data_access.fixed_splits.fixed_split` 读取 `tools/data_access/gzsl_splits_v1` 和 `config/checks`。NUS-WIDE 21 类、COCO2017 80 类、MIRFlickr 24 类，各 3 折。每折固定 5000 条纯已见训练样本，查询含 2000 条纯已见和 2000 条含未见标签的样本。候选库为全部有效样本去掉查询，保留训练样本。

| 数据集 | 类别 | 有效图文对 | 每折训练 | 每折查询 | 每折候选库 |
|---|---:|---:|---:|---:|---:|
| NUS-WIDE | 21 | 190421 | 5000 | 4000 | 186421 |
| COCO2017 | 80 | 122218 | 5000 | 4000 | 118218 |
| MIRFlickr | 24 | 22483 | 5000 | 4000 | 18483 |

在仓库根目录只读核验三折划分并生成单次计划。以下命令不训练。

```bash
python -B -m tools.runtime.prepare checks --datasets nuswide coco2017 mirflickr --execute
python -B methods/papers/MSIH/run_experiment.py --mode plan --dataset nuswide --fold 1 --bits 32
```

默认输出在 `runs/v1`。自定义输出路径须包含独立的 `v1` 目录。执行前核对计划的协议、索引、折号和种子，避免旧环境变量覆盖默认值。详见[接入约定](tools/data_access/README.md)。[v2 划分规划](docs/configuration/protocol_v2_plan.md)和仅支持 v2 的独立脚本不作为当前执行入口。

从[公共初始化](docs/configuration/runtime_setup.md)开始，按[数据说明](docs/configuration/datasets.md)
取得原始数据并运行处理代码，再按[方法对接](docs/configuration/method_integration.md)连接目标文献。

| 目录          | 内容               |
|-------------|------------------|
| config/     | 配置示例与固定数据内容签名    |
| methods/    | 文献、自研方法和独立入口     |
| tools/      | 公共数据和实验工具        |
| evaluation/ | 公共评价接口           |
| docs/       | 使用文档             |
| runs/       | 本机实验产物，不随 Git 提供 |
| archive/    | 归档源码和实验资产        |

科学协议以[固定实验指导方案](零样本跨模态检索固定实验指导方案.md)为准，文档职责见[文档索引](docs/README.md)
。服务器归档资源见[资产说明](docs/configuration/server_layout.md)。原始数据、权重和实验产物不随 Git 下载。
