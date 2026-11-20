# AG-MIH：固定三折图文 GZSL 适配

论文：**Attribute-Guided Multiple Instance Hashing Network for Cross-Modal Zero-Shot Hashing**，Lingyun Song 等，IEEE TMM
25 (2023), 5305–5318，DOI：[10.1109/TMM.2022.3190222](https://doi.org/10.1109/TMM.2022.3190222)。

本项目依据论文重建，非作者源码。当前主要入口迁移到项目提示词第14节：NUS-WIDE 21类、COCO2017 80类、MIRFlickr
24类的固定三折多标签图文基准。模型保留 CAR、TTA、共享模态 ATH 与五流结构，新增样本级文本、训练文本属性代理和双向 GZSL 评价。

当前默认输入为 **Inception v3 原图区域 + 已有 CLIP ViT-B/16 的512维文本向量**
，三折固定划分不变。先阅读 [CLIP 缓存接入说明](docs/clip_usage.md)。BERT、模拟数据与 AwA 路径保留为可选对照。

**验证状态：已在物理 GPU 0 完成 MIRFlickr
第1折的1轮属性预训练＋1轮联合训练及完整库双向评价，并核验参数更新、有限值和排名重算一致。短程模型存在文本编码低多样性，完整三数据集训练尚未启动；短程指标不作为正式对比结果。
** 原始公式解释仍见 [论文映射](docs/paper_mapping.md)，适配与证据范围见 [GZSL 迁移说明](docs/gzsl_migration.md)。

## 本次修复状态

已修正 ATanh 的倒数平方误读；新训练显式记录激活模式，旧检查点仍按旧计算评价。新增 `refinement_alignment_weight` 开关，在每个
HRN 上持续计算现有跨模态损失，默认0保留无 HRN 对齐的对照路径。此项为已说明的适配修改，不宣称原作者实现。此前短训结果使用旧
ATanh，保留作为历史诊断。2026-11-06 已在 GPU0 完成正确公式下的固定4轮受控短训：新增 HRN 对齐缓解了末级编码集中，但未通过预设验收，完整训练仍未启动。

具体修改、检查及实验停点见 [修复说明](docs/hrn_alignment_repair.md)。

**最新运行状态（2026-11-06 23:36）：完整批次在MIRFlickr第3折完成12轮后因SIGSEGV中断；前两折训练、评价和独立复核已完成，COCO2017及NUS-WIDE未启动。恢复入口
`resume_all_gpu0.sh` 已通过预览，等待用户确认启动；崩溃根因尚未定位。**

用户随后明确授权继续完整训练，不再以短训通过为启动前提。本轮一键入口 `train_all_gpu0.sh` 使用
`configs/gzsl_alignment_repair.json`
：32位、HRN对齐权重15、10轮属性＋10轮基础对齐＋20轮联合训练，保留训练诊断。MIRFlickr、COCO2017、NUS-WIDE各3折在物理GPU0串行训练，使用最后检查点评价统一库双向MAP@50并汇总；不按查询指标选轮次。短训未通过记录保留，完整结果标为当前适配版本。

## 统一基准入口

先阅读 [CLIP 缓存接入说明](docs/clip_usage.md)，通用训练评价参数见 [固定基准使用说明](docs/gzsl_usage.md)
。这是当前后续实验的默认路径；下面的旧模拟/AwA命令保留用于原论文路径的诊断与对照，不替代统一基准。

| 文件                           | 用途                               |
|------------------------------|----------------------------------|
| `check_protocol.py`          | 只读核验固定文件指纹、9个划分及基础样本映射           |
| `prepare_gzsl_clip_text.py`  | 默认：核验并原样整理已有 CLIP 文本缓存，不运行编码器    |
| `prepare_gzsl_text.py`       | 可选 BERT 对照：重新编码原始文本              |
| `train_gzsl.py`              | 每折独立两阶段训练，只使用固定5000个纯已见样本        |
| `evaluate_gzsl.py`           | I2T/T2I，统一库已见/未见语义、分组诊断及独立分域对照   |
| `run_gzsl.py`                | 三折串行训练与评价；默认预览命令，`--execute` 才运行 |
| `summarize_gzsl.py`          | 核验条件一致后汇总三折均值                    |
| `configs/protocol_lock.json` | 锁定既有类别映射、索引和标签的 SHA-256          |

已有单折入口默认 `--device cuda:1`；本轮用户已授权服务器物理 GPU 0，实际命令显式指定 `--device cuda:0`，新增一键入口固定使用
GPU 0。单卡串行，不重映射设备，不回退 CPU。

## 延后初始化的受控对照

用户已批准验证“属性预训练→基础流图文对齐→复制基础流参数→联合细化”的重建方案。原 `configs/gzsl.json`
和一键完整训练入口的默认设置保留；对照完成前不自动切换正式实验设置。

```bash
python compare_refinement_init.py --device cuda:0 --output runs/init_comparison --execute
```

默认在 MIRFlickr 第1折运行1轮属性预训练、1轮基础流对齐，再从同一 `shared/alignment.pt` 分别启动两组1轮联合训练。`control`
使用属性阶段末的 CAR/TTA/ATH 初始化细化流，`delayed` 使用对齐阶段末参数；两组共享当前基础流、骨干、随机状态、样本顺序和全新
Adam 设置，细化流 TTA 仍冻结。基础流对齐阶段仅组合已有属性损失和跨模态损失，联合阶段的完整损失公式保持不变。

每组初始化时记录参数摘要和随机状态摘要，逐轮记录样本顺序；`controlled_conditions.json`
核验一致性。诊断只使用固定5000条训练文本和32个训练图像，记录编码多样性及正负图文分数。固定训练结束后分别进行相同的全库评价，结果保留在
`comparison_summary.json`，不依据查询指标选轮次或调参。

`configs/gzsl_delayed_short.json` 为1＋1＋1轮对照配置；`configs/gzsl_delayed.json` 为待验证后的10＋10＋20轮候选配置，阶段预算属于本项目的重建选择。
`--stop-after-alignment` 保存共同前缀，`--resume-alignment` 仅恢复到联合阶段起点，不是任意中断点续训。

### 已完成的短程对照结果（2026-11-06）

物理 GPU 0、MIRFlickr 第1折、固定1＋1＋1轮；代码版本 `8470733`。共同基础流、骨干、随机状态、样本顺序、训练预算及共同前缀均核验一致；复制参数摘要、冻结
TTA、权重有限值检查通过，保存的双向排名与 MAP@50 独立重算完全一致。

| 最后细化流的5000条训练文本诊断 | 属性阶段复制 |  对齐后复制 |
|-------------------|-------:|-------:|
| 联合训练开始时不同编码数      |      3 |   1006 |
| 联合训练结束时不同编码数      |     26 |     36 |
| 结束时最常见编码占比        | 75.44% | 95.76% |
| 结束时恒定位数（32位）      |     27 |      0 |

| MAP@50（统一检索库） |   属性阶段复制 |    对齐后复制 |
|---------------|---------:|---------:|
| I2T 已见语义      | 0.375456 | 0.221055 |
| I2T 未见语义      | 0.057006 | 0.132529 |
| T2I 已见语义      | 0.191078 | 0.347133 |
| T2I 未见语义      | 0.149150 | 0.167146 |

延迟初始化改善了起始编码多样性，但联合训练后仍高度集中，尚未满足启动完整实验的条件。零恒定位也会伴随多数样本同码，后续诊断须同时检查编码占比。上述指标仅用于记录固定短程对照，不作为正式三折结果；默认完整训练配置未切换，九折训练未启动。

服务器完整记录：`runs/init_comparison_gpu0_20261106_190510_274613/`。原对照首次运行在联合阶段启动后发生 SIGSEGV，保留在
`control/`；同配置重试完成于 `control_trace/`，异常原因尚未定位。延迟组在 `delayed/`；`comparison_recovery.json` 记录恢复过程，
`comparison_summary.json` 保存最终两组结果。

### 退化原因诊断（2026-11-06）

本次先核对 Fig. 2、式 (15)–(18) 及实际梯度路径，再运行限定诊断；没有修改原训练目标、属性代理、划分或正式配置。新增
`diagnose_refinement.py` 与 `trace_refinement.py`，均只使用训练集，设备为物理 GPU 0。

- **零更新诊断**：同样的前64条训练图像（2批）与全部5000条训练文本，对两种初始化及两组末轮状态分别检查。骨干使用 eval
  模式并分离视觉特征；只分析属性/哈希头梯度，不将该数值当作完整训练模式轨迹。模型状态摘要前后相同。记录在原对照目录的
  `gradient_diagnosis.json` 和 `gradient_evidence_diagnosis.json`。
- **20步原路径追踪**：从共同 `alignment.pt`
  恢复延迟初始化，保持原始全部损失、Adam、学习率、训练模式及样本顺序；执行20步即停止。初始基础流/骨干/细化流与既有延迟组吻合，全轮样本顺序摘要与原157步日志一致，前20步顺序独立复核一致。原检查点及冻结
  TTA 未变。结果为 `trace_20/trace.json`，未保存或替换正式模型。

| 联合更新步数 | 不同文本编码数（5000条） | 最常见编码占比 |
|--------|---------------:|--------:|
| 0      |           1006 |  15.86% |
| 1      |            401 |  48.60% |
| 2      |            166 |  64.10% |
| 5      |            115 |  38.08% |
| 10     |             70 |  78.82% |
| 20     |             65 |  49.12% |

**确定的更新路径。** 四个细化流的文本哈希输出均不直接进入训练损失；其 TTA 冻结，ATH
则仅由各自图像去相关项更新。固定文本的二值编码在最初几步已明显改变；编码占比并非单调变化，连续值的样本间标准差也未同步趋零。因而应同时观察二值分区、连续分布与检索约束，不能只以恒定位或连续方差作为判据。

**输入差异。** 在对齐后复制起点，两个固定批次的基础流图像 ATH
输入均值为0.0118–0.0119，细化流为0.7526–0.7617，细化流文本为0.0147–0.0186。参数复制相同并未复制图像侧的输入分布。该差异来自当前对式 (
11) 与 Fig. 2 的解释，不能直接定为作者实现错误。

**伪监督和梯度。**
训练文本属性代理有1662/5000条全零。延迟组末轮两个固定批次的区域伪属性全零率为70.46%与74.90%，所有类别兼容度并列时当前实现选第一个类别。只有15.42%与13.64%的区域对两端均有非零伪属性；涉及无伪属性区域的去相关
ATH 梯度范数为554/496，有效区域对为120/62。但两部分方向几乎一致（余弦0.998/0.998），初始化处也超过0.995。故单独剔除无效对不保证改正更新方向。

延迟组起点去相关 ATH 梯度与仅用于诊断的图文对齐梯度夹角余弦为−0.194/−0.180；末轮为正，不能声称整个训练过程中两者始终冲突。末轮去相关项对
CAR 的梯度范数约为属性项的21.0/15.8倍，夹角余弦−0.574/−0.458。前者说明损失竞争需检查梯度，后者是两个固定批次的局部证据，未覆盖全部训练样本或
Adam 轨迹。

**后续边界。** 本轮未发现足以直接修成“原作者实现”的确定性索引/求和错误。独立细化 ATH、冻结 TTA
与缺少细化流直接跨模态约束属于当前重建选择；词汇代理与全零属性处理属于本项目适配。下次修复验证须先明确单一修改及其是否改变论文方法，再给固定起点、预算和停止条件；暂不凭本次局部梯度调学习率、改损失系数、共享参数或启动九折训练。

## 三数据集一键训练与日志

先完成编码退化问题的处置并确定正式运行设置，再执行以下入口。当前仅交付脚本，尚未启动完整训练。

```bash
bash train_all_gpu0.sh
```

使用服务器现有 `torch221` 环境，默认物理 GPU 0、32位区域码、batch 32、每折10轮属性预训练＋30轮联合训练。依次运行
MIRFlickr、COCO2017、NUS-WIDE，每套数据分别独立训练第1/2/3折并做统一库 MAP@50 双向评价，共9次训练和9次评价。脚本不修改原论文公式或根据查询指标选择模型。

启动后显示 PID、总日志和输出目录，断开终端后继续运行。总日志在
`/home/gmn/logs/AG-MIH-reproduce/full_three_datasets_gpu0_<时间戳>.log`；模型和结果在
`runs/full_three_datasets_gpu0_<时间戳>/`。`PYTHON_BIN` 和 `LOG_ROOT` 可覆盖环境解释器和日志根目录。

每个阶段的完整输出、命令、PID、起止时间和退出码另存 `logs/`；`run_manifest.json` 记录代码提交、配置、路径和各阶段状态；
`working_tree.patch` 保留本项目已有改动快照。任一阶段失败立即停止，不继续运行后面的折或数据集。失败排查后重新运行会创建新目录，本入口不自动恢复中断训练。

每折保存 `last.pt`、`train.jsonl`、评价指标、检索排名和 `evaluation/code_diagnostics.json`
；编码诊断记录不同编码数和恒定位数，不用于选择检查点。每套数据完成后生成 `summary.json`，全部完成后生成 `summary_all.json`
。总日志以 `SUITE_EXIT_STATUS 0` 且清单状态为 `completed` 表示完整成功。

仅查看完整命令而不运行：

```bash
python run_all_gzsl.py --output runs/preview --device cuda:0
```

服务器已实测的环境为 Python 3.10、PyTorch 2.2.1+cu118、torchvision 0.17.1、NumPy
1.26.4。下方环境章节保留原目标组合的安装说明，一键脚本不会重新安装依赖或下载权重。

## 环境

所有命令均在本项目根目录执行，使用独立 Conda 环境。Python 3.10、PyTorch 2.7.0、torchvision 0.22.0 是本项目的目标组合；本次未验证
CUDA 运行兼容性。以下官方 CUDA 12.6 wheel 同时适用于 Windows/Linux，显卡驱动需支持相应运行时。

```bash
conda create -n agmih python=3.10 numpy=1.26.4 pillow=11.2.1 pip -c conda-forge -y
conda activate agmih
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip check
```

也可先 `conda env create -f environment.yml`，激活后执行相同的 PyTorch 安装命令。无需 torchaudio、SciPy 或专用 CUDA 编译扩展。
`requirements.txt` 记录直接依赖版本；不要使用普通 PyPI 安装命令替代上面的 CUDA 来源。

默认设备是本机 `cuda:0`；参数表示设备编号，单卡运行。CUDA 不可用时直接报错，不自动回退 CPU。迁移到另有设备限制的服务器时显式传入其允许的设备，例如
`--device cuda:1`，无需重映射可见设备。主机仍承担文件读取、数据生成、排序和日志等工作，神经网络训练与编码在所选 GPU 上执行。

## CUDA 自检与模拟实验

以下命令均供你自行执行，本次未运行。

先检查缩小输入尺寸后的五流网络、梯度、伪标签和汉明距离公式：

```bash
python check_model.py --device cuda:0
```

检查原论文 AwA 尺寸和原图骨干：

```bash
python check_model.py --config configs/awa.json --device cuda:0 --backbone
```

正式尺寸的模拟配置使用 2048 维区域特征、64 个区域、1000 维类别词向量、85 个属性、40 个已见类和 10 个未见类。生成 320 个训练样本和
160 个检索样本，32 位哈希，10 轮属性预训练 + 30 轮联合训练。TTA/ATH 隐藏层尺寸与原文一致。

```bash
python generate_simulation.py --config configs/simulation.json --output data/simulation.npz --seed 2026
python train.py --config configs/simulation.json --data data/simulation.npz --output runs/simulation_seed2026 --device cuda:0 --seed 2026
python evaluate.py --checkpoint runs/simulation_seed2026/last.pt --data data/simulation.npz --device cuda:0
```

模拟数据来自已声明的属性组合生成规则：局部区域由属性因子生成，文本由同一属性体系的另一独立投影生成。未见类的图像、文本和属性不参加训练或共现统计。它用于检查方法实现的训练行为，分数只对应这个人工世界。真实
AwA/SUN 的外观差异、词向量误差与数据分布均未被还原。

资源较少时可先用缩小配置执行四轮 GPU 试跑：

```bash
python generate_simulation.py --config configs/smoke.json --output data/smoke.npz --seed 2026
python train.py --config configs/smoke.json --data data/smoke.npz --output runs/smoke_seed2026 --device cuda:0 --seed 2026
python evaluate.py --checkpoint runs/smoke_seed2026/last.pt --data data/smoke.npz --device cuda:0
```

已有数据文件和运行目录不会被覆盖。重复运行时更换输出名称，或省略 `train.py --output` 以自动建立时间戳目录。

## 接入真实数据

输入契约见 [数据格式](docs/data_contract.md)。类别文本是原文的类别名称语义向量，每类一条；不是把普通图文描述检索数据直接改名后使用。当前提供
AwA 尺寸配置；没有下载 AwA、SUN、ImageNet 或原作者的 Wikipedia 1000 维 word2vec。

原始图像归档准备完成后，以下命令连接完整视觉骨干与哈希网络，两个阶段都微调视觉骨干：

```bash
python train.py --config configs/awa.json --data data/awa_images.npz --output runs/awa_seed2026 --imagenet --device cuda:0 --seed 2026
python evaluate.py --checkpoint runs/awa_seed2026/last.pt --data data/awa_images.npz --device cuda:0
```

`--imagenet` 显式下载或使用 torchvision Inception v3 ImageNet 权重，下载缓存保存在本次运行目录内。也可用
`--backbone-weights weights/inception_v3.pth` 提供对应的本地 torchvision
state_dict。官方通用权重与作者当年的权重并未核对一致；预训练类别与零样本测试类别的关系需要随实际协议记录。

如果输入已经是 `[N,64,2048]` 区域特征，直接运行：

```bash
python train.py --config configs/awa.json --data data/awa_regions.npz --output runs/awa_features_seed2026 --device cuda:0 --seed 2026
python evaluate.py --checkpoint runs/awa_features_seed2026/last.pt --data data/awa_regions.npz --device cuda:0
```

固定区域特征输入会停止骨干的端到端微调，是特征级适配实验。原图模式的 `--freeze-backbone` 也会产生这一差异，默认不启用。

## 评价与输出

当前选定论文 IV-C 的 TBIR：用未见类别名称查询全部未见类别图像，以同类别为相关项。式 (19) 是各区域汉明距离之和，按**升序**
排序，计算 mAP@ALL。默认使用最后一个细化流，不用测试分数选择流或轮次。`--stream 0` 可诊断基础流，但它与最后流的差异不等于另训模型的消融结果。当前未实现论文的
IBIR 单模态评测。

训练输出 `config.json`、`run.json`、逐轮 `train.jsonl` 和固定末轮 `last.pt`。评价输出 `metrics.json` 与 `retrieval.npz`
，后者保存图像区域码、文本码、距离、排名、类别和图像 ID，可独立核算
AP。还记录不同图像码袋/文本码数量及正比特比例，帮助识别坍塌。汉明距离并列时按数据库原有顺序稳定排序；模拟数据生成时独立打乱数据库顺序，避免按类别排列带来分数偏差。

`run.json` 保存随机种子、输入归档 SHA-256、GPU、CUDA/PyTorch 版本和实际运行参数。原图归档的 SHA-256
仅覆盖路径清单，不覆盖外部图像文件内容，正式实验应另外保存原始数据校验清单。本项目默认保存最终权重，不提供中断恢复训练。

## 文件入口

| 文件                         | 作用                       |
|----------------------------|--------------------------|
| `agmih/model.py`           | CAR、TTA、ATH、五流网络         |
| `agmih/backbone.py`        | Inception v3 区域特征及原图预处理  |
| `agmih/losses.py`          | 公式 (3)、(7)、(8)、(12)–(18) |
| `agmih/metrics.py`         | 二值化、公式 (19) 和 mAP        |
| `agmih/data.py`            | 数据校验、读取、合成数据生成规则         |
| `train.py` / `evaluate.py` | CUDA 训练与独立评价             |
| `check_model.py`           | 待运行的 CUDA 公式和梯度检查        |
| `docs/paper_mapping.md`    | 论文依据、歧义和实现假设             |

依赖资料：[PyTorch 官方历史版本](https://pytorch.org/get-started/previous-versions/)、[torchvision Inception v3 文档](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.inception_v3.html)。
