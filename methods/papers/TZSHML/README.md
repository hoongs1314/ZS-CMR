# TZSHML PyTorch 移植

对应论文：Kailing Yong 等，Two-stage zero-shot sparse hashing with missing labels for cross-modal retrieval，Pattern
Recognition 155 (2024), 110717。
[论文](https://doi.org/10.1016/j.patcog.2024.110717) · [作者代码](https://github.com/szq0816/TZSHML)

作者代码版本：701628f82e5cdda674c8d5337ef8dd3730be60f3。
本目录为依据作者公开 MATLAB 代码建立的 Python 移植，不是作者发布的 Python 版本。
完整对比安排见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。

## 当前完成范围

当前单实验入口使用 `torch_solver.py`：PyTorch 双精度交替求解、聚类、缺失标签恢复及编码；核预处理与文件 IO 继续复用 NumPy/SciPy。`tzshml.py` 保留原 NumPy 数值参考及参数/文件 IO。当前环境见 [ENVIRONMENT.md](ENVIRONMENT.md)。

`python tools/validation/validate_pytorch_ports.py` 验证相同初值下三轮求解状态、缺标签恢复、编码及保存加载；真实训练与指标需另行运行。缺标签恢复使用带残差检查的谱分解 Sylvester 求解器，当前固定方案 `missing_rate=0`。以下 2026-11-09 验证为迁移前历史记录。
2026-11-09 本地 13 项测试通过，包括独立密集矩阵公式对照、恢复标签目标的优化器对照、两阶段合成数据流程、模型保存加载、真实九折索引检查、共同评价的
CPU 执行与候选顺序不变性。

尚未在真实图文特征上完成训练，尚未运行服务器 CUDA，尚未与 MATLAB/Octave 在相同中间状态下逐值对照。合成测试只验证实现，不生成论文实验成绩。
本机测试环境：Python 3.11.8、NumPy 2.4.4、SciPy 1.17.1；共同评分另用 PyTorch 2.11.0+cpu。
服务器优先复用 torch221 环境；本轮未连接服务器或安装依赖。

## 码长的准确含义

作者 nbits 实为 top-r 的有效位置数量；kdim=nbits/sf 才是二值向量长度。
默认 r=2、sf=0.05 输出 40 维 0/1 码，每行恰有 2 个 1。它不是普通 2 bit 码。
Python 参数显式命名为 active_bits、sparsity、code_dimension，保存结果时同时记录。
sf=1 分支保留作者 sign 行为，导出时统一按 >0 转为 0/1。

相同实际码长对比的拟议设置为：
D=8/16/32/64/128，r=1/1/2/3/6，sf=r/D。
这是为固定存储预算做的参数适配；原始 sf=0.05 设置另留参考，不能将 r 写进实际码长栏。

## 与作者实现的对应关系

- torch_solver.py：当前 PyTorch 标签预测与恢复、样本/簇相似度、B/V/W/P/t 交替更新、单模态推理；tzshml.py 保留数值参考。
- preprocessing.py：作者式 RBF 核化；缺失标签同时遮蔽正负项，缺失值为 -1。
- author_matlab/：只读对照副本；SOURCE.json 记录原路径、Git blob 标识与本地签名。
- run_fixed_fold.py：只允许固定 train 拟合模型、锚点和带宽；query/gallery 只用于编码。
- evaluate_codes.py：调用 gzsl_metrics.py 的 evaluate_direction_v11。该评分文件复制自现有共同程序，未更改其公式。
- pack_features.py：从 MSIH 已有每样本缓存提取全局 image_feat/text_feat，不重新提取图像或文本特征。
- build_attributes.py：从已提供的文本词向量构造类别向量，核对原始类别顺序，缺词报错。
- tests/test_port.py：实现与协议检查。

## 冻结漂移校准对照

`calibrate_frozen_drift.py` 单独处理完整标签训练得到的权重。它保持各模态核映射、投影和训练潜表示 V，按推理形式 `XP - t` 在本折 5000 个正式训练样本上求解漂移 `t = mean(XP - V)`。该方案同时最小化两模态对 V 的平方误差及图文预测间平方差关于漂移的部分。它是本项目新增的编码校准变体，原始训练、评价入口及结果继续使用作者公式。

从项目根目录运行，`--training` 指向原折的 training 目录，`--output` 指向独立的新文件；父目录需已存在。

```bash
python methods/papers/TZSHML/calibrate_frozen_drift.py --training "$RUN/training" --output "$CALIBRATION/fold1_calibrated.npz"
```

工具仅用 CPU。每折按固定的 1000 个独立纯已见检查样本统计校准前后的不同码数和最大桶占比；检查名单与训练、最终查询各自隔离。新 NPZ 与原模型载入格式兼容，内嵌 `drift_calibration_report` 记录诊断、输入签名，以及所用训练目录。该步骤不执行最终检索评价。

## 必须保留的移植说明

1. 标签恢复采用公开代码中无约束二次目标的精确逐元素最小解，再按源码 >0.5 阈值离散化；替代 Manopt 限时迭代，目标不变，数值轨迹不同。
2. 第一阶段仍用 Sylvester 方程与伪逆；通过乘法结合律避免显式 n×n 标签相似矩阵。
3. 簇关系用分组求和计算，等价于 L(LᵀV)，保留作者按簇数加权的关系。
4. Python 与 MATLAB 随机数、SVD 符号、k-means 初始化/空簇行为可能不同。两者相同 seed 不意味着相同参数或码。
5. 作者将 P2 的维度写成第一模态维度。本实现按第二模态实际维度建立 P2/单位阵，支持不同维度；相同核维度时不改变公式。
6. 公开代码 V 更新未采用正文式(27)的正交解，且分子未显式加入正文的 alpha·B 项。本移植保留代码，未混合修改成另一算法。
7. 训练式中的漂移符号与 demo 推理的减漂移存在差异；t 更新也按源码顺序保留。Python 推理使用 X@P-t。
8. 作者 demo 在未见类剔除前对整个 I_tr/T_tr 核化；本项目先取固定纯已见 train，再拟合核化。函数签名中的未见查询/库参数实际未用于核心训练，本实现删除这些无用训练参数。
9. 作者 demo 将训练样本的共享 B 放入库。本项目统一用各模态编码器给所有 query/gallery 生成码，包括训练样本；这一候选编码适配单独记录。
10. 作者缺失生成器先选 MR 比例样本，再遮蔽这些样本 MR 比例标签项，全训练池缺失约 MR²。不同 MR 复现实验必须记录两层比例。本项目完整标签主比较用
    MR=0，第一阶段无缺失可恢复，直接进入第二阶段。
11. 作者论文类别语义使用 GloVe；现成仓库只附 MIRFlickr 的属性矩阵。新数据集需按固定 classes.json 构造相应类别语义，不能用测试图文估计类别中心。

## 环境

核心依赖只有 NumPy 和 SciPy，CPU 执行。共同评分复用已有 PyTorch；正式 GPU 评价仅使用物理 cuda:1，不重映射设备。

依赖约束见 requirements.txt。现有环境能导入时不安装或升级。若环境缺包，先报告实际缺项再安装，避免更改 torch221 的兼容 NumPy
版本。
本地已验证：

```powershell
```

## Python API

输入均为“样本 × 特征/类别”，class_embeddings 为“类别 × 语义维度”。

```python
from tzshml import TZSHML, Parameters
model = TZSHML(Parameters(active_bits=2, sparsity=0.05))
model.fit(image_train, text_train, labels_train, class_embeddings)
image_codes = model.encode(image_query, "image")
text_codes = model.encode(text_gallery, "text")
model.save("model.npz")
restored = TZSHML.load("model.npz")
```

fit 的 missing_image、missing_text、missing_labels 接收另一个仅来自允许训练池的缺失标签组，训练顺序为完整组后接缺失组。
原始特征接入固定三折入口时，会先完成 RBF 核映射；直接调用核心 API 则由调用方提供核化特征。

## 固定数据接口

固定数据目录包含 classes.json、labels_task.npy、fold_1/2/3.npz；三折使用
train/query/gallery/eligible/seen_columns/unseen_columns。
原始全局行号不是筛选后的连续下标：
NUS-WIDE labels_task 为 269648 行、eligible 为 190421 行；COCO2017 为 123287/122218；MIRFlickr 为 25000/22483。
pack_features.py 保留并排序真实 row_index，run_fixed_fold.py 使用映射读取，输出依旧保存原全局行号。

新全局缓存包含 image.npy、text.npy、row_index.npy、manifest.json；manifest 包含 complete 与三个数组的 SHA-256。
类别文件为 NPZ，包含 embeddings[C,D]、class_names[C]，类别名须逐项匹配 classes.json 中 columns 的顺序。

下列为部署后命令示例，新的 global512 与 attributes 路径需先由工具生成；本轮未在服务器运行：

```bash
cd ~/codes/ZS-CMR/TZSHML
python pack_features.py --source ~/datasets/features/nuswide_clip_heads --splits ~/datasets/processed/nuswide_splits --output ~/datasets/features/nuswide_tzshml
python build_attributes.py --classes ~/datasets/processed/nuswide_splits/classes.json --vectors ~/datasets/semantic/glove.6B.300d.txt --output ~/datasets/semantic/nuswide_glove300.npz
python run_fixed_fold.py --splits ~/datasets/processed/nuswide_splits --features ~/datasets/features/nuswide_tzshml --attributes ~/datasets/semantic/nuswide_glove300.npz --fold 1 --active-bits 2 --sparsity 0.0625 --missing-rate 0 --seed 2024 --output ~/codes/ZS-CMR/methods/papers/TZSHML/runs/nuswide_f1_D32_r2_seed2024
python evaluate_codes.py --run ~/codes/ZS-CMR/methods/papers/TZSHML/runs/nuswide_f1_D32_r2_seed2024 --device cuda:1
```

类别词向量位置是规划路径，尚未核实资源存在；缺词用 --aliases 显式给出经核对的类别到词列表映射。
指南位于仓库根目录，运行记录保存指南文件的内容哈希。
代码、输入准备、日志、输出全部保持在已授权的 /home/gmn/codes 与 ~/datasets 范围内。

## 结果

模型、核参数、训练缺失掩码、编码、运行参数分别保存。
评价输出包括四核心口径、普通检索留档口径、P@50、历史 mAP@50、H、逐查询数组及评分文件签名。
稀疏码由 0/1 转为 ±1 后送共同评分器，使内积与汉明距离严格等价。
主工作簿只回填真实运行的四口径 mAP@ALL；本轮未回填任何成绩。
