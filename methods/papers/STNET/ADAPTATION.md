# STNET：复现准备

论文：Composite Sketch+Text Queries for Retrieving Objects with Elusive Names and Complex Interactions，AAAI 2024。
论文：https://vl2g.github.io/projects/cstbir/resources/paper.pdf
官方代码：https://github.com/vl2g/CSTBIR

## 当前结论

官方公开实现缺少训练入口要求的完整模型接口；纯图文迁移还缺草图输入。保留为条件对比候选，尚不具备直接训练资格。

## 已完成的确定性修复

- 修复 training.config.gpu 的错误字典访问，改为直接指定 cuda:1。
- 数据集构造器第三参数从图像路径修正为 batch_size；修复 batch_size、learning_rate 的配置层级。
- 将已读取的 sketch_embedding_dict 注入两个数据加载器。
- 修复验证样本数引用训练数据的问题；ground_truth 按实际批大小生成。
- float32 梯度转换跳过无梯度参数，避免访问 None.data。

## 必须解决的核心阻塞

1. run.py 调用 model(images,texts,sketches) 并解包三个结果，但 src/clip/model.py 的 CLIP.forward 只有 image,text
   两个输入、两个输出。
2. 当前模型为普通 CLIP 双编码器，源码未提供与训练入口相匹配的草图条件交互模型；run.py 仅有双向交叉熵，未见论文完整分类、对象定位、草图重建目标实现。
3. 目标三数据集没有原方法要求的配套草图、sketch embeddings 与对象定位监督。用配对照片生成查询侧草图会带来额外输入，不可静默用于纯文本查询。
4. 单标签/单实例批内交叉熵不直接适配多标签相关性。删除草图分支并直接调用普通 CLIP 会丢失原方法核心，因此本次未作这种改动。
5. 完整方法取得后，还需定义纯图文适配、独立图/文编码与固定索引全库评价。当前不提供冒充 STNET 的一键训练命令。

## 资源

作者骨干为 CLIP ViT-B/16；原始复现需要 Visual Genome、QuickDraw、CSTBIR CSV 与预提取草图 embedding。当前三数据集输入契约尚不足以复现完整
STNET。
原 requirements.py 为空，README 中的 requirements.txt 不存在，环境文件实际为 environment.yaml。新依赖清单覆盖实际入口直接导入包；不执行原环境全量覆盖。

## 定位与协议

本目录是对比实验候选准备材料，不是基线模型，也尚未成为正式对比组。
指南版本：1.1.3（2026-11-16）。仅本地代码准备，未安装依赖、未连接服务器执行写操作、未训练、未验证 GPU 环境。
目标数据为 NUS-WIDE 21 类、COCO2017 80 类、MIRFlickr 24 类，复用固定三折原始行号。训练每折 5000
个纯已见样本；不得将带未见标签的样本删标签后训练。seed 优先 2026。
真实图文输入来自 processed/{dataset}_base_v1/samples.jsonl 和 texts.jsonl；当前接入目标为 tools/data_access/gzsl_splits_v1/{dataset} 固定三折。COCO
保持一图全部描述成组，最终文本聚合规则须在完整模型可运行后固定。NUS/MIR 使用实际用户标签文本，不以类别真值生成查询。
不将现成 512D 全局特征替代原模型所需图像 patch 和文本 token。拟合提示、聚类、负例采样均限制在本折允许训练样本。
阶段1保存独立图像/文本连续表示、全局 row_index 和模型；使用公共评价计算四口径双向
mAP@ALL/P@50。阶段2冻结阶段1结果，使用统一选定的后置哈希，8/16/32/64/128 bit，拟合仅用训练样本。两个阶段均未实现完成，不能运行作者批内
R@1 当作项目完整库结果。

## 环境与检查

当前基础环境为 `torch221`：Python 3.12.16、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121、torchaudio 2.2.1+cu121、NumPy 1.26.4。基础 GPU 运算和双卡通信已验收，本方法附加依赖及训练兼容性尚待验证。版本和安装入口见[公共初始化](../../../docs/configuration/runtime_setup.md)。作者原始环境文件保留作来源记录，不对当前环境执行 `--prune`。
`python -B prepare_check.py` 为纯标准库静态检查，不导入模型、不下载权重、不训练、不写缓存。完整准备存在阻塞时返回退出码
2；它不是训练入口。
源码 `.git` 保留原始提交供 diff 核对，未执行 commit/push，也未添加为父仓库子模块。SOURCE.json 记录来源和版本；根方法索引链接到本说明。

## 本次实际检查（2026-11-17）

- 官方全文已保存为 [paper.pdf](paper.pdf)，SHA-256 见 SOURCE.json。
- 9 个 Python 文件通过 AST 语法解析；git diff --check 通过。
- prepare_check.py 实际执行，退出码 2，正确标识训练阻塞。
- 复用公共 validate_splits 检查三个数据集全部九折：样本隔离、类别分组及数量通过；有效样本 NUS-WIDE 190421、COCO2017
  122218、MIRFlickr 22483。原始图像与文本在服务器上的完整可读性尚未验证。
- 未执行模型导入、梯度更新、GPU 试跑或检索评分；依赖清单不是已验证锁文件。
