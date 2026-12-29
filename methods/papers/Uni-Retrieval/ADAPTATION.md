# Uni-Retrieval：复现准备

论文：Uni-Retrieval: A Multi-Style Retrieval Framework for STEM’s Education，ACL 2025。
论文：https://aclanthology.org/2025.acl-long.502.pdf
官方代码：https://github.com/CuriseJia/ACL25-Uni-Retrieval

## 当前结论

官方仓库有代码，但当前提交的核心提示路径不可直接运行。候选保留，正式训练暂不可用。先前依据文件列表判断代码可用的证据不足，本次源码核查补充了这一限制。

## 已完成的确定性修复

- model.py 的 VGG 导入改为包内相对导入；train.py 的 utils 导入定位到实际文件。
- 补齐训练入口使用但未定义的 epochs、output_dir、out_path；20 轮来自论文设置，未据此启动实验。
- 修正数据返回 [image, caption, negative] 与训练读取顺序不一致；训练默认模式改为 text2image。
- 修复 optimizer 引用不存在的 model.prompt_lr；使用现有非 openclip 的可训练参数作为提示侧参数组，学习率入口保留。
- 图像统一转 RGB，建立配置输出目录；设备默认改为 cuda:1。

## 必须解决的核心阻塞

1. `_get_prompt` 将 key.expand 得到的 [B,n_banks,bank_dim] 三维张量送入 Conv2d；其通道/批次解释不匹配，后续还按四维解包。
2. `prompt_bank_select(input,key,value)` 要求三个参数，调用仅给两个。
3. 使用未定义的 args.gram_prompt_dim 和 args.img_prompt。其含义涉及提示结构，未擅自填数以掩盖错误。
4. VGG 被冻结但未加载 gram_encoder_path 权重；style_prompt_path 未实际使用，不能把随机冻结网络当预训练编码器。
5. 文本路径直接 encode_text，未看到论文描述的文本提示与跨模态提示共享；图像只显式插入一处提示，需核对论文深层提示机制。
6. 作者负例为随机图像，可能抽到自身/相关多标签样本；三元组 anchor 与负例的模态语义需按原文进一步核对，未修改核心损失。
7. 作者训练含提前终止，测试仅批内检索且 drop_last=True；正式固定轮数、全库导出与公共评分入口尚未接入。
   以上涉及核心实现补全，不能用冻结 CLIP 输出顶替 Uni-Retrieval。需取得完整作者实现，或在明确“据论文重建”的范围后补写机制。

## 资源

骨干代码固定 OpenCLIP ViT-L-14 / laion2b_s32b_b82k，另需与 VGG 架构匹配的预训练权重及提示原型定义。未下载大型权重或初始化未核实的原型。
requirements-preparation.txt 仅覆盖当前训练入口直接导入依赖，版本仍需在专用环境解析与最小运行验证后锁定。OpenCLIP
私有接口 _global_pool 和 Transformer 的 batch layout 需与选定版本核对。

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
- 15 个 Python 文件通过 AST 语法解析；git diff --check 通过。
- prepare_check.py 实际执行，退出码 2，正确标识训练阻塞。
- 复用公共 validate_splits 检查三个数据集全部九折：样本隔离、类别分组及数量通过；有效样本 NUS-WIDE 190421、COCO2017
  122218、MIRFlickr 22483。原始图像与文本在服务器上的完整可读性尚未验证。
- 未执行模型导入、梯度更新、GPU 试跑或检索评分；依赖清单不是已验证锁文件。
