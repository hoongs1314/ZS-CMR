# 论文、参考代码与适配实现对应

来源：SIGIR 2022 DOI 10.1145/3477495.3532028，本地原文10页；参考仓库 m23csa004/Cross-Modal-Retrieval-using-MDVAE
提交305fb0b2。未找到可确认作者身份的官方仓库，此处没有把第三方实现称为官方版本。

| 机制                      | 原文位置                         | 当前实现与处理                                                                                                                        |
|-------------------------|------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| 两组specific/invariant编码器 | Fig.2，Eq.(2),(3)             | `mdvae_model.Encoder`；每模态独立参数；输入维度→512→256→2×64（默认输入512；L/14输入768）；均值和对数方差                                                     |
| FVAE语义表示和分类             | Eq.(4),(5)                   | 拼接图文，经semantic网络、CE分类头与prior分布生成器；不依赖外部类别向量                                                                                    |
| 同类随机图文配对                | Algorithm1第2行                | 多标签下随机选锚点正类，再从同类训练文本池选配对；目标是抽中的共享类。完整标签不覆盖。                                                                                    |
| FVAE重构                  | Eq.(6)                       | 从prior采样，重构拼接输入；重构MSE明确进入总损失。参考代码计算了xy_recon_loss却没加总，且输出2048对目标1024不兼容；此处按公式修正。                                               |
| invariant对齐             | Eq.(7)                       | 两个invariant后验分别KL到可学习prior，alpha=0.001                                                                                         |
| specific约束              | Eq.(7)                       | 两个specific后验KL到标准高斯，beta=0.01                                                                                                  |
| CICR                    | Fig.1(c), Fig.2, Eq.(8)      | h_y+z_x进入D_x的跨模态头重构y；h_x+z_y进入D_y跨模态头重构x，gamma=10                                                                              |
| decoder结构               | p.964 Implementation Details | 共享的两层body加线性own/cross头，每条路径3个FC；补齐原文的额外跨模态头；参考文件只有单输出头。                                                                        |
| 联合训练                    | Eq.(9)                       | intra + fusion + alpha×alignment + beta×specific + gamma×CICR + lambda×CE；lambda=0.01；Adam lr=0.0002、betas=(0.5,0.999)、batch64 |
| 推理表示                    | Algorithm1第6行                | 只用invariant均值；参考代码text_encoder/image_encoder拼接specific均值的改写被弃用                                                                 |

## 与原始实验的明确差异

1. 原文图文输入为4096维VGG-19和300维Doc2Vec；默认使用已有512维冻结CLIP
   ViT-B/16；可通过独立特征目录切换至768维ViT-L/14，类别与样本规模为当前三数据集基准。原文没有本项目COCO2017/MIRFlickr设置。
2. 原文单类CE和同类配对推广为随机共享正类条件的CE。该策略保留原损失类型与同类配对机制，但属于多标签适配选择，不声称作者原始实现如此处理。
3. 三层MLP、BN、LeakyReLU遵从原文；主编码器及semantic网络宽度采用参考仓库，补齐的decoder中间宽度128、fusion中间宽度512为记录明确的实现选择。原文未逐一公布所有隐藏宽度。
4.
重构损失使用元素平均MSE（延续参考代码的归约选择）；KL为潜在维求和、batch平均，与标准高斯KL定义一致。所有权重取原文图文实验值。原文Eq.(
7)与后文部分alpha/beta语义描述不一致，本实现以Eq.(7)为准，明确alpha对应invariant、beta对应specific。
5. 参考仓库包含未定义KL函数、漏传step、按类别数计算批次数可能导致零训练步、输出维度错配、遗漏融合损失等问题。因此原入口保留供审计，新增独立可执行实现；不执行原入口后宣称论文跑通。
6. 不沿用参考仓库未在论文说明的KL/CICR退火或额外l1_weight=10。保持论文Eq.(9)的权重结构，无增加对比损失、学习哈希头或额外教师。
7. 当前评价采用固定完整库、四口径 mAP@ALL、P@50 和精确并列期望；原文实验的数据和候选范围不同，分别记录。
8. 阶段1仅输出64维连续 invariant 均值。旧外接RH入口已删除，阶段2另行选择；删除后处理不改变训练网络或损失。

## 验证证据

`check_model.py` 将KL与torch.distributions公式交叉比较，使用不等模态维度检查跨模态输出头，并用真实训练特征检查全模块梯度；CLIP权重实文件SHA一致。

`train_gzsl.py` 每步检查loss和gradient有限、首次检查所有模块梯度非零；结束核对所有模块参数变化，保存并重新载入checkpoint核对推理一致；全量编码检查维度、有限值、非零范数与全局行号。

evaluate_gzsl.py 调用 evaluation.evaluate_features，新输出位于 continuous_v113/，不会读取或覆盖历史 RH 指标。共同评分测试位于
evaluation/tests/。早期验证事实保留在日期报告与原运行目录中。
