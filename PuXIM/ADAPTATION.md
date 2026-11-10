# PuXIM-ML+ITQ 适配记录
作者版本 adff40c012b4a8833b3c854814f154acd3d994d9；author目录保持原样。
正文核对见 PAPER_AUDIT.md。图文适配统一 OpenAI CLIP B/16：图像侧真实196patch，文本侧真实77token；不使用缓存全局向量模拟局部序列。
重建使用固定CLIP视觉教师最后三层768维特征；按训练全部正类的patch相似度平均排序，保留30%，在保留token上按通道标准化后其余位置置零。
文本token投影到768维，与净化后的教师patch做四层四头交互；batch_first=True，padding遮罩随token重排，避免跨样本混合。推理关闭教师、掩码、交互，独立输出512维图文表示。
正文默认教师曾微调，本适配使用冻结公开CLIP教师；这是明确的外部知识/优化条件差异。原始草图双视觉编码器改成CLIP图文编码器亦属任务适配，名称保留ML。
正文40轮、Adam1e-5、margin2、损失权重0.05/0.1；沿用代码weight_decay1e-3。实测 batch64 可在 GPU1 运行，采用64个图文对直接更新；每个anchor采样标签不相交负例，使用随机负例而非额外引入 batch-hard。激活检查点减显存，教师无梯度。
共享ITQ仅拟合训练图文；正式训练与推理验证状态查看各run.json/smoke.json，未运行不可当成已完成。
