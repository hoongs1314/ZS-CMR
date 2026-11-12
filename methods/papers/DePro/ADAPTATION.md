# DePro-ML+ITQ 适配记录
作者版本 8608a4f2299893b23b6ca4ff137b1a3d8fc49e51；author 目录保持原样。
按正文10轮、Adam1e-3、cosine调度；固定最终轮，不使用最终查询早停。B/32替换为预先约定B/16；seed2024。
保留视觉 ASP、CP/UDP、两分支分类、域感知困难三元组和融合。文本侧新增读取真实 caption/tag 的 ASP 与 prompt 编码，属于图文适配。
多标签分类平均全部正类 log 概率；DaTri 正例需跨模态且共享标签，负例标签不相交。PK采样6类各4个图文对，完整标签保留。
作者默认 domain_specific_trick=False；推理不传类别/域标签，不增加类别选择路由。
按正文补回有梯度的正则项，仅 CP+UDP 分支承担该项梯度。
最终表示两路各归一化后拼接，再归一化；1024维。共享ITQ仅拟合训练图文。
运行入口：tools/experiments/depro_puxim/train_all_gpu1.sh；首轮有效性检查通过后才能正式训练。当前状态由各run.json与smoke.json确定。
