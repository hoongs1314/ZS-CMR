# 特征处理方式

1. 冻结官方 CLIP ViT-B/16，使用 float32 提取。
2. 图像读取 CLS、文本读取 EOT 的逐头注意力贡献，经原模型输出投影、TextSpan 式最终 LayerNorm 分解和 CLIP 投影，得到每头 512
   维。
3. 包含有效特殊 token，排除文本 padding；按有效 token 数取平均。按“层→头”排列，图像 144 头、文本 96 头。
4. 逐头特征按全局特征范数缩放；全局特征保留 CLIP 原始输出。COCO 多描述分别编码后平均。
5. 文本最多 77 token，超长截断并记录。NUS-WIDE 从完整的 1k 标签矩阵和词表构建文本，避免本地文本文件重复尾段与残片的影响。
6. 保留现有样本编号、标签和 GZSL 划分，每图只提取一次。

作者未公开的 checkpoint、投影、池化及多描述处理细节采用上述还原选择，属于适配复现。全局特征可供使用相同 CLIP
和文本设定的方法复用；其他特征要求需另行提取。

已通过本地 CPU 数值与接口测试。NUS-WIDE、COCO 使用真实图片；MIRFlickr 使用真实文本、标签和合成测试图片。未执行服务器 GPU
全量提取。详细结果保存在 validation.json、validation_integration.json。

依据：[MSIH 代码](https://github.com/WangBowen7/MSIH/tree/fe1864edcb05fa1df72f13825a682e6131cc3147)、论文式(
2)、[TextSpan](https://github.com/yossigandelsman/clip_text_span/tree/49f70f31bb13437a870ff8de340626b225500a22)、[OpenAI CLIP](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6)。
