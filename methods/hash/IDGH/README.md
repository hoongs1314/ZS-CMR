# IDGH：ZS-CMR 接入说明

作者仓库：https://github.com/QinLab-WFU/IDGH.git  
固定提交：`8ff92caf65a0375bf37f74cb3f59340b5bbcc8c7`

本目录遵循[上级 README](../README.md)
的“原文献方法＋原始训练＋迁移测试检索”原则：训练使用作者原始划分与流程，训练后固定模型在本项目 v1 三折上测试。旧纯已见训练接入已移除；作者入口与独立迁移测试流程仍待核验。既有源码修复见 [REPAIRS](../REPAIRS.md)。

以下保留作者原说明与论文链接。

---

# IDGH

This is the official implementation of "Intra-class Distribution-guided Generative Hashing with Neighbor Refinement for
Cross-modal Retrieval" (CVPR 2026)

# Training

### **Processing dataset**

Refer to [DSPH](https://github.com/QinLab-WFU/DSPH).

### **Download the CLIP pretrained model**

The pretrained model will be found in the 30 lines
of [CLIP/clip/clip.py](https://github.com/openai/CLIP/blob/main/clip/clip.py). This code is based on the "ViT-B/32".
You should copy ViT-B-32.pt to the directory of IDGH.

### **Start**

```bash
python main.py
