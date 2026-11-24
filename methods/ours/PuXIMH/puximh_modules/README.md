# PuXIMH 逐模块验证

本目录保存双 RTX 3090 上实际使用的训练与评价入口。项目根目录提供公共数据与评价实现，配对基线的三折训练特征、量化头和选定轮数是这些实验的输入。

从 ZS-CMR 根目录运行。Linux 下可将本目录的上级目录加入 Python 模块搜索路径，以便主程序及其子进程沿用正式实验的包名。

```bash
export PYTHONPATH="$PWD/methods/ours/PuXIMH:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m puximh_modules.run_fold --help
python -m puximh_modules.fixed_pq --help
```

`run_fold` 的 `--variant` 接受 `bidir`、`soft`、`patch`、`adapter`、`siglip_adapter`。每次指定一个变体、一个数据集和一折，通过 `--paired` 传入 3090 配对基线的运行根目录，`--output` 指定独立的输出目录。该折重新加载预训练学生，继承基线的种子、划分和训练轮数，保存连续和 32 bit PQ-ADC 评价。

`fixed_pq` 从同折的配对基线读取冻结特征，在 4 字节候选存储下独立拟合 32 维对照头、64 维头及 32 维蒸馏头。浮点投影距离和取码后的 ADC 分开留存。

正式环境采用 PyTorch 2.2.1+cu121。SigLIP 2 使用 Transformers 4.40.2、tokenizers 0.19.1 和 safetensors。`PUXIMH_SIGLIP2_DIR` 指向已核验的 `google/siglip2-base-patch16-224` 固定版本 `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`。分词等价性及权重检查脚本位于服务器实验目录 `~/puximh-module-validation-20261123/package/puximh_modules/`。其中 `siglip_check_tokenizer.py` 核对分词等价，`siglip_preflight.py` 核对真实权重、编码与梯度。

本批次实验方案、运行记录与结果位于 `阅读工作/实验统计/PuXIMH_逐模块验证_20261123`。服务器结果位于 `~/puximh-module-validation-20261123/results/<变体>/<数据集>/fold<折号>/`。每折的 `config.json` 保存输入与源码签名，`complete.json` 在实际评分完成后写入。
