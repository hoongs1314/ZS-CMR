# JFSE 连续阶段训练

入口 run_full_experiments.py 默认只显示计划，--launch
才执行。训练和评价串行运行，默认3数据集×3折、每折500轮、batch64、seed2024，使用物理GPU1。当前先跑MIRFlickr，再COCO2017、NUS-WIDE。实际预算沿用适配配置。

## 命令

从仓库根目录运行，先预览所需的单组：

~~~bash
python methods/papers/Code_JFSE/run_full_experiments.py --plan --datasets mirflickr --folds 1 --output /home/gmn/codes/ZS-CMR/runs/JFSE_continuous_NEW
~~~

确认属于已授权实验后，添加 --launch 执行。可用 --epochs、--batch-size、--seed 显式记录预算。原 TensorFlow 训练解释器为
`jfse_tf215_gpu/bin/python`；当前公共评价环境为 `torch221`，使用 `--eval-python ~/miniconda3/envs/torch221/bin/python` 显式指定。TensorFlow 训练环境在新服务器需另行准备，通过
`--train-python` 指定。

## 数据和输出

复用固定5000训练、4000查询和完整候选库，数据路径和参数对应关系见 [适配说明](README_GZSL.md) 与根目录指南。输出目录必须不存在。批次根保存
commands.json、各折训练及评价日志；各折保存最终检查点、embeddings.npz、run.json 与 continuous_v113/。

任一步失败会停止批次，日志保留；没有断点续训实现。已有有效模型优先从连续特征重评，不能因为更换阶段2而重新训练阶段1。本次清理未启动上述训练。
