# JFSE 连续阶段正式训练

在仓库根目录激活 torch221 后执行。按 MIRFlickr、COCO2017、NUS-WIDE 的顺序运行，每个数据集固定三折，共 9 组。每折训练 500 轮，batch size 64，seed 2024。

```bash
set -e
output="/home/gmn/ZS-CMR-runs/JFSE_$(date +%Y%m%d_%H%M%S)"
for dataset in mirflickr coco2017 nuswide; do
  for fold in 1 2 3; do
    python -B methods/papers/Code_JFSE/run_experiment.py --mode train --dataset "$dataset" --fold "$fold" --epochs 500 --batch-size 64 --seed 2024 --device cuda:0 --output "$output/${dataset}_f${fold}"
  done
done
```

公共入口使用 PyTorch 训练并评价连续表示。后置 ITQ 复用各折保存的连续特征，按[公共后置哈希入口](../../../tools/experiments/posthoc/README.md)运行。
