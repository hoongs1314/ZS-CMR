# JFSE 连续阶段正式训练

在仓库根目录激活 torch221 后执行。按 MIRFlickr、COCO2017、NUS-WIDE 的顺序运行，各 3 折，共 9 组。每折训练 500 轮，batch size 64，seed 2026。

```bash
set -e
output="/home/gmn/ZS-CMR-runs/v1/JFSE_$(date +%Y%m%d_%H%M%S)"
for dataset in mirflickr coco2017 nuswide; do
  folds=$(python -B -c "from tools.runtime.config import folds_for; print(*folds_for('$dataset'))")
  for fold in $folds; do
    python -B methods/papers/Code_JFSE/run_experiment.py --mode train --dataset "$dataset" --fold "$fold" --epochs 500 --batch-size 64 --seed 2026 --device cuda:0 --output "$output/${dataset}_f${fold}"
  done
done
```

公共入口使用 PyTorch 训练并评价连续表示。后置 ITQ 复用各折保存的连续特征，按[公共后置哈希入口](../../../tools/experiments/posthoc/README.md)运行。
